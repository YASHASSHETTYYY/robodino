"""Train the frozen, repeated subject-CV EEG repair protocol.

No outer-test predictions are produced during this phase. Evaluate only after
every registered seed/fold has completed, using evaluate_research_grade.py.
"""
import argparse
import copy
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import platform
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,Subset
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from robodino_training import (ResearchBackbone,ResearchClassifier,ResearchConfig,
    research_seed,pretrain_research,finetune_research)
from robodino_benchmark import (engineer_features,fit_temperature,prediction_metrics,stable_seed)
from run_eeg_study import EEGStudyDataset,prepare_eeg,predict_dataset
from research_evaluation import aggregate_trials,equal_trial_indices
from research_integrity import runtime_versions,write_integrity_manifest,verify_integrity_manifest


def encoder_definition():
    notebook=json.loads(Path('robo-dino-model-67947a.ipynb').read_text(encoding='utf-8'))
    matches=[''.join(c.get('source',[])) for c in notebook['cells']
             if c['cell_type']=='code' and 'class SignalTokenizer(' in ''.join(c.get('source',[]))
             and 'class SignalEncoder(' in ''.join(c.get('source',[]))]
    if len(matches)!=1:raise ValueError('Expected one original EEG encoder definition.')
    return matches[0]


def make_backbone(source):
    namespace={'torch':torch,'nn':nn,'F':F};exec(source,namespace)
    def factory(modality):return namespace['SignalEncoder'](14,64,8,'channel_time',32,2,2,2.,0.)
    return ResearchBackbone(factory,32,2,'eeg')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol_identity(config,folds,seeds,source,split_data,windows_per_trial,dataset_sha):
    return dict(protocol='EEG_repair_v3_audited',config=asdict(config),folds=folds,seeds=seeds,
        preprocessing_cache='RoboDINO_Bio/results/eeg_canonical_v3',runtime_versions=runtime_versions(),
        primary_unit='subject_trial',windows_per_trial=windows_per_trial,
        window_selection='evenly_spaced_without_labels',
        splits=split_data,encoder_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        dataset_sha256=dataset_sha,
        source_sha256={name:file_sha(name) for name in (
            'robodino_training.py','research_evaluation.py','run_research_grade.py','robodino_benchmark.py',
            'run_eeg_study.py','classwise_evaluation.py','evaluate_research_grade.py',
            'research_integrity.py','requirements-research.txt')},
        models=['vit_scratch','dino_finetuned','dino_linear_probe','random_linear_probe','spectral_logreg','majority'],
        probe_C_grid=[.01,.1,1.,10.],selection='validation_trial_macro_f1',
        label_budget='all_training_trials',class_weights='inverse_frequency_training_only',
        test_role='outer_evaluation_only_after_training_all_runs')


def fit_normalization(metadata,subjects):
    stats=[r for r in metadata['trial_normalization_sums'] if r['subject'] in subjects]
    count=sum(r['length'] for r in stats)
    mean=np.sum([r['sum'] for r in stats],axis=0)/count
    std=np.sqrt(np.maximum(np.sum([r['sum_sq'] for r in stats],axis=0)/count-mean**2,1e-12))
    return mean,std


def build_datasets(eeg,windows,metadata,split,window_budget):
    mean,std=fit_normalization(metadata,split['train'])
    datasets={}
    for part,subjects in split.items():
        frame=windows[windows.subject.isin(subjects)]
        selected=equal_trial_indices(frame,window_budget)
        frame=frame.iloc[selected]
        datasets[part]=EEGStudyDataset(eeg,frame,subjects,mean,std,512)
    return datasets,mean,std


@torch.no_grad()
def extract_window_features(model,dataset,batch_size=128):
    model.eval()
    features=[]
    for e,c,_,_ in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
        features.append(model(e,c)['eeg'].cpu().numpy())
    return np.concatenate(features)


def extract_spectral_features(dataset,batch_size=128):
    features=[]
    for e,c,_,_ in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
        features.append(engineer_features(e.numpy(),c.numpy(),128,256,'eeg'))
    return np.concatenate(features)


def pool_trial_features(features,dataset):
    keys=dataset.windows[['subject','trial_idx']].to_numpy()
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    pooled=np.zeros((len(unique),features.shape[1]))
    np.add.at(pooled,inverse,features)
    pooled/=np.bincount(inverse)[:,None]
    labels=[]
    for i in range(len(unique)):
        values=np.unique(dataset.y[inverse==i])
        if len(values)!=1:raise ValueError('A trial has inconsistent labels.')
        labels.append(values[0])
    return pooled,np.asarray(labels),unique


def logistic(C,seed):
    # Support both the older C API and the new inverse-regularization alpha API.
    regularization={'alpha':1/C} if 'alpha' in inspect.signature(LogisticRegression).parameters else {'C':C}
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,
        class_weight='balanced',random_state=seed,**regularization))


def fit_probe(train_x,train_y,val_x,val_y,output,seed):
    candidates=[];best=None;best_score=-np.inf
    for C in (.01,.1,1.,10.):
        estimator=logistic(C,seed);estimator.fit(train_x,train_y)
        z=estimator.decision_function(val_x)
        metrics,cm,_,_=prediction_metrics(z,val_y)
        candidates.append(dict(C=C,n_predicted_classes=int(np.count_nonzero(cm.sum(0))),**metrics))
        if metrics['macro_f1']>best_score:
            best_score=metrics['macro_f1'];best=(estimator,C,z)
    pd.DataFrame(candidates).to_csv(output/'validation_search.csv',index=False)
    model,C,z=best
    joblib.dump(model,output/'probe.joblib')
    return dict(C=C,temperature=fit_temperature(z,val_y),validation_macro_f1=best_score,
                validation_predicted_counts=np.bincount(z.argmax(1),minlength=3).tolist())


def train_protocol(args):
    torch.set_num_threads(args.threads)
    root=Path('RoboDINO_Bio/results')/args.run_name;root.mkdir(parents=True,exist_ok=True)
    # Cache contains fixed filtering, not fitted population statistics.
    cache=Path('RoboDINO_Bio/results/eeg_canonical_v3')
    eeg,trials,windows,metadata=prepare_eeg(cache)
    split_data=json.loads(Path('RoboDINO_Bio/results/splits_subjectwise.json').read_text())
    if split_data['target']!='arousal' or split_data['class_names']!=['low','mid','high']:
        raise ValueError('Split target/class order mismatch.')
    if (not args.folds or not args.seeds or len(set(args.folds))!=len(args.folds)
        or len(set(args.seeds))!=len(args.seeds)
        or any(str(fold) not in split_data['folds'] for fold in args.folds)):
        raise ValueError('Folds and seeds must be nonempty, unique, and registered.')
    source=encoder_definition()
    cfg=ResearchConfig(ssl_epochs=args.ssl_epochs,supervised_epochs=args.epochs,
        batch_size=args.batch_size,supervised_balance='inverse_frequency',
        backbone_lr_multiplier=1.,head_warmup_epochs=2,validation_unit='trial',
        ssl_local_views=2,ssl_local_patches=4,freeze_prototypes_epochs=1,
        teacher_temperature_end=.04,classical_baselines=False,folds=tuple(args.folds),seeds=tuple(args.seeds))
    identity=protocol_identity(cfg,args.folds,args.seeds,source,split_data,
                               args.windows_per_trial,metadata['dataset_sha256'])
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    manifest_path=root/'protocol.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['fingerprint']!=fingerprint:
            raise RuntimeError('Protocol/code changed. Use a new --run-name; existing results are preserved.')
    else:
        manifest=dict(identity=identity,fingerprint=fingerprint,versions=dict(
            python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
            scipy=scipy.__version__,sklearn=sklearn.__version__,pandas=pd.__version__),
            status='training',previous_test_exposure='Earlier pilots inspected parts of DREAMER; this is internal validation, not external confirmation.')
        manifest_path.write_text(json.dumps(manifest,indent=2))
        (root/'encoder_definition.py').write_text(source,encoding='utf-8')
        frozen=root/'frozen_sources';frozen.mkdir(exist_ok=True)
        for name in identity['source_sha256']:shutil.copy2(name,frozen/name)
    print('FROZEN PROTOCOL',fingerprint,'runs',len(args.folds)*len(args.seeds),flush=True)
    for seed in args.seeds:
        for fold in args.folds:
            started=time.time()
            output=root/f'seed{seed}'/f'fold{fold}';output.mkdir(parents=True,exist_ok=True)
            completed=output/'training_complete.json'
            if completed.exists():
                record=json.loads(completed.read_text())
                if record['fingerprint']!=fingerprint:raise RuntimeError('Checkpoint protocol mismatch.')
                verify_integrity_manifest(output)
                print('Resume: completed',seed,fold,flush=True);continue
            split=split_data['folds'][str(fold)]
            sets=[set(split[p]) for p in ('train','val','test')]
            if any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))):raise ValueError('Subject leakage.')
            datasets,mean,std=build_datasets(eeg,windows,metadata,split,args.windows_per_trial)
            np.savez_compressed(output/'normalization.npz',mean=mean,std=std)
            (output/'split.json').write_text(json.dumps(split,indent=2))
            print(f'TRAIN seed={seed} fold={fold}, windows train={len(datasets["train"])}, validation={len(datasets["val"])}',flush=True)
            research_seed(stable_seed(seed,fold,'initial_encoder'))
            initial=make_backbone(source)
            torch.save(initial.state_dict(),output/'random_backbone.pt')
            ssl_output=output/'ssl';ssl_output.mkdir(exist_ok=True)
            generator=torch.Generator().manual_seed(stable_seed(seed,fold,'ssl_batches'))
            ssl_loader=DataLoader(datasets['train'],batch_size=args.batch_size,shuffle=True,
                                  num_workers=0,generator=generator)
            teacher=pretrain_research(copy.deepcopy(initial),ssl_loader,cfg,torch.device('cpu'),ssl_output)
            torch.save(teacher.state_dict(),output/'dino_backbone.pt')
            choices={}
            # Same initial classifier, optimizer, warmup, class loss and sample order.
            for name,backbone in (('vit_scratch',copy.deepcopy(initial)),('dino_finetuned',copy.deepcopy(teacher))):
                research_seed(stable_seed(seed,fold,'supervised_head'))
                destination=output/name;destination.mkdir(exist_ok=True)
                generator=torch.Generator().manual_seed(stable_seed(seed,fold,'supervised_batches'))
                loader=DataLoader(datasets['train'],batch_size=args.batch_size,shuffle=True,
                                  num_workers=0,generator=generator)
                predictor=finetune_research(backbone,loader,datasets['val'],cfg,torch.device('cpu'),
                    destination,3,pretrained=name=='dino_finetuned')
                window_logits=predict_dataset(predictor,datasets['val'],args.batch_size)
                z,y,keys=aggregate_trials(window_logits,datasets['val'].y,
                    datasets['val'].windows[['subject','trial_idx']].to_numpy())
                metrics,cm,_,_=prediction_metrics(z,y)
                choices[name]=dict(temperature=fit_temperature(z,y),validation_macro_f1=metrics['macro_f1'],
                    validation_predicted_counts=cm.sum(0).tolist())
                np.savez_compressed(destination/'validation.npz',logits=z,y=y,keys=keys)
                del predictor
            for name,backbone in (('random_linear_probe',initial),('dino_linear_probe',teacher),('spectral_logreg',None)):
                destination=output/name;destination.mkdir(exist_ok=True)
                feature_fn=(lambda ds:extract_spectral_features(ds,args.batch_size)) if backbone is None else (
                    lambda ds:extract_window_features(backbone,ds,args.batch_size))
                train_x,train_y,_=pool_trial_features(feature_fn(datasets['train']),datasets['train'])
                val_x,val_y,keys=pool_trial_features(feature_fn(datasets['val']),datasets['val'])
                choices[name]=fit_probe(train_x,train_y,val_x,val_y,destination,seed)
            # Determine the naive class from TRAINING TRIALS, not test prevalence.
            training_labels=datasets['train'].windows.groupby(['subject','trial_idx']).label.first().to_numpy()
            counts=np.bincount(training_labels,minlength=3)
            choices['majority']=dict(class_index=int(counts.argmax()),class_prior=(counts/counts.sum()).tolist(),temperature=1.)
            (output/'model_selection.json').write_text(json.dumps(choices,indent=2))
            write_integrity_manifest(output,[path for path in output.rglob('*') if path.is_file()
                and path.name not in ('training_complete.json','artifact_integrity.json')
                and not path.name.startswith(('window_preds_','trial_preds_'))])
            completed.write_text(json.dumps(dict(seed=seed,fold=fold,fingerprint=fingerprint,
                artifact_integrity_required=True,duration_seconds=time.time()-started,
                test_predictions_generated=False),indent=2))
            print(f'COMPLETED TRAINING seed={seed} fold={fold} ({time.time()-started:.1f}s); outer test remains unevaluated.',flush=True)
    manifest['status']='all_registered_training_completed'
    manifest_path.write_text(json.dumps(manifest,indent=2))
    print('All training complete. Ready for the separate outer-test evaluation.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name',default='research_grade_v3_audited')
    parser.add_argument('--folds',type=int,nargs='+',default=[0,1,2,3,4])
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--ssl-epochs',type=int,default=12)
    parser.add_argument('--epochs',type=int,default=16)
    parser.add_argument('--windows-per-trial',type=int,default=8)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--threads',type=int,default=4)
    train_protocol(parser.parse_args())
