"""Evaluate every registered outer fold after all training is complete."""
import argparse
import json
import os
import sys
import hashlib
from pathlib import Path
# Select archived dependencies before importing any project module.
_early=argparse.ArgumentParser(add_help=False)
_early.add_argument('--source-dir',type=Path)
_source_args,_=_early.parse_known_args()
_SOURCE_ROOT=(_source_args.source_dir or Path(__file__).parent).resolve()
if _source_args.source_dir:sys.path.insert(0,str(_SOURCE_ROOT))
os.environ.setdefault('MPLCONFIGDIR',str(Path.cwd()/'.cache'/'matplotlib'))
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
import matplotlib.pyplot as plt

from robodino_training import ResearchClassifier,TorchPredictor
from robodino_benchmark import prediction_metrics
from classwise_evaluation import metrics_from_cm
from run_eeg_study import prepare_eeg,predict_dataset
from run_research_grade import (file_sha,make_backbone,build_datasets,extract_window_features,
    extract_spectral_features,pool_trial_features)
from research_evaluation import (aggregate_trials,clustered_seed_summary,labels_to_cm,discrete_metrics)
from research_integrity import runtime_versions,verify_integrity_manifest


def canonical(record):
    order=np.lexsort((record['keys'][:,1],record['keys'][:,0]))
    return {key:np.asarray(value)[order] for key,value in record.items()}


def paired_delta(a,b,n_boot=1000,seed=42):
    seeds=sorted(a)
    if seeds!=sorted(b):raise ValueError('Paired models have different training seeds.')
    subjects=np.unique(a[seeds[0]]['subject'])
    matrices=[]
    for model in (a,b):
        matrices.append(np.asarray([[labels_to_cm(model[s]['y'][model[s]['subject']==subject],
            model[s]['pred'][model[s]['subject']==subject]) for subject in subjects] for s in seeds]))
    for s in seeds:
        for key in ('keys','y','subject'):
            if not np.array_equal(a[s][key],b[s][key]):raise ValueError('Unpaired subject/trial predictions.')
    def contrast(indices):
        estimates=[np.mean([discrete_metrics(cms[indices].sum(0)) for cms in models],axis=0)
                   for models in matrices]
        return estimates[0]-estimates[1]
    point=contrast(np.arange(len(subjects)))
    rng=np.random.default_rng(seed)
    draws=np.asarray([contrast(rng.integers(len(subjects),size=len(subjects))) for _ in range(n_boot)])
    return point,np.percentile(draws,2.5,axis=0),np.percentile(draws,97.5,axis=0)


def plot_results(summary,matrices,root,seeds,folds):
    names=list(matrices)
    fig,axes=plt.subplots(2,3,figsize=(14,9),constrained_layout=True)
    for ax,name in zip(axes.flat,names):
        cm=matrices[name]
        values=100*cm/cm.sum(1,keepdims=True)
        im=ax.imshow(values,cmap='Blues',vmin=0,vmax=100)
        for i in range(3):
            for j in range(3):
                value=values[i,j]
                ax.text(j,i,f'{value:.1f}%',ha='center',va='center',color='white' if value>50 else 'black')
        ax.set(xticks=range(3),yticks=range(3),xticklabels=['low','mid','high'],yticklabels=['low','mid','high'],
               xlabel='Predicted',ylabel='True',title=name)
    fig.suptitle(f'Out-of-fold trial recall: {summary.n_trials_per_seed.iloc[0]} trials / '
        f'{summary.n_subjects.iloc[0]} participants; mean over {len(seeds)} training seeds')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Row percent')
    for ext in ('png','pdf'):fig.savefig(root/f'oof_confusion_comparison.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fields=['accuracy','macro_f1','sensitivity','specificity']
    fig,axes=plt.subplots(1,4,figsize=(17,5),constrained_layout=True)
    for ax,field in zip(axes,fields):
        point=summary[f'{field}_pct'].to_numpy()
        lower=summary[f'{field}_ci95_lo'].to_numpy();upper=summary[f'{field}_ci95_hi'].to_numpy()
        ax.bar(np.arange(len(summary)),point,color='steelblue')
        ax.errorbar(np.arange(len(summary)),point,yerr=np.maximum(0,np.stack([point-lower,upper-point])),
                    fmt='none',ecolor='black',capsize=3)
        ax.set(xticks=np.arange(len(summary)),xticklabels=summary.model.tolist(),
               ylim=(0,100),title=field.replace('_',' '),ylabel='Percent')
        ax.tick_params(axis='x',labelrotation=65)
    fig.suptitle(f'{len(folds)} subject folds, {len(seeds)} seeds: mean metrics with participant-clustered 95% intervals')
    for ext in ('png','pdf'):fig.savefig(root/f'primary_metrics.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def evaluate(args):
    if args.bootstrap<1:raise ValueError('At least one bootstrap draw is required.')
    torch.set_num_threads(args.threads)
    root=Path('RoboDINO_Bio/results')/args.run_name
    manifest=json.loads((root/'protocol.json').read_text());identity=manifest['identity']
    if manifest['status']!='all_registered_training_completed':
        raise RuntimeError('All registered runs must finish training before outer-test evaluation.')
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    if fingerprint!=manifest['fingerprint']:raise RuntimeError('Protocol identity does not match its fingerprint.')
    for name,checksum in identity['source_sha256'].items():
        if file_sha(_SOURCE_ROOT/name)!=checksum:raise RuntimeError(f'{name} changed since protocol freeze.')
        if name=='evaluate_research_grade.py' and file_sha(__file__)!=checksum:
            raise RuntimeError('Execute the archived evaluator entrypoint to replay this protocol.')
    source=(root/'encoder_definition.py').read_text(encoding='utf-8')
    if hashlib.sha256(source.encode()).hexdigest()!=identity['encoder_source_sha256']:
        raise RuntimeError('Saved encoder definition changed since protocol freeze.')
    expected_versions=identity.get('runtime_versions',manifest.get('versions',{}))
    if any(runtime_versions().get(name)!=value for name,value in expected_versions.items()):
        raise RuntimeError('Runtime differs from the recorded experiment environment.')
    verified_artifact_runs=0
    legacy_artifact_runs=0
    for seed in identity['seeds']:
        for fold in identity['folds']:
            complete=json.loads((root/f'seed{seed}/fold{fold}/training_complete.json').read_text())
            if complete['fingerprint']!=manifest['fingerprint']:raise RuntimeError('Mixed training protocols.')
            output=root/f'seed{seed}/fold{fold}'
            if complete.get('artifact_integrity_required') or (output/'artifact_integrity.json').exists():
                verify_integrity_manifest(output)
                verified_artifact_runs+=1
            else:legacy_artifact_runs+=1
    if getattr(args,'verify_only',False):
        print(f'Registered source, encoder, runtime and completion checks passed; '
              f'{verified_artifact_runs} runs passed artifact verification.')
        if legacy_artifact_runs:
            print(f'{legacy_artifact_runs} legacy runs have no pre-existing artifact manifests; '
                  'their artifacts cannot be retrospectively verified by checksum.')
        return
    eeg,trials,windows,metadata=prepare_eeg(Path(identity.get('preprocessing_cache',
        'RoboDINO_Bio/results/eeg_explainability_pilot')))
    if metadata['dataset_sha256']!=identity['dataset_sha256']:raise RuntimeError('Dataset changed.')
    oof={name:{} for name in identity['models']};run_rows=[];class_rows=[];audit_rows=[]
    window_rows=[]
    for seed in identity['seeds']:
        records={name:[] for name in identity['models']}
        for fold in identity['folds']:
            output=root/f'seed{seed}/fold{fold}'
            split=identity['splits']['folds'][str(fold)]
            datasets,mean,std=build_datasets(eeg,windows,metadata,split,identity['windows_per_trial'])
            with np.load(output/'normalization.npz') as normalizer:
                np.testing.assert_allclose(mean,normalizer['mean']);np.testing.assert_allclose(std,normalizer['std'])
            ds=datasets['test'];selection=json.loads((output/'model_selection.json').read_text())
            for name in identity['models']:
                temperature=selection[name]['temperature']
                if name in ('vit_scratch','dino_finetuned'):
                    model=ResearchClassifier(make_backbone(source),3)
                    model.load_state_dict(torch.load(output/name/'classifier_best.pt',map_location='cpu',weights_only=True))
                    audit=json.loads((output/name/'finetuning_audit.json').read_text())
                    if audit['backbone_update_l2']<=0:raise RuntimeError('An encoder failed to update.')
                    audit_rows.append(dict(seed=seed,fold=fold,model=name,**audit))
                    window_z=predict_dataset(TorchPredictor(model,torch.device('cpu')),ds,128)
                    z,y,keys=aggregate_trials(window_z,ds.y,ds.windows[['subject','trial_idx']].to_numpy())
                    metrics,_,_,_=prediction_metrics(window_z,ds.y)
                    window_rows.append(dict(seed=seed,fold=fold,model=name,unit='window_raw_diagnostic',**metrics))
                    np.savez_compressed(output/f'window_preds_{name}.npz',logits=window_z,y=ds.y,
                        subject=ds.subject,keys=ds.windows[['subject','trial_idx']].to_numpy(),
                        window_id=ds.windows.index.to_numpy())
                elif name=='majority':
                    keys=ds.windows[['subject','trial_idx']].drop_duplicates().sort_values(['subject','trial_idx']).to_numpy()
                    y=ds.windows.groupby(['subject','trial_idx'],sort=True).label.first().to_numpy()
                    z=np.tile(np.log(np.maximum(selection[name]['class_prior'],1e-12)),(len(y),1))
                else:
                    if name=='spectral_logreg':features=extract_spectral_features(ds)
                    else:
                        backbone=make_backbone(source)
                        weight=output/('dino_backbone.pt' if name=='dino_linear_probe' else 'random_backbone.pt')
                        backbone.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
                        features=extract_window_features(backbone,ds)
                    features,y,keys=pool_trial_features(features,ds)
                    estimator=joblib.load(output/name/'probe.joblib')
                    if not np.array_equal(estimator.classes_,[0,1,2]):raise ValueError('Probe class order mismatch.')
                    z=estimator.decision_function(features)
                metrics,cm,probs,_=prediction_metrics(z,y,temperature)
                _,per_class,bundle=metrics_from_cm(cm)
                row=dict(seed=seed,fold=fold,model=name,unit='trial',n_trials=len(y),
                    collapsed=int(np.count_nonzero(cm.sum(0))==1),n_predicted_classes=int(np.count_nonzero(cm.sum(0))),
                    validation_predicted_counts=selection[name].get('validation_predicted_counts'),
                    accuracy_pct=bundle['accuracy_pct'],macro_f1_pct=bundle['macro_f1_pct'],
                    sensitivity_pct=bundle['balanced_accuracy_pct'],
                    specificity_pct=float(np.mean([r['specificity_pct'] for r in per_class])),
                    ece=metrics['ece'],brier=metrics['brier'],nll=metrics['nll'])
                run_rows.append(row)
                records[name].append(dict(y=y,pred=probs.argmax(1),subject=keys[:,0],keys=keys,probs=probs,
                                           fold=np.full(len(y),fold)))
                np.savez_compressed(output/f'trial_preds_{name}.npz',logits=z,probs=probs,y=y,keys=keys,
                    subject=keys[:,0],class_names=np.asarray(['low','mid','high']),temperature=temperature)
            print(f'OUTER EVALUATION complete: seed={seed}, fold={fold}',flush=True)
        for name in identity['models']:
            combined=canonical({key:np.concatenate([row[key] for row in records[name]]) for key in records[name][0]})
            if len(np.unique(combined['keys'],axis=0))!=len(combined['keys']):raise ValueError('Trial tested twice within one seed.')
            if set(identity['folds'])==set(range(5)):
                expected=trials.sort_values(['subject','trial_idx'])
                np.testing.assert_array_equal(combined['keys'],expected[['subject','trial_idx']].to_numpy())
                np.testing.assert_array_equal(combined['y'],expected.label.to_numpy())
            oof[name][seed]=combined
            np.savez_compressed(root/f'oof_seed{seed}_{name}.npz',**combined)
    runs=pd.DataFrame(run_rows);runs.to_csv(root/'outer_fold_metrics.csv',index=False)
    pd.DataFrame(audit_rows).to_csv(root/'encoder_update_audits.csv',index=False)
    pd.DataFrame(window_rows).to_csv(root/'window_diagnostic_metrics.csv',index=False)
    summaries=[];matrices={};per_seed_rows=[]
    fields=['accuracy','macro_f1','sensitivity','specificity']
    for name,predictions in oof.items():
        estimate=clustered_seed_summary(predictions,n_boot=args.bootstrap,seed=42)
        calibration=[prediction_metrics(np.log(np.maximum(value['probs'],1e-12)),value['y'])[0]
                     for value in predictions.values()]
        row=dict(model=name,n_subjects=estimate['n_subjects'],n_trials_per_seed=estimate['n_trials'],
            n_seeds=len(identity['seeds']),collapsed_outer_runs=int(runs[runs.model==name].collapsed.sum()),
            ece=float(np.mean([value['ece'] for value in calibration])),
            brier=float(np.mean([value['brier'] for value in calibration])),
            nll=float(np.mean([value['nll'] for value in calibration])))
        cms=[]
        for index,seed in enumerate(sorted(predictions)):
            value=predictions[seed]
            cm=labels_to_cm(value['y'],value['pred']);cms.append(cm)
            _,classes,_=metrics_from_cm(cm)
            for c in classes:class_rows.append(dict(model=name,seed=seed,**c))
            per_seed_rows.append(dict(model=name,seed=seed,**dict(zip([f'{f}_pct' for f in fields],estimate['per_seed'][index]))))
        for index,field in enumerate(fields):
            row[f'{field}_pct']=estimate['point'][index]
            row[f'{field}_seed_std']=estimate['seed_std'][index]
            row[f'{field}_ci95_lo']=estimate['ci_lo'][index]
            row[f'{field}_ci95_hi']=estimate['ci_hi'][index]
        matrices[name]=np.mean(cms,axis=0)
        pd.DataFrame(matrices[name],index=['low','mid','high'],columns=['low','mid','high']).to_csv(root/f'{name}_mean_confusion.csv')
        summaries.append(row)
    summary=pd.DataFrame(summaries);summary.to_csv(root/'primary_summary.csv',index=False)
    pd.DataFrame(per_seed_rows).to_csv(root/'oof_metrics_by_seed.csv',index=False)
    classes=pd.DataFrame(class_rows);classes.to_csv(root/'classwise_by_seed.csv',index=False)
    classes.groupby(['model','class']).agg(support=('support','first'),
        recall_pct=('recall_pct','mean'),recall_seed_std=('recall_pct','std'),
        precision_pct=('precision_pct','mean'),f1_pct=('f1_pct','mean'),specificity_pct=('specificity_pct','mean')
        ).to_csv(root/'classwise_summary.csv')
    point,lo,hi=paired_delta(oof['dino_finetuned'],oof['vit_scratch'],args.bootstrap)
    pd.DataFrame([dict(metric=field,delta_dino_minus_scratch_pp=point[i],ci95_lo=lo[i],ci95_hi=hi[i])
        for i,field in enumerate(fields)]).to_csv(root/'paired_dino_vs_scratch.csv',index=False)
    plot_results(summary,matrices,root,identity['seeds'],identity['folds'])
    (root/'evaluation_complete.json').write_text(json.dumps(dict(
        fingerprint=manifest['fingerprint'],n_registered_runs=len(identity['folds'])*len(identity['seeds']),
        n_unique_participants=int(summary.n_subjects.iloc[0]),n_unique_trials=int(summary.n_trials_per_seed.iloc[0]),
        bootstrap_repeats=args.bootstrap,uncertainty_unit='participant; seeds kept paired',
        external_validation=False),indent=2))
    print(summary[['model','accuracy_pct','macro_f1_pct','sensitivity_pct','specificity_pct','collapsed_outer_runs']].to_string(index=False),flush=True)
    print('Research evaluation saved to',root,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name',default='research_grade_v3_audited')
    parser.add_argument('--source-dir',type=Path,help='Archived frozen_sources directory for legacy replay.')
    parser.add_argument('--verify-only',action='store_true',help='Check provenance without regenerating results.')
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--bootstrap',type=int,default=1000)
    evaluate(parser.parse_args())
