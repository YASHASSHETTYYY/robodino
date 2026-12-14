"""Diagnose the existing pilot using training and validation data only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from robodino_training import ResearchBackbone,research_seed
from robodino_benchmark import prediction_metrics
from run_eeg_study import EEGStudyDataset


def main():
    torch.set_num_threads(4)
    root=Path('RoboDINO_Bio/results/eeg_explainability_pilot')
    out=Path('RoboDINO_Bio/results/research_repair/diagnostics');out.mkdir(parents=True,exist_ok=True)
    config=json.loads((root/'study_config.json').read_text())
    windows=pd.read_csv(root/'preprocessed/windows.csv')
    eeg=np.load(root/'preprocessed/eeg.npy',mmap_mode='r')
    with np.load(root/'training_normalization.npz') as norm:
        datasets={p:EEGStudyDataset(eeg,windows,config['split'][p],norm['mean'],norm['std'],512)
                  for p in ('train','val')}
    notebook=json.loads(Path('robo-dino-model-67947a.ipynb').read_text(encoding='utf-8'))
    namespace={'torch':torch,'nn':nn,'F':F}
    exec(''.join(notebook['cells'][15]['source']),namespace)
    def factory(modality):return namespace['SignalEncoder'](14,64,8,'channel_time',32,2,2,2.,0.)
    results=[];diagnostics={}
    for name in ('random','dino'):
        research_seed(42)
        model=ResearchBackbone(factory,32,2,'eeg')
        if name=='dino':model.load_state_dict(torch.load(root/'pretrained_teacher_backbone.pt',map_location='cpu',weights_only=True))
        model.eval();features={};meta={}
        for part,ds in datasets.items():
            cache=out/f'{name}_{part}_features.npz'
            if cache.exists():
                with np.load(cache) as data:features[part]=data['features']
            else:
                batches=[]
                with torch.no_grad():
                    for e,c,_,_ in DataLoader(ds,batch_size=128,shuffle=False):batches.append(model(e,c)['eeg'].numpy())
                features[part]=np.concatenate(batches)
                np.savez_compressed(cache,features=features[part],window_id=ds.windows.index.to_numpy())
            frame=ds.windows[['subject','trial_idx','label']].reset_index(drop=True).copy()
            frame[[f'f{i}' for i in range(32)]]=features[part]
            meta[part]=frame.groupby(['subject','trial_idx'],sort=True).agg(
                {**{'label':'first'},**{f'f{i}':'mean' for i in range(32)}}).reset_index()
        centered=features['train']-features['train'].mean(0)
        singular=np.linalg.svd(centered,compute_uv=False)
        power=singular**2;power=power/power.sum()
        diagnostics[name]={'mean_feature_std':float(centered.std(0).mean()),
            'effective_rank':float(np.exp(-np.sum(power*np.log(np.maximum(power,1e-12))))),
            'train_window_counts':np.bincount(datasets['train'].y,minlength=3).tolist(),
            'train_trial_counts':meta['train'].label.value_counts().sort_index().to_dict()}
        columns=[f'f{i}' for i in range(32)]
        for regularization in (0.01,.1,1.,10.):
            classifier=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,
                class_weight='balanced',C=regularization))
            classifier.fit(meta['train'][columns].to_numpy(),meta['train'].label.to_numpy())
            z=classifier.decision_function(meta['val'][columns].to_numpy())
            metrics,cm,_,_=prediction_metrics(z,meta['val'].label.to_numpy())
            results.append(dict(encoder=name,C=regularization,unit='trial',**metrics,
                                predicted_counts=cm.sum(0).tolist(),recalls=(cm.diagonal()/cm.sum(1)).tolist()))
            print(results[-1],flush=True)
    pd.DataFrame(results).to_csv(out/'validation_probe_diagnostics.csv',index=False)
    (out/'feature_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    print('Training/validation diagnosis complete. No test predictions were loaded.',flush=True)


if __name__=='__main__':main()
