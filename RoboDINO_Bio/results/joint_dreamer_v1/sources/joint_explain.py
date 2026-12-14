"""Aggregate cross-attention and fixed-target input replacement on clean held-out trials."""
from joint_train import ROOT,SEEDS,FOLDS,MODS,clean,run_dir,backbone,ResearchClassifier,tensor,normalized
from joint_predict import PRED,MODELS
from joint_analyze import CROSS,OUT
from joint_data import NWIN
from research_integrity import verify_integrity_manifest
import torch
import numpy as np
import pandas as pd
import shutil

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    verify_integrity_manifest(PRED)
    keys,y,x=clean()
    names=['EEG','ECG']
    values=np.full((3,len(y),2,len(names)+2*NWIN),np.nan)
    for si,s in enumerate(SEEDS):
        for fold in FOLDS:
            folder=run_dir(s,fold)
            model=ResearchClassifier(backbone([a.shape[-1] for a in x],'joint'),3)
            model.load_state_dict(torch.load(folder/'100'/f'{CROSS}.pt',weights_only=True))
            model.eval()
            with np.load(PRED/f'seed{s}_fold{fold}.npz') as d:
                idx=d['idx']
                z=d['logits'][-1,MODELS.index(CROSS),0]
                temp=d['temperature'][-1,MODELS.index(CROSS)]
            with np.load(folder/'norm.npz') as stats:
                X=[tensor(normalized(a[idx],stats[m+'_mu'],stats[m+'_sd'])) for m,a in zip(MODS,x)]
            logits=model(*X)
            np.testing.assert_allclose(logits.numpy(),z,atol=2e-5)
            targets=logits.argmax(1,keepdim=True)
            def score(a):
                return (a/temp).softmax(1).gather(1,targets).squeeze(1)
            original=score(logits)
            b=model.backbone
            e,et,_=b.eeg(X[0])
            c,ct,_=b.ecg(X[1])
            for mi,(layer,query,tokens) in enumerate(((b.c_to_e,c,et),(b.e_to_c,e,ct))):
                _,att=layer(query[:,None],tokens,tokens,need_weights=True)
                values[si,idx,mi,:NWIN]=att[:,0].numpy()
                np.testing.assert_allclose(att.sum(-1).numpy(),1,atol=1e-6)
                for j,subset in enumerate([*range(NWIN),slice(None)]):
                    changed=list(X)
                    changed[mi]=X[mi].clone()
                    changed[mi][:,:,subset]=0
                    diff=(original-score(model(*changed))).numpy()
                    values[si,idx,mi,NWIN+j]=diff
                    if j==NWIN: values[si,idx,mi,-1]=np.abs(diff)
    assert np.isfinite(values).all()
    np.savez_compressed(OUT/'attention.npz',keys=keys,attention=values[:,:,:,:NWIN],
        window_drop=values[:,:,:,NWIN:2*NWIN],modality_drop=values[:,:,:,-2])
    rows=[]
    for m,name in enumerate(names):
        v=values[:,:,m].mean((0,1))
        for j in range(NWIN):
            rows.append(dict(source=name,seconds_before_end=60-6*j,attention_pct=100*v[j],
                       removal_drop_pp=100*v[NWIN+j],full_removal_pp=100*v[-2],mean_abs_full_removal_pp=100*v[-1]))
    pd.DataFrame(rows).to_csv(OUT/'attention.csv',index=False)
    shutil.copy2('joint_explain.py',ROOT/'sources/joint_explain.py')
    print('Reproduced all 1,242 clean cross-DINO logits and exported attributions.')
    print(pd.DataFrame(rows).groupby('source').mean().to_string())

if __name__=='__main__':main()
