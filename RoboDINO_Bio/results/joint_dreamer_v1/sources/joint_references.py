"""Supplementary matched clean controls added after primary analysis."""
from joint_train import (ROOT,SEEDS,FOLDS,RUNS,clean,splits,normalized,run_dir,macro,fit_temperature,
    research_seed,stable_seed,classical_x)
from joint_data import filtered
from joint_predict import verify,PRED,MODELS
from joint_stats import calibration,clean_intervals,interval,confusion,scores
from research_integrity import verify_integrity_manifest,write_integrity_manifest
from scipy.io import loadmat
from scipy.special import softmax
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from concurrent.futures import ProcessPoolExecutor
from torch import nn
import torch
import numpy as np
import pandas as pd
import joblib
import shutil
import json

REF=ROOT/'matched_references'

class EEGNet(nn.Module):
    """PyTorch adaptation of Lawhern et al., EEGNet-8,2 at 128 Hz."""
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(nn.ZeroPad2d((31,32,0,0)),nn.Conv2d(1,8,(1,64),bias=False),nn.BatchNorm2d(8))
        self.spatial=nn.Conv2d(8,16,(14,1),groups=8,bias=False)
        self.rest=nn.Sequential(nn.BatchNorm2d(16),nn.ELU(),nn.AvgPool2d((1,4)),nn.Dropout(.5),
            nn.ZeroPad2d((7,8,0,0)),nn.Conv2d(16,16,(1,16),groups=16,bias=False),
            nn.Conv2d(16,16,1,bias=False),nn.BatchNorm2d(16),nn.ELU(),nn.AvgPool2d((1,8)),nn.Dropout(.5),nn.Flatten())
        self.out=nn.Linear(16*24,3)

    def forward(self,x):
        return self.out(self.rest(self.spatial(self.temporal(x[:,None]))))

    @torch.no_grad()
    def constrain(self):
        for layer,limit in [(self.spatial,1.),(self.out,.25)]:
            layer.weight.renorm_(2,0,limit)

@torch.no_grad()
def pool(model,x):
    model.eval()
    z=torch.cat([model(v) for v in x.flatten(0,1).split(64)])
    return z.softmax(1).reshape(len(x),10,3).mean(1).log().numpy()

def fit(pair):
    torch.set_num_threads(1)
    seed,f=pair
    keys,y,features=clean()
    train,val,test=[np.flatnonzero(np.isin(keys[:,0],splits()[str(f)][p])) for p in ('train','val','test')]
    data=np.load(REF/'filtered_eeg.npy',mmap_mode='r')
    mu=data[train].mean((0,1,3),keepdims=True)
    sd=data[train].std((0,1,3),keepdims=True)
    x=torch.tensor(normalized(data,mu,sd))
    research_seed(stable_seed(seed,f,'eegnet'))
    model=EEGNet().to(memory_format=torch.channels_last)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    target=torch.tensor(y,dtype=torch.long)
    weight=torch.tensor(1/np.bincount(y[train]),dtype=torch.float32)
    best=-1
    # One random permutation of ten nonoverlapping windows per trial, one per epoch.
    order=torch.rand(len(train),10).argsort(1)
    for epoch in range(10):
        model.train()
        for batch in torch.randperm(len(train)).split(32):
            i=train[batch.numpy()]
            z=model(x[i,order[batch,epoch]])
            loss=nn.functional.cross_entropy(z,target[i],weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.constrain()
        if epoch%2==1:
            valz=pool(model,x[val])
            score=macro(y[val],valz.argmax(1))
            if score>best:
                best=score
                chosen=epoch+1
                temp=fit_temperature(valz,y[val])
                torch.save(model.state_dict(),REF/f'eegnet_{seed}_{f}.pt')
    model.load_state_dict(torch.load(REF/f'eegnet_{seed}_{f}.pt',weights_only=True))
    z=pool(model,x[test])
    with np.load(run_dir(seed,f)/'norm.npz') as stats:
        a=classical_x([normalized(features[0],stats['eeg_mu'],stats['eeg_sd'])],'eeg')
    gp=make_pipeline(StandardScaler(),GaussianProcessClassifier(kernel=RBF(np.sqrt(a.shape[1])),
                     optimizer=None,random_state=seed)).fit(a[train],y[train])
    gp_temp=fit_temperature(np.log(gp.predict_proba(a[val])),y[val])
    joblib.dump(gp,REF/f'gp_{seed}_{f}.joblib')
    np.savez(REF/f'pred_{seed}_{f}.npz',idx=test,y=y[test],mu=mu,sd=sd,epoch=chosen,
             z=np.stack([z,np.log(gp.predict_proba(a[test]))]),temperature=[temp,gp_temp])
    print('Reference models evaluated',pair,flush=True)

def summarize():
    keys,y,_=clean()
    z=np.zeros((3,3,len(y),3))
    t=np.zeros((3,3,len(y),1))
    for si,seed in enumerate(SEEDS):
        for f in FOLDS:
            with np.load(REF/f'pred_{seed}_{f}.npz') as a,np.load(PRED/f'seed{seed}_fold{f}.npz') as d:
                idx=a['idx']
                np.testing.assert_array_equal(idx,d['idx'])
                mi=MODELS.index('joint_cross_dino')
                z[si,:2][:,idx]=a['z']
                t[si,:2][:,idx]=a['temperature'][:,None,None]
                z[si,2,idx]=d['logits'][-1,mi,0]
                t[si,2,idx]=d['temperature'][-1,mi]
    assert np.all(t>0)
    pred=z.argmax(-1)
    boot=clean_intervals(pred,y,keys)
    prob,_=calibration(z,y,t)
    cm=confusion(y,pred)
    _,details=scores(cm)
    rows=[]
    for i,name in enumerate(['EEGNet-8,2 adaptation','Gaussian process EEG','Joint cross-DINO']):
        row=dict(model=name)
        for k,v in boot.items():
            row[k],row[k+'_lo'],row[k+'_hi']=interval(100*v[:,:,i].mean(1))
        row['delta_f1'],row['delta_lo'],row['delta_hi']=interval(100*(boot['macro_f1'][:,:,2]-boot['macro_f1'][:,:,i]).mean(1))
        row.update({k:v[:,i].mean() for k,v in prob.items()})
        for j,c in enumerate(['low','mid','high']):row[c+'_recall']=100*details['recall'][:,i,j].mean()
        rows.append(row)
    np.save(REF/'confusions.npy',cm)
    df=pd.DataFrame(rows)
    df.to_csv(REF/'summary.csv',index=False)
    print(df.round(3).to_string(index=False))

def main():
    verify()
    verify_integrity_manifest(PRED)
    REF.mkdir(exist_ok=True)
    shutil.copy2('joint_references.py',ROOT/'sources/joint_references.py')
    d=loadmat('DREAMER.mat',squeeze_me=True,struct_as_record=False)['DREAMER']
    np.save(REF/'filtered_eeg.npy',np.stack([filtered(x,0) for p in d.Data for x in p.EEG.stimuli]))
    del d
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(fit,RUNS))
    summarize()
    write_integrity_manifest(REF,REF.glob('*'))

if __name__=='__main__':main()
