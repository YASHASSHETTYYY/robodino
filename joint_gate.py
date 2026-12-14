"""Exploratory follow-up after seeing primary results. Keep the original study sealed."""
from joint_predict import PRED,MODELS,CONDITIONS,ARTIFACTS,REPEATS,GRID,verify,inputs
from joint_train import ROOT,SEEDS,FOLDS,MODS,clean,splits,run_dir,normalized
from joint_stats import subject_weights,interval,calibration,confusion,scores,clean_intervals
from robodino_benchmark import fit_temperature
from research_integrity import verify_integrity_manifest,write_integrity_manifest
from sklearn.ensemble import RandomForestClassifier
from scipy.special import softmax
from pathlib import Path
import joblib
import shutil
import pandas as pd
import numpy as np
from joint_data import DATA

GATE=ROOT/'exploratory_fusion'
FAMILIES=('dino','svm')
NAMES=('static_dino','gated_dino','static_svm','gated_svm')
def quality_features(x):
    # Per-trial spectral deviation and variability relative to training participants.
    return np.concatenate([x.mean(-2),x.std(-2),np.abs(x).mean(-2)],-1)

def quality(x,train,val,test,stats,fold):
    testx=inputs(x,test,stats)
    weights=[]
    val_weights=[]
    for m,raw,grid in zip(MODS,x,testx):
        def featurize(a):
            return quality_features(normalized(a,stats[m+'_mu'],stats[m+'_sd']))
        normal=featurize(raw[train])
        # Noise detector trains only on training subjects, with one independent draw
        # per artifact and severity. Each channel has its own detector.
        noisy=np.concatenate([featurize(np.load(DATA/f'{m}_{a}_0.npy',mmap_mode='r')[:,train])
                              for a in ARTIFACTS],axis=0).reshape(-1,normal.shape[-1])
        model=RandomForestClassifier(n_estimators=96,class_weight='balanced',min_samples_leaf=2,
                                     n_jobs=1,random_state=410+fold)
        model.fit(np.vstack([normal,noisy]),np.r_[np.ones(len(normal)),np.zeros(len(noisy))])
        joblib.dump(model,GATE/f'{m}_quality_fold{fold}.joblib')
        features=quality_features(grid)
        weights.append(model.predict_proba(features.reshape(-1,features.shape[-1]))[:,1].reshape(grid.shape[:2]))
        val_weights.append(model.predict_proba(featurize(raw[val]))[:,1])
    # Match cached single-sensor variants to benchmark rows. Fusion receives no condition ID.
    n=len(ARTIFACTS)*REPEATS*(len(GRID)-1)
    v=np.arange(1,n+1)
    z=np.zeros(n,dtype=int)
    return np.stack(val_weights),np.stack([weights[0][np.r_[0,v,z,v]],weights[1][np.r_[0,z,v,v]]])

def fuse(p,q,adaptive):
    # Shape (EEG expert, ECG expert, joint expert) x ... x 3
    e,c=q if adaptive else np.ones_like(q)
    weights=np.stack([e,c,2*e*c])
    weights=np.where(weights.sum(0,keepdims=True)>0,weights,np.ones_like(weights))
    return np.log(np.maximum((p*weights[...,None]).sum(0)/weights.sum(0)[...,None],1e-12))

def main():
    verify()
    verify_integrity_manifest(PRED)
    GATE.mkdir(exist_ok=True)
    shutil.copy2('joint_gate.py',ROOT/'sources/joint_gate.py')
    keys,y,x=clean()
    shape=(len(SEEDS),len(NAMES),len(CONDITIONS),len(y))
    logits=np.zeros((*shape,3),'f')
    base=np.zeros((*shape,2),'i1')
    temp=np.zeros((len(SEEDS),len(NAMES),1,len(y),1))
    q=np.zeros((2,len(CONDITIONS),len(y)))
    for fold in FOLDS:
        s=splits()[str(fold)]
        train,val,test=[np.flatnonzero(np.isin(keys[:,0],s[p])) for p in ('train','val','test')]
        with np.load(run_dir(SEEDS[0],fold)/'norm.npz') as stats:
            vq,tq=quality(x,train,val,test,stats,fold)
        q[:,:,test]=tq
        for si,seed in enumerate(SEEDS):
            with np.load(PRED/f'seed{seed}_fold{fold}.npz') as d, np.load(run_dir(seed,fold)/'100/validation.npz') as dv:
                assert np.array_equal(test,d['idx']) and np.array_equal(val,dv['val'])
                for ni,name in enumerate(NAMES):
                    family=name.split('_')[1]
                    experts=['eeg_'+family,'ecg_'+family,'joint_cross_dino' if family=='dino' else 'joint_svm']
                    ids=[MODELS.index(k) for k in experts]
                    temperatures=d['temperature'][-1,ids]
                    v=softmax(np.stack([dv[m] for m in experts])/temperatures[:,None,None],-1)
                    p=softmax(d['logits'][-1,ids]/temperatures[:,None,None,None],-1)
                    adaptive=name.startswith('gated')
                    t=fit_temperature(fuse(v,vq,adaptive),y[val])
                    logits[si,ni][:,test]=fuse(p,tq,adaptive)
                    temp[si,ni][:,test]=t
                    base[si,ni][:,test]=p[:2].argmax(-1).transpose(1,2,0)
    assert (temp>0).all()
    pred=logits.argmax(-1)
    np.savez_compressed(GATE/'oof.npz',names=NAMES,keys=keys,y=y,quality=q,logits=logits,temperature=temp)
    boot=clean_intervals(pred[:,:,0],y,keys)
    w=subject_weights(keys,y)
    rows=[]
    by_condition=[]
    correct=(pred==y).mean(0)
    controls=(base==y[:,None]).mean(0)
    for i,name in enumerate(NAMES):
        row=dict(model=name)
        for k,v in boot.items():
            row[k],row[k+'_lo'],row[k+'_hi']=interval(100*v[:,:,i].mean(1))
        disc,_=scores(confusion(y,pred[:,i]))
        prob,_=calibration(logits[:,i],y,temp[:,i])
        for j,(sc,a,r,s) in enumerate(CONDITIONS):
            by_condition.append(dict(model=name,scenario=sc,artifact=a,repeat=r,severity=s,
                                     **{k:v[:,j].mean() for k,v in {**disc,**prob}.items()}))
        row.update({k:v[:,0].mean() for k,v in prob.items()})
        n=(len(CONDITIONS)-1)//3
        gap=[]
        for mi in range(2):
            sub=np.r_[0,np.arange(1+mi*n,1+(mi+1)*n)]
            gap.append(correct[i,sub]-controls[i,sub,:,mi])
        diff=np.mean(gap,0)
        noisy=diff[1:].reshape(5,3,4,len(y)).mean((0,1))
        area=np.trapezoid(np.vstack([np.zeros(len(y)),noisy-diff[0]]),GRID,axis=0)
        for key,values in [('cmrs',area),('noisy_gain',noisy.mean(0)),
                ('noisy_ba',correct[i,1:1+2*n].mean(0)),
                ('gain_vs_static',(correct[i,1:1+2*n]-correct[i-i%2,1:1+2*n]).mean(0))]:
            row[key],row[key+'_lo'],row[key+'_hi']=interval(100*(w@values))
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(GATE/'summary.csv',index=False)
    pd.DataFrame(by_condition).to_csv(GATE/'conditions.csv',index=False)
    write_integrity_manifest(GATE,GATE.glob('*'))
    print(df.round(3).to_string(index=False))

if __name__=='__main__':main()
