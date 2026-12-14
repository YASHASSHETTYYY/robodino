"""Summarize held-out predictions, with participants as the resampling unit."""
from joint_predict import PRED,MODELS,CONDITIONS,SCENARIOS,ARTIFACTS,GRID,REPEATS
from joint_train import ROOT,SEEDS,FOLDS,BUDGETS,NEURAL,MODS,clean,splits,run_dir
from joint_stats import calibration,confusion,scores,subject_weights,interval,clean_intervals
from research_integrity import verify_integrity_manifest,sha256_file
import numpy as np
import pandas as pd
import shutil
import json

CROSS='joint_cross_dino'
OUT=ROOT/'analysis'
LABELS=['low','mid','high']
def oof(seed,keys,y,fold_rows):
    z=np.empty((len(BUDGETS),len(MODELS),len(CONDITIONS),len(y),3),'f')
    temp=np.empty((len(BUDGETS),len(MODELS),1,len(y),1))
    seen=[]
    for fold in FOLDS:
        with np.load(PRED/f'seed{seed}_fold{fold}.npz') as d:
            idx=d['idx']
            seen.extend(idx)
            assert np.array_equal(d['keys'],keys[idx]) and np.array_equal(d['y'],y[idx])
            assert set(keys[idx,0])==set(splits()[str(fold)]['test'])
            z[:,:,:,idx,:]=d['logits']
            temp[:,:,:,idx,:]=d['temperature'][:,:,None,None,None]
            cm=confusion(y[idx],d['logits'][:,:,0].argmax(-1))
            metrics,_=scores(cm)
            for bi,b in enumerate(BUDGETS):
                for mi,m in enumerate(MODELS):
                    fold_rows.append(dict(seed=seed,fold=fold,budget=b,model=m,
                        classes_predicted=int((cm[bi,mi].sum(0)>0).sum()),temperature=d['temperature'][bi,mi],
                        **{k:v[bi,mi] for k,v in metrics.items()}))
    assert sorted(seen)==list(range(len(y)))
    return z,temp

def get_metrics(keys,y):
    rows=[]
    fold_rows=[]
    preds=[]
    reli=[]
    for seed in SEEDS:
        z,t=oof(seed,keys,y,fold_rows)
        pred=z.argmax(-1)
        preds.append(pred.astype('i1'))
        for bi,b in enumerate(BUDGETS):
            cm=confusion(y,pred[bi])
            metric,_=scores(cm)
            calibrated,bins=calibration(z[bi],y,t[bi])
            raw,_=calibration(z[bi],y,1.)
            reli.append(np.stack(bins))
            metric.update(calibrated)
            metric.update({'raw_'+k:v for k,v in raw.items()})
            for mi,m in enumerate(MODELS):
                for ci,(sc,a,r,s) in enumerate(CONDITIONS):
                    rows.append(dict(seed=seed,budget=b,model=m,scenario=sc,artifact=a,repeat=r,severity=s,
                        snr_db=-20*np.log10(2*s) if s else np.inf,
                        **{k:v[mi,ci] for k,v in metric.items()},
                        **{f'cm_{i}{j}':cm[mi,ci,i,j] for i in range(3) for j in range(3)}))
    np.savez_compressed(OUT/'reliability_bins.npz',
        values=np.array(reli).reshape(len(SEEDS),len(BUDGETS),3,len(MODELS),len(CONDITIONS),15),
        fields=['count','correct_count','confidence_sum'],edges=np.linspace(0,1,16))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'all_metrics.csv',index=False)
    folds=pd.DataFrame(fold_rows)
    folds.to_csv(OUT/'clean_folds.csv',index=False)
    fields=['accuracy','balanced_accuracy','macro_f1','specificity','ece','brier','nll','raw_ece','raw_brier','raw_nll']
    curves=frame.groupby(['budget','model','scenario','artifact','severity'])[fields].mean().reset_index()
    curves.to_csv(OUT/'curves.csv',index=False)
    return np.stack(preds),frame,folds

def summary(pred,keys,y,frame,folds):
    rows=[]
    classes=[]
    contrasts=[]
    masks=frame.scenario=='clean'
    for bi,b in enumerate(BUDGETS):
        p=pred[:,bi,:,0]
        cm=confusion(y,p)
        discrete,details=scores(cm)
        np.save(OUT/f'clean_confusions_{b}.npy',cm)
        boot=clean_intervals(p,y,keys)
        for mi,name in enumerate(MODELS):
            use=frame[masks&(frame.budget==b)&(frame.model==name)]
            r=dict(budget=b,model=name)
            for k,v in boot.items():
                vals=v[:,:,mi].mean(1)*100
                r[k],r[k+'_lo'],r[k+'_hi']=interval(vals)
                r[k+'_seed_sd']=100*discrete[k][:,mi].std(ddof=1)
                assert abs(use[k].mean()*100-r[k])<1e-7
                diff=(v[:,:,MODELS.index(CROSS)]-v[:,:,mi]).mean(1)*100
                point,lo,hi=interval(diff)
                contrasts.append(dict(budget=b,reference=name,metric=k,cross_minus_reference_pp=point,lo=lo,hi=hi))
            for field in ['ece','brier','nll','raw_ece','raw_brier','raw_nll']:
                r[field]=use[field].mean()
            r['collapsed_runs']=int(((folds.budget==b)&(folds.model==name)&(folds.classes_predicted==1)).sum())
            rows.append(r)
            for i,label in enumerate(LABELS):
                classes.append(dict(budget=b,model=name,label=label,support=int((y==i).sum()),
                    **{k:100*v[:,mi,i].mean() for k,v in details.items()},
                    **{'pred_'+l:cm[:,mi,i,j].mean() for j,l in enumerate(LABELS)}))
    pd.DataFrame(rows).to_csv(OUT/'clean.csv',index=False)
    pd.DataFrame(classes).to_csv(OUT/'classwise.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'paired_clean.csv',index=False)
    print(pd.DataFrame(rows).query('budget==100')[['model','accuracy','balanced_accuracy','macro_f1','collapsed_runs']].round(3).to_string(index=False))

def robustness(pred,keys,y):
    weights=subject_weights(keys,y)
    rows=[]
    # Balanced accuracy is linear in per-trial correctness for fixed resample weights.
    correct=(pred==y).mean(0)
    variants=[(CROSS,'dino'),('joint_dino','dino'),('joint_scratch','scratch'),
              ('joint_lr','lr'),('joint_rf','rf'),('joint_svm','svm'),
              (CROSS,'joint_dino'),(CROSS,'joint_scratch'),(CROSS,'opposite_clean_dino')]
    for bi,b in enumerate(BUDGETS):
        clean_acc=correct[bi,:,0]
        noisy=correct[bi,:,1:].reshape(len(MODELS),3,5,REPEATS,4,len(y)).mean(3)
        for name,family in variants:
            j=MODELS.index(name)
            pairs=[]
            for sc,m in enumerate(MODS):
                if family=='opposite_clean_dino':ref=MODS[1-sc]+'_dino'
                elif family.startswith('joint_'):ref=family
                else:ref=m+'_'+family
                u=MODELS.index(ref)
                gap=noisy[j,sc]-noisy[u,sc]
                base=clean_acc[j]-clean_acc[u]
                area=np.trapezoid(np.concatenate([np.zeros_like(gap[:,:1]),gap-base],1),GRID,axis=1)
                pairs.append(np.stack([area,gap.mean(1),noisy[j,sc].mean(1),noisy[u,sc].mean(1)],axis=1))
            paired=np.stack(pairs)
            values=np.concatenate([paired.reshape(-1,4,len(y)),paired.mean(1),paired.mean((0,1))[None]])
            estimates=100*(values.reshape(-1,len(y))@weights.T).reshape(len(values),4,-1)
            conditions=[(m,a) for m in MODS for a in ARTIFACTS]+[(m,'all') for m in MODS]+[('pooled','all')]
            for (m,a),v in zip(conditions,estimates):
                row=dict(budget=b,model=name,reference=family,scenario=m,artifact=a)
                for metric,draws in zip(['degradation_advantage','noisy_ba_gain','joint_noisy_ba','ref_noisy_ba'],v):
                    row[metric],row[metric+'_lo'],row[metric+'_hi']=interval(draws)
                row['cmrs_v1_pp']=row['degradation_advantage'] if family in ('scratch','dino','lr','rf','svm') else np.nan
                rows.append(row)
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'robustness.csv',index=False)
    show=data[(data.model==CROSS)&(data.budget==100)&(data.artifact=='all')]
    print(show.round(3).to_string(index=False))
    primary=show[(show.scenario=='pooled')&(show.reference=='dino')].iloc[0]
    supported=bool(primary.degradation_advantage_lo>0 and primary.noisy_ba_gain_lo>0)
    (OUT/'primary.json').write_text(json.dumps(dict(primary.to_dict(),both_lower_bounds_positive=supported),indent=2))

def main():
    verify_integrity_manifest(PRED)
    layout=json.loads((PRED/'layout.json').read_text())
    assert layout['conditions']==list(map(list,CONDITIONS)) and layout['models']==list(MODELS)
    assert layout['training']==sha256_file(ROOT/'trained.json')
    assert layout['predictor']==sha256_file('joint_predict.py')
    OUT.mkdir(exist_ok=True)
    for f in ('joint_stats.py','joint_analyze.py'): shutil.copy2(f,ROOT/'sources'/f)
    keys,y,_=clean()
    pred,frame,folds=get_metrics(keys,y)
    summary(pred,keys,y,frame,folds)
    robustness(pred,keys,y)

if __name__=='__main__':main()
