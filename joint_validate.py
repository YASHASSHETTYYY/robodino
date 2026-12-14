"""Independent checks against the raw DREAMER labels and archived prediction logits."""
from joint_train import ROOT,SEEDS,FOLDS,BUDGETS,MODS,NEURAL,clean,splits,run_dir,selection
from joint_analyze import OUT,CROSS
from joint_predict import verify,PRED,CONDITIONS,MODELS
from joint_data import GRID,ARTIFACTS
from robodino_benchmark import cmrs_v1,fit_temperature
from research_integrity import verify_integrity_manifest
from scipy.io import loadmat
from scipy.special import softmax
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,confusion_matrix
import numpy as np
import pandas as pd
import json
import shutil

def main():
    verify()
    for p in (PRED,ROOT/'exploratory_fusion',ROOT/'matched_references'):
        verify_integrity_manifest(p)
    keys,y,_=clean()
    d=loadmat('DREAMER.mat',squeeze_me=True,struct_as_record=False)['DREAMER']
    np.testing.assert_array_equal(y,[0 if r<=2 else 1 if r==3 else 2 for p in d.Data for r in p.ScoreArousal])
    del d
    folds=splits()
    table=pd.read_csv(OUT/'all_metrics.csv')
    assert len(table)==len(SEEDS)*len(BUDGETS)*len(MODELS)*len(CONDITIONS)
    audits=[]
    selections=[]
    counts=0
    for seed in SEEDS:
        all_idx=[]
        all_z=[]
        all_t=[]
        for f in FOLDS:
            folder=run_dir(seed,f)
            train,val,test=[np.flatnonzero(np.isin(keys[:,0],folds[str(f)][v])) for v in ('train','val','test')]
            ssl=json.loads((folder/'ssl.json').read_text())
            assert all(r['cross_modal']>0 for r in ssl[CROSS])
            # The loss logger stores unweighted cross-entropy for BOTH joint arms.
            # Verify distinct final diagnostics. The paired loss and gradient
            # check in test_joint.py tests the zero multiplier directly.
            assert ssl['joint_dino'][-1]!=ssl[CROSS][-1]
            with np.load(PRED/f'seed{seed}_fold{f}.npz') as pred:
                np.testing.assert_array_equal(test,pred['idx'])
                np.testing.assert_array_equal(y[test],pred['y'])
                all_idx.extend(test)
                all_z.append(pred['logits'])
                all_t.append(np.repeat(pred['temperature'][...,None],len(test),axis=2))
            prev=set()
            for bi,b in enumerate(BUDGETS):
                meta=json.loads((folder/str(b)/'selection.json').read_text())
                with np.load(folder/str(b)/'validation.npz') as data:
                    idx=data['indices']
                    assert prev<=set(idx)<=set(train) and set(idx).isdisjoint(test)
                    prev=set(idx)
                    np.testing.assert_array_equal(val,data['val'])
                    selections.append(dict(seed=seed,fold=f,budget=b,n_labeled=len(idx),training=len(train),
                                           fraction=len(idx)/len(train)))
                    for mi,name in enumerate(MODELS[:-1]):
                        t=fit_temperature(data[name],y[val])
                        np.testing.assert_allclose(all_t[-1][bi,mi],t)
                        if name in NEURAL:
                            info=meta[name]
                            assert info['update_l2']>0
                            assert info['epoch']==1+np.argmax(info['validation_macro_f1'])
                            np.testing.assert_allclose(max(info['validation_macro_f1']),
                                f1_score(y[val],data[name].argmax(1),average='macro'))
                            audits.append(dict(seed=seed,fold=f,budget=b,model=name,l2=info['update_l2'],
                                params=info['parameters'],epoch=info['epoch'],temperature=t))
        assert sorted(all_idx)==list(range(len(y)))
        order=np.argsort(all_idx)
        Z=np.concatenate(all_z,axis=3)[:,:,:,order]
        T=np.concatenate(all_t,axis=2)[:,:,order]
        frame=table[table.seed==seed].set_index(['budget','model','scenario','artifact','repeat','severity']).sort_index()
        for bi,b in enumerate(BUDGETS):
            for mi,name in enumerate(MODELS):
                z=Z[bi,mi]
                cls=z.argmax(-1)
                if name.startswith(('eeg_','ecg_')):
                    opposite='ecg' if name.startswith('eeg') else 'eeg'
                    unaffected=[i for i,c in enumerate(CONDITIONS) if c[0]==opposite]
                    assert np.all(z[unaffected]==z[0])
                for ci in (0,1,60,61,120,121,180):
                    row=frame.loc[(b,name,*CONDITIONS[ci])]
                    p=softmax(z[ci].astype(float)/T[bi,mi,:,None],axis=-1)
                    cm=confusion_matrix(y,cls[ci],labels=[0,1,2])
                    np.testing.assert_array_equal(cm.ravel(),[row[f'cm_{i}{j}'] for i in range(3) for j in range(3)])
                    hits=cls[ci]==y
                    conf=p.max(1)
                    bins=np.minimum(14,(15*conf).astype(int))
                    ece=sum(abs((hits[bins==i]-conf[bins==i]).sum()) for i in range(15))/len(y)
                    expected=[accuracy_score(y,cls[ci]),f1_score(y,cls[ci],average='macro'),
                        balanced_accuracy_score(y,cls[ci]),np.mean(((p-np.eye(3)[y])**2).sum(1)),ece]
                    np.testing.assert_allclose(expected,row[['accuracy','macro_f1','balanced_accuracy','brier','ece']],atol=1e-8)
                    counts+=1
    # Recalculate the primary metric using the original scalar CMRS implementation.
    rows=table[table.budget==100]
    effects=[]
    for sc in MODS:
        for a in ARTIFACTS:
            curves=[]
            for name in (CROSS,sc+'_dino'):
                subset=rows[rows.model==name]
                levels=subset[(subset.scenario==sc)&(subset.artifact==a)].groupby('severity').balanced_accuracy.mean()
                curves.append([subset[subset.scenario=='clean'].balanced_accuracy.mean(),*levels])
            effects.append(cmrs_v1(GRID,*curves))
    primary=json.loads((OUT/'primary.json').read_text())
    np.testing.assert_allclose(np.mean(effects),primary['cmrs_v1_pp'],atol=1e-10)
    pd.DataFrame(audits).to_csv(OUT/'training_checks.csv',index=False)
    pd.DataFrame(selections).to_csv(OUT/'label_budgets.csv',index=False)
    checks=dict(raw_labels_verified=len(y),fold_seed_runs=len(SEEDS)*len(FOLDS),neural_update_checks=len(audits),
            metric_rows=len(table),independently_recomputed_rows=counts,verified_cmrs=float(np.mean(effects)),
            paired_unaffected_streams=True,temperatures_verified=len(selections)*(len(MODELS)-1),
            subject_overlap=0,external_validation=False)
    (OUT/'checks.json').write_text(json.dumps(checks,indent=2))
    shutil.copy2('joint_validate.py',ROOT/'sources/joint_validate.py')
    print(checks)
if __name__=='__main__':main()
