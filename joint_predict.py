"""Evaluate a sealed run only after all training has completed."""
from joint_train import (ROOT,DATA,RUNS,BUDGETS,SEEDS,NEURAL,CLASSIC,MODS,splits,clean,run_dir,
    normalized,backbone,ResearchClassifier,tensor,classical_x,decision,selection,runtime_versions)
from joint_data import GRID,ARTIFACTS,REPEATS
from research_integrity import sha256_file,verify_integrity_manifest,write_integrity_manifest
import json
import shutil
import joblib
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor

SCENARIOS=('eeg','ecg','both')
MODELS=(*NEURAL,*CLASSIC,'majority')
PRED=ROOT/'predictions'
CONDITIONS=[('clean','none',0,0.)]+[(scenario,a,r,s) for scenario in SCENARIOS
    for a in ARTIFACTS for r in range(REPEATS) for s in GRID[1:]]

def verify():
    done=json.loads((ROOT/'trained.json').read_text())
    assert done['protocol']==sha256_file(ROOT/'protocol.json')
    meta=json.loads((ROOT/'protocol.json').read_text())
    assert meta['splits']==splits() and meta['models']==list(MODELS)
    assert meta['versions']==runtime_versions()
    assert meta['dataset']['dataset_sha256']==sha256_file('DREAMER.mat')
    assert meta['cache_sha256']==sha256_file(DATA/'artifact_integrity.json')
    verify_integrity_manifest(DATA)
    for name,digest in meta['sources'].items():
        assert sha256_file(name)==digest
    for pair in RUNS:
        folder=run_dir(*pair)
        assert done[str(pair)]==sha256_file(folder/'artifact_integrity.json')
        verify_integrity_manifest(folder)

def inputs(x,idx,stats):
    arrays=[]
    for m,a in zip(MODS,x):
        data=[a[None,idx]]
        for artifact in ARTIFACTS:
            for r in range(REPEATS):
                data.append(np.load(DATA/f'{m}_{artifact}_{r}.npy',mmap_mode='r')[:,idx])
        array=normalized(np.concatenate(data),stats[m+'_mu'],stats[m+'_sd'])
        arrays.append(array)
    return arrays

def inference_grid(stream):
    n=len(ARTIFACTS)*REPEATS*(len(GRID)-1)
    v=np.arange(1,n+1)
    z=np.zeros_like(v)
    rows=np.array([np.r_[0,v,z,v],np.r_[0,z,v,v]])
    if stream=='joint':return rows,np.arange(rows.shape[1])
    return rows[:,:n+1] if stream=='eeg' else rows[:,np.r_[0,n+1:2*n+1]],rows[MODS.index(stream)]

@torch.no_grad()
def predict_one(pair):
    torch.set_num_threads(1)
    seed,fold=pair
    folder=run_dir(*pair)
    out=PRED/f'seed{seed}_fold{fold}.npz'
    keys,y,x=clean()
    sp=splits()[str(fold)]
    train,val,idx=[np.flatnonzero(np.isin(keys[:,0],sp[k])) for k in ('train','val','test')]
    with np.load(folder/'norm.npz') as stats:
        for m,a in zip(MODS,x):
            np.testing.assert_allclose(stats[m+'_mu'],a[train].mean((0,1)))
            np.testing.assert_allclose(stats[m+'_sd'],a[train].std((0,1)).clip(1e-5))
        grid=inputs(x,idx,stats)
    dims=[a.shape[-1] for a in x]
    Z=np.empty((len(BUDGETS),len(MODELS),len(CONDITIONS),len(idx),3),'f')
    T=np.ones(Z.shape[:2],float)
    for bi,b in enumerate(BUDGETS):
        dest=folder/str(b)
        meta=json.loads((dest/'selection.json').read_text())
        with np.load(dest/'validation.npz') as d:
            np.testing.assert_array_equal(d['indices'],selection(train,y,seed,fold,b))
            np.testing.assert_array_equal(d['val'],val)
            Z[bi,-1]=np.log(d['prior'])
        for stream in (*MODS,'joint'):
            rows,inverse=inference_grid(stream)
            batch=[a[j].reshape(-1,*a.shape[-2:]) for a,j in zip(grid,rows)]
            X=list(map(tensor,batch))
            features=classical_x(batch,stream)
            for mi,name in enumerate(MODELS):
                if name.split('_')[0]!=stream: continue
                T[bi,mi]=meta[name]['temperature']
                if name in NEURAL:
                    model=ResearchClassifier(backbone(dims,stream),3)
                    model.load_state_dict(torch.load(dest/(name+'.pt'),weights_only=True,map_location='cpu'))
                    model.eval()
                    z=torch.cat([model(a,c) for a,c in zip(X[0].split(512),X[1].split(512))]).numpy()
                else:
                    z=decision(joblib.load(dest/(name+'.joblib')),features)
                Z[bi,mi]=z.reshape(len(inverse) if stream=='joint' else rows.shape[1],len(idx),3)[inverse]
    assert np.isfinite(Z).all() and (T>0).all()
    np.savez_compressed(out,logits=Z,temperature=T,keys=keys[idx],idx=idx,y=y[idx])
    print('Evaluated',seed,fold,len(idx),'trials',flush=True)

def main():
    verify()
    PRED.mkdir(exist_ok=True)
    if (PRED/'artifact_integrity.json').exists():
        verify_integrity_manifest(PRED)
        return
    shutil.copy2('joint_predict.py',ROOT/'sources/joint_predict.py')
    (PRED/'layout.json').write_text(json.dumps(dict(axes=['budget','model','condition','trial','class'],
        models=MODELS,conditions=CONDITIONS,budgets=BUDGETS,classes=['low','mid','high'],
        training=sha256_file(ROOT/'trained.json'),predictor=sha256_file('joint_predict.py')),indent=2))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(predict_one,RUNS))
    write_integrity_manifest(PRED,PRED.glob('*'))
    print('All held-out predictions sealed.',flush=True)

if __name__=='__main__':main()
