"""Train matched multimodal models. No test evaluation here."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import copy
import json
import time
import shutil
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import joblib
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from robodino_training import ResearchBackbone, ResearchClassifier, CrossModalDINO, ResearchConfig, research_seed
from robodino_benchmark import stable_seed,fit_temperature
from research_integrity import sha256_file,write_integrity_manifest,verify_integrity_manifest,runtime_versions
from joint_data import DATA,ROOT,NWIN,MODS

SEEDS=(42,43,44)
FOLDS=range(5)
BUDGETS=(10,25,50,100)
STREAMS=(*MODS,'joint')
NEURAL=tuple(m+'_'+family for m in STREAMS for family in ('scratch','dino'))+('joint_cross_dino',)
CLASSIC=tuple(m+'_'+family for m in STREAMS for family in ('lr','svm','rf'))
SPLITS=Path('RoboDINO_Bio/results/splits_subjectwise.json')
DIM=24
EPOCHS=24
SSL=16
SOURCES=('joint_train.py','joint_data.py','robodino_training.py','robodino_benchmark.py','research_integrity.py')
RUNS=[(s,f) for s in SEEDS for f in FOLDS]

class TrialEncoder(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.tok=SimpleNamespace(n_patches=NWIN,patch=1)
        self.embed=nn.Linear(n,DIM)
        self.pos=nn.Parameter(.02*torch.randn(1,NWIN,DIM))
        self.block=nn.TransformerEncoderLayer(DIM,2,2*DIM,dropout=0.,activation='gelu',
                                                batch_first=True,norm_first=True)
        self.norm=nn.LayerNorm(DIM)

    def forward(self,x,t_off=0):
        h=self.embed(x.transpose(1,2))+self.pos[:,t_off:t_off+x.shape[-1]]
        z=self.norm(self.block(h))
        return z.mean(1),z,None

def backbone(dims,stream):
    return ResearchBackbone(lambda m:TrialEncoder(dims[MODS.index(m)]),DIM,2,stream)

def splits():
    doc=json.loads(SPLITS.read_text())
    assert doc['target']=='arousal' and doc['class_names']==['low','mid','high']
    out=doc['folds']
    tested=[]
    for f in FOLDS:
        a,b,c=[out[str(f)][part] for part in ('train','val','test')]
        if sorted(a+b+c)!=list(range(23)):
            raise ValueError('Missing subjects or leakage')
        tested+=c
    if sorted(tested)!=list(range(23)):
        raise ValueError('Each subject must be tested exactly once')
    return out

def clean():
    with np.load(DATA/'clean.npz') as d:
        keys,y=d['keys'],d['y']
        assert np.array_equal(keys,np.array([(s,t) for s in range(23) for t in range(18)]))
        assert np.array_equal(y,np.sign(d['scores'].astype(int)-3)+1)
        return keys,y,[d[m] for m in MODS]

def selection(train,y,seed,fold,budget):
    result=[]
    for k in range(3):
        g=train[y[train]==k]
        order=np.random.default_rng(stable_seed(seed,fold,'labels',k)).permutation(g)
        result.extend(order[:int(np.ceil(len(g)*budget/100))])
    return np.array(sorted(result))

def normalized(x,mu,scale):
    return np.clip((x-mu)/scale,-5,5).astype('f')

def classical_x(x,stream):
    parts=[np.concatenate([a.mean(-2),a.std(-2)],axis=-1)
           for m,a in zip(MODS,x) if stream in (m,'joint')]
    return np.concatenate(parts,axis=-1)

def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0,2,1)))

def ssl_train(initial,X,weight,seed):
    research_seed(seed)
    cfg=ResearchConfig(ssl_local_views=1,ssl_local_patches=5,cross_modal_weight=weight,
                       teacher_temperature_end=.04)
    dino=CrossModalDINO(copy.deepcopy(initial),cfg,prototypes=128).train()
    opt=torch.optim.AdamW(dino.student_parameters(),lr=.001,weight_decay=.01)
    history=[]
    for epoch in range(SSL):
        rows=[]
        for ids in torch.randperm(len(X[0])).chunk(4):
            loss,stats=dino(X[0][ids],X[1][ids],epoch/SSL)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite DINO loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if epoch==0: dino.student_head.prototypes.grad=None
            nn.utils.clip_grad_norm_(dino.student_parameters(),3.)
            opt.step()
            dino.ema_update(.94+.059*epoch/SSL)
            rows.append(stats)
        history.append({k:float(np.mean([r[k] for r in rows])) for k in stats})
    if weight and min(r['cross_modal'] for r in history)<=0:
        raise RuntimeError('Missing cross-modal distillation')
    return dino.teacher,history

def macro(y,pred):
    cm=np.bincount(3*y+pred,minlength=9).reshape(3,3)
    return (2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)).mean()

def supervised(initial,X,y,idx,val,seed):
    research_seed(seed)
    model=ResearchClassifier(copy.deepcopy(initial).requires_grad_(True),3)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03)
    weights=torch.tensor(len(idx)/(3*np.bincount(y[idx],minlength=3)),dtype=torch.float32)
    target=torch.tensor(y,dtype=torch.long)
    best=-1
    history=[]
    for epoch in range(EPOCHS):
        model.train()
        for batch in torch.randperm(len(idx)).chunk(2):
            sub=idx[batch.numpy()]
            inputs=[a[sub] for a in X]
            # Identical sensor dropout draws across scratch, vanilla and cross DINO.
            if initial.modality=='joint':
                draw=torch.rand(len(sub),1,1)
                inputs=[inputs[0]*(draw>.1),inputs[1]*(draw<.9)]
            logits=model(*inputs)
            loss=F.cross_entropy(logits,target[sub],weight=weights,label_smoothing=.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            z=model.eval()(X[0][val],X[1][val]).numpy()
        score=macro(y[val],z.argmax(1))
        history.append(float(score))
        if score>best:
            best=score
            state=copy.deepcopy(model.state_dict())
            val_z=z
    delta=sum((p.detach()-state['backbone.'+k]).square().sum().item()
              for k,p in initial.named_parameters())**.5
    if not delta>0: raise RuntimeError('Frozen encoder')
    return state,val_z,dict(update_l2=delta,validation_macro_f1=history,epoch=int(np.argmax(history))+1,
                             parameters=sum(p.numel() for p in model.parameters()))

def decision(model,x):
    if hasattr(model,'decision_function'): return model.decision_function(x)
    return np.log(model.predict_proba(x).clip(1e-8))

def run_dir(seed,fold):
    return ROOT/f'seed{seed}'/f'fold{fold}'

def train_one(pair):
    torch.set_num_threads(1)
    seed,fold=pair
    start=time.monotonic()
    out=run_dir(seed,fold)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'artifact_integrity.json').exists():
        verify_integrity_manifest(out)
        return
    keys,y,x=clean()
    split=splits()[str(fold)]
    train,val=[np.flatnonzero(np.isin(keys[:,0],split[k])) for k in ('train','val')]
    stats={}
    for m,a in zip(MODS,x):
        stats[m+'_mu']=a[train].mean((0,1))
        stats[m+'_sd']=a[train].std((0,1)).clip(1e-5)
    np.savez(out/'norm.npz',**stats)
    x=[normalized(a,stats[m+'_mu'],stats[m+'_sd']) for m,a in zip(MODS,x)]
    X=list(map(tensor,x))
    dims=[a.shape[-1] for a in x]
    initial={}
    log={}
    for m in STREAMS:
        research_seed(stable_seed(seed,fold,'backbone',m))
        initial[m+'_scratch']=backbone(dims,m)
        for weight in ([0.,1.] if m=='joint' else [0.]):
            name=m+('_cross_dino' if weight else '_dino')
            initial[name],log[name]=ssl_train(initial[m+'_scratch'],[a[train] for a in X],
                                               weight,stable_seed(seed,fold,'ssl',m))
            torch.save(initial[name].state_dict(),out/(name+'_teacher.pt'))
    (out/'ssl.json').write_text(json.dumps(log,indent=2))
    for b in BUDGETS:
        dest=out/str(b)
        dest.mkdir(exist_ok=True)
        idx=selection(train,y,seed,fold,b)
        selections={}
        logits={}
        for name in NEURAL:
            state,z,info=supervised(initial[name],X,y,idx,val,stable_seed(seed,fold,b,'head'))
            torch.save(state,dest/(name+'.pt'))
            selections[name]=info
            logits[name]=z
        for name in CLASSIC:
            m,family=name.split('_')
            a=classical_x(x,m)
            clf=dict(lr=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed),
                     svm=SVC(class_weight='balanced',random_state=seed),
                     rf=RandomForestClassifier(n_estimators=64,class_weight='balanced',random_state=seed,
                                               min_samples_leaf=2,n_jobs=1))[family]
            model=make_pipeline(StandardScaler(),clf).fit(a[idx],y[idx])
            assert np.array_equal(model.classes_,np.arange(3))
            joblib.dump(model,dest/(name+'.joblib'))
            logits[name]=decision(model,a[val])
            selections[name]={}
        for name,z in logits.items():
            selections[name]['temperature']=fit_temperature(z,y[val])
        counts=np.bincount(y[idx],minlength=3)
        np.savez(dest/'validation.npz',indices=idx,val=val,prior=counts/counts.sum(),**logits)
        (dest/'selection.json').write_text(json.dumps(selections,indent=2))
    write_integrity_manifest(out,[p for p in out.rglob('*') if p.is_file()])
    print('Trained',pair,round(time.monotonic()-start,1),'seconds',flush=True)

def main():
    verify_integrity_manifest(DATA)
    meta=json.loads((DATA/'identity.json').read_text())
    assert meta['dataset_sha256']==sha256_file('DREAMER.mat')
    assert all(sha256_file(k)==v for k,v in meta['source_sha256'].items())
    protocol=dict(dataset=meta,cache_sha256=sha256_file(DATA/'artifact_integrity.json'),
        sources={f:sha256_file(f) for f in SOURCES},splits=splits(),seeds=list(SEEDS),budgets=list(BUDGETS),
        models=list(NEURAL+CLASSIC)+['majority'],primary='100% labels, joint_cross_dino vs affected unimodal DINO',
        criteria='Positive lower paired 95% bounds for overall CMRS and absolute noisy balanced accuracy gain',
        controls='joint_dino, joint_scratch, clean opposite modality, classical classifiers, majority',
        bootstrap='5000 participant resamples keeping seeds, folds and conditions paired',
        versions=runtime_versions(),prior_test_exposure=True)
    path=ROOT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:
        raise RuntimeError('Study changed, preserve completed results')
    path.write_text(json.dumps(protocol,indent=2))
    frozen=ROOT/'sources'
    frozen.mkdir(exist_ok=True)
    for f in SOURCES: shutil.copy2(f,frozen/f)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(train_one,RUNS))
    done={str(pair):sha256_file(run_dir(*pair)/'artifact_integrity.json') for pair in RUNS}
    done['protocol']=sha256_file(path)
    (ROOT/'trained.json').write_text(json.dumps(done,indent=2))
    print('Training complete for all registered folds, seeds and budgets.',flush=True)

if __name__=='__main__':
    main()
