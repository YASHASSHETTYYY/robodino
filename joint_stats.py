"""Vectorized participant-paired statistics for clean and corrupted DREAMER trials."""
import numpy as np
from scipy.special import softmax, log_softmax

def calibration(z,y,T):
    """Return one value per condition, with sample axis second to last."""
    logp=log_softmax(z/T,axis=-1)
    p=np.exp(logp)
    score=p.max(-1)
    correct=p.argmax(-1)==y
    assignment=np.minimum((score*15).astype(int),14)
    shape=score.shape[:-1]
    offsets=np.arange(np.prod(shape)).reshape(shape+(1,))*15
    def tally(w):
        return np.bincount((offsets+assignment).ravel(),weights=w.ravel(),
                           minlength=int(np.prod(shape))*15).reshape(shape+(15,))
    count=tally(np.ones_like(score))
    hits=tally(correct.astype(float))
    conf=tally(score)
    truth=np.eye(3)[y]
    return dict(ece=np.abs(hits-conf).sum(-1)/len(y),brier=((p-truth)**2).sum(-1).mean(-1),
                nll=-(logp*truth).sum(-1).mean(-1)),(count,hits,conf)

def confusion(y,pred):
    base=3*y+pred
    offsets=9*np.arange(np.prod(pred.shape[:-1])).reshape(pred.shape[:-1]+(1,))
    return np.bincount((base+offsets).ravel(),minlength=9*offsets.size).reshape(pred.shape[:-1]+(3,3))

def scores(cm):
    tp=cm.diagonal(axis1=-2,axis2=-1)
    n=cm.sum((-1,-2))
    support=cm.sum(-1)
    predicted=cm.sum(-2)
    recall=tp/np.maximum(1,support)
    precision=tp/np.maximum(1,predicted)
    f1=2*tp/np.maximum(1,support+predicted)
    spec=1-(predicted-tp)/np.maximum(1,n[...,None]-support)
    return dict(accuracy=tp.sum(-1)/n,macro_f1=f1.mean(-1),balanced_accuracy=recall.mean(-1),
                specificity=spec.mean(-1)),dict(recall=recall,precision=precision,f1=f1,specificity=spec)

def subject_weights(keys,y,draws=5000):
    # Applying each row to trial correctness returns balanced accuracy.
    subjects,idx=np.unique(keys[:,0],return_inverse=True)
    rng=np.random.default_rng(3721)
    w=rng.multinomial(len(subjects),np.full(len(subjects),1/len(subjects)),size=draws)
    w=np.vstack([np.ones(len(subjects)),w])[:,idx]
    counts=w@np.eye(3)[y]
    if (counts==0).any(): raise ValueError('A resample omitted a class')
    return w/(3*counts[:,y])

def interval(v):
    lo,hi=np.percentile(v[1:],[2.5,97.5])
    return float(v[0]),float(lo),float(hi)

def clean_intervals(pred,y,keys):
    subjects=np.unique(keys[:,0])
    rng=np.random.default_rng(3721)
    w=rng.multinomial(len(subjects),np.full(len(subjects),1/len(subjects)),size=5000)
    w=np.vstack([np.ones(len(subjects)),w])
    by_subject=np.stack([confusion(y[keys[:,0]==s],pred[...,keys[:,0]==s]) for s in subjects])
    return scores((w@by_subject.reshape(len(subjects),-1)).reshape(len(w),*by_subject.shape[1:]))[0]
