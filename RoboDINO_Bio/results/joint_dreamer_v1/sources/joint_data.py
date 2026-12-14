"""DREAMER trial tokens and severity-paired residual interference, generated locally."""
import json
from pathlib import Path
import numpy as np
from scipy import signal, fft
from scipy.io import loadmat
from robodino_benchmark import ARTIFACTS, corrupt_signal, stable_seed
from research_integrity import sha256_file, write_integrity_manifest

ROOT=Path("RoboDINO_Bio/results/joint_dreamer_v1")
DATA=ROOT/"data"
GRID=(0.,.25,.5,.75,1.)
REPEATS=3
MODS=("eeg","ecg")
RATES=(128,256)
BANDS=((.5,4,8,13,20,30,45,63),(.5,2,5,10,20,40,63))
NWIN=10
SECONDS=6

def features(x,m):
    """Input (trials, windows, channels, samples). ECG periodicity is a proxy."""
    n=x.shape[-1]
    fs=RATES[m]
    f=fft.rfftfreq(n,1/fs)
    power=np.abs(fft.rfft(x*np.hanning(n).astype('f')))**2
    band=BANDS[m]
    out=[np.log(1e-8+power[..., (f>=lo)&(f<hi)].mean(-1)) for lo,hi in zip(band,band[1:])]
    out.append(np.log(1e-8+x.var(-1)))
    if m:
        # Normalized autocorrelation in a cardiac lag range. No long-term HRV inference.
        ac=fft.irfft(np.abs(fft.rfft(x))**2*((f>=5)&(f<=32)).astype('f'))
        start=int(.38*fs)
        seg=ac[...,start:int(1.45*fs)]/np.maximum(ac[...,:1],1e-8)
        out.extend([60*fs/(start+seg.argmax(-1)),seg.max(-1)])
    return np.concatenate(out,axis=-1).astype('f')

def filtered(raw,m):
    fs=RATES[m]
    sos=signal.butter(4,[.5,45],fs=fs,btype='bandpass',output='sos')
    a=signal.sosfiltfilt(sos,raw,axis=0)[-60*fs:]
    return a.reshape(NWIN,SECONDS*fs,-1).transpose(0,2,1).astype('f')

def prepare():
    DATA.mkdir(exist_ok=True,parents=True)
    if (DATA/'artifact_integrity.json').exists():
        raise FileExistsError('Existing data are sealed. Use the existing cache or a new study directory.')
    digest=sha256_file('DREAMER.mat')
    d=loadmat('DREAMER.mat',squeeze_me=True,struct_as_record=False)['DREAMER']
    assert (d.EEG_SamplingRate,d.ECG_SamplingRate)==RATES
    xs=[[],[]]
    base=[[],[]]
    keys=[]
    scores=[]
    for s,p in enumerate(d.Data):
        for t,r in enumerate(p.ScoreArousal):
            assert r in (1,2,3,4,5)
            keys.append((s,t))
            scores.append(r)
            for part,target in (('stimuli',xs),('baseline',base)):
                a,b=[getattr(getattr(p,m.upper()),part)[t] for m in MODS]
                assert len(a)*2==len(b) and len(a)>=128*60 and a.shape[1]==14 and b.shape[1]==2
                for i,x in enumerate((a,b)):
                    target[i].append(filtered(x,i))
    del d
    assert len(keys)==414 and len(set(keys))==414
    y=np.sign(np.array(scores,dtype=int)-3)+1
    clean={}
    for m,name in enumerate(MODS):
        xs[m]=np.stack(xs[m])
        base[m]=features(np.stack(base[m]),m).mean(axis=1,keepdims=True)
        clean[name]=features(xs[m],m)-base[m]
        assert np.isfinite(clean[name]).all()
    np.savez(DATA/'clean.npz',keys=keys,y=y,scores=scores,**clean)
    (DATA/'identity.json').write_text(json.dumps(dict(dataset_sha256=digest,
        source_sha256={f:sha256_file(f) for f in ('joint_data.py','robodino_benchmark.py')},
        signals=MODS,rates=RATES,bands=BANDS,windows=NWIN,window_seconds=SECONDS,
        severity=GRID,repeats=REPEATS,artifacts=ARTIFACTS),indent=2))
    print('Clean paired trials ready',np.bincount(y),flush=True)
    for m,name in enumerate(MODS):
        x=xs[m]
        rms=np.sqrt(np.mean(x*x,axis=(-1,-2),keepdims=True))
        assert np.all(rms>0)
        for artifact in ARTIFACTS:
            for rep in range(REPEATS):
                delta=np.empty_like(x)
                for i,(s,t) in enumerate(keys):
                    for w in range(NWIN):
                        seed=stable_seed('paired_v1',name,artifact,rep,s,t,w)
                        delta[i,w]=corrupt_signal(np.zeros_like(x[i,w]),RATES[m],artifact,1,seed)
                delta*=rms
                np.testing.assert_allclose(np.sqrt(np.mean(delta**2,axis=(-1,-2),keepdims=True)),2*rms,rtol=1e-5)
                noisy=np.stack([features(x+level*delta,m)-base[m] for level in GRID[1:]])
                assert np.isfinite(noisy).all()
                np.save(DATA/f'{name}_{artifact}_{rep}.npy',noisy)
                print('Paired features',name,artifact,rep,flush=True)
    write_integrity_manifest(DATA,DATA.glob('*'))
    print('Sealed',DATA,flush=True)

if __name__=='__main__':
    prepare()
