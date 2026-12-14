"""Run a compact, real-DREAMER EEG ViT-vs-DINO study on the local CPU.

This pilot uses the same channel/time token layout as the original notebook,
but a smaller 32-dimensional, two-block encoder. It is a distinct experiment.
"""
import argparse
import copy
from dataclasses import asdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MPLCONFIGDIR",str(Path.cwd()/".cache"/"matplotlib"))
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.io import loadmat
from scipy import signal
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix

from robodino_training import (
    ResearchBackbone,ResearchConfig,pretrain_research,finetune_research,research_seed,
)
from robodino_benchmark import prediction_metrics,fit_temperature,plot_confusion
from classwise_evaluation import metrics_from_cm,write_csv
from research_integrity import write_integrity_manifest,verify_integrity_manifest


def prepare_eeg(root):
    """Filter each trial once and retain windows by reference to a memory map."""
    output=root/"preprocessed"
    output.mkdir(parents=True,exist_ok=True)
    source=Path.cwd()/"DREAMER.mat"
    config=dict(window_s=4.,stride_s=2.,bandpass_hz=[.5,45.],notch_hz=50.,
                butter_order=4,label_target="arousal",bins=[[1,2],[3],[4,5]],
                implementation_sha256=hashlib.sha256(inspect.getsource(prepare_eeg).encode()).hexdigest())
    hasher=hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):hasher.update(chunk)
    checksum=hasher.hexdigest()
    metadata_file=output/"preprocessing.json"
    if metadata_file.exists():
        previous=json.loads(metadata_file.read_text())
        if previous["config"]==config and previous["dataset_sha256"]==checksum:
            if not (output/'cache_integrity.json').is_file():
                raise RuntimeError('Legacy cache has no integrity manifest. Use a fresh cache directory; do not silently trust or relabel it.')
            verify_integrity_manifest(output,'cache_integrity.json')
            return (np.load(output/"eeg.npy",mmap_mode="r"),pd.read_csv(output/"trials.csv"),
                    pd.read_csv(output/"windows.csv"),previous)
        raise RuntimeError('Cached preprocessing belongs to a different dataset or implementation. Use a fresh cache directory.')
    print("Loading real DREAMER recordings for the EEG pilot...",flush=True)
    dreamer=loadmat(source,struct_as_record=False,squeeze_me=True)["DREAMER"]
    fs=float(dreamer.EEG_SamplingRate)
    if fs<=100:raise ValueError("The 50-Hz notch requires a sampling rate above 100 Hz.")
    channels=[str(c) for c in np.atleast_1d(dreamer.EEG_Electrodes)]
    trials=[]
    signals=[]
    offset=0
    for subject,person in enumerate(np.atleast_1d(dreamer.Data)):
        scores=np.atleast_1d(person.ScoreArousal)
        for trial,raw in enumerate(np.atleast_1d(person.EEG.stimuli)):
            raw=np.asarray(raw)
            score=int(scores[trial])
            label=0 if score<3 else (1 if score==3 else 2)
            trials.append(dict(subject=subject,trial_idx=trial,start=offset,length=len(raw),label=label))
            signals.append(raw)
            offset+=len(raw)
    eeg=np.lib.format.open_memmap(output/"eeg.npy",mode="w+",dtype=np.float32,shape=(offset,len(channels)))
    band=signal.butter(4,[.5,45.],btype="bandpass",fs=fs,output="sos")
    b,a=signal.iirnotch(50.,30.,fs=fs)
    notch=signal.tf2sos(b,a)
    windows=[]
    length=int(4*fs);stride=int(2*fs)
    for info,raw in zip(trials,signals):
        x=np.asarray(raw,dtype=float)
        x=x-x.mean(0,keepdims=True)
        x=signal.sosfiltfilt(notch,signal.sosfiltfilt(band,x,axis=0),axis=0).astype(np.float32)
        eeg[info["start"]:info["start"]+len(x)]=x
        info["sum"]=x.astype(float).sum(0).tolist()
        info["sum_sq"]=(x.astype(float)**2).sum(0).tolist()
        for start in range(0,len(x)-length+1,stride):
            windows.append(dict(subject=info["subject"],trial_idx=info["trial_idx"],
                start=info["start"]+start,start_s=start/fs,label=info["label"]))
    eeg.flush()
    normal_sums=[{key:row[key] for key in ("subject","trial_idx","length","sum","sum_sq")} for row in trials]
    trial_df=pd.DataFrame([{k:v for k,v in row.items() if k not in ("sum","sum_sq")} for row in trials])
    window_df=pd.DataFrame(windows)
    trial_df.to_csv(output/"trials.csv",index=False)
    window_df.to_csv(output/"windows.csv",index=False)
    metadata=dict(config=config,dataset_sha256=checksum,fs=fs,channels=channels,
                  n_samples=offset,trial_normalization_sums=normal_sums)
    metadata_file.write_text(json.dumps(metadata,indent=2))
    write_integrity_manifest(output,[output/name for name in
        ('eeg.npy','trials.csv','windows.csv','preprocessing.json')],'cache_integrity.json')
    print(f"Prepared {len(trial_df)} trials / {len(window_df)} windows, fs={fs} Hz.",flush=True)
    return eeg,trial_df,window_df,metadata


class EEGStudyDataset(torch.utils.data.Dataset):
    def __init__(self,eeg,windows,subjects,mean,std,length):
        self.eeg=eeg
        self.windows=windows[windows.subject.isin(subjects)]
        self.starts=self.windows.start.to_numpy()
        self.y=self.windows.label.to_numpy(dtype=np.int64)
        self.subject=self.windows.subject.to_numpy(dtype=np.int64)
        self.mean,self.std,self.length=mean,std,length
    def __len__(self):return len(self.y)
    def __getitem__(self,index):
        start=int(self.starts[index])
        x=np.clip((np.asarray(self.eeg[start:start+self.length])-self.mean)/self.std,-10,10)
        return torch.from_numpy(x.T.astype(np.float32).copy()),torch.zeros(1,1),int(self.y[index]),int(self.subject[index])


def predict_dataset(predict,dataset,batch_size):
    logits=[]
    for eeg,ecg,_,_ in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
        logits.append(predict(eeg.numpy(),ecg.numpy()))
    return np.concatenate(logits)


def run_study(args):
    started=time.time()
    root=Path.cwd()/"RoboDINO_Bio"/"results"/args.output_name
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    research_seed(args.seed)
    cache_root=Path.cwd()/"RoboDINO_Bio"/"results"/"eeg_canonical_v3"
    eeg,trials,windows,metadata=prepare_eeg(cache_root)
    assignments={}
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=args.seed)
    for fold,(_,test) in enumerate(splitter.split(np.zeros(len(trials)),trials.label,trials.subject)):
        assignments.update({int(s):fold for s in trials.iloc[test].subject.unique()})
    split={"test":sorted(s for s,k in assignments.items() if k==args.fold),
           "val":sorted(s for s,k in assignments.items() if k==(args.fold+1)%5),
           "train":sorted(s for s,k in assignments.items() if k not in (args.fold,(args.fold+1)%5))}
    assert not set(split["train"])&set(split["test"])
    assert not set(split["train"])&set(split["val"])
    assert not set(split["val"])&set(split["test"])
    train_stats=[t for t in metadata["trial_normalization_sums"] if t["subject"] in split["train"]]
    count=sum(t["length"] for t in train_stats)
    mean=np.sum([t["sum"] for t in train_stats],axis=0)/count
    std=np.sqrt(np.maximum(np.sum([t["sum_sq"] for t in train_stats],axis=0)/count-mean**2,1e-12))
    np.savez(root/"training_normalization.npz",mean=mean,std=std)
    fs=metadata["fs"]
    datasets={key:EEGStudyDataset(eeg,windows,subjects,mean,std,int(4*fs)) for key,subjects in split.items()}
    notebook=json.loads(Path("robo-dino-model-67947a.ipynb").read_text(encoding="utf-8"))
    encoder_source="".join(notebook["cells"][15]["source"])
    ns={"torch":torch,"nn":nn,"F":F}
    exec(encoder_source,ns)
    config=ResearchConfig(ssl_epochs=args.ssl_epochs,supervised_epochs=args.epochs,
        batch_size=args.batch_size,cross_modal_weight=0.,num_workers=0,head_warmup_epochs=2)
    manifest={"experiment":"corrected_exploratory_CPU_EEG_study", "target":"arousal",
        "research_config":asdict(config),"preprocessed_cache":str(cache_root/"preprocessed"),
        "seed":args.seed,"fold":args.fold,"split":split,"fs":fs,"channels":metadata["channels"],
        "model":{"dim":32,"depth":2,"heads":2,"mlp_ratio":2.,"patch_s":.5,"tokens":"channel_time"},
        "ssl_epochs":args.ssl_epochs,"supervised_epochs":args.epochs,"batch_size":args.batch_size,
        "n_train":len(datasets["train"]),"n_val":len(datasets["val"]),"n_test":len(datasets["test"]),
        "dataset_sha256":metadata["dataset_sha256"],"encoder_source_sha256":hashlib.sha256(encoder_source.encode()).hexdigest(),
        "torch":torch.__version__,"numpy":np.__version__,"scipy":scipy.__version__,
        "sklearn":sklearn.__version__,"pandas":pd.__version__,"device":"cpu",
        "optimizer":"AdamW","supervised_head_lr":.001,"scratch_backbone_lr":.001,
        "dino_backbone_lr":config.supervised_lr*config.backbone_lr_multiplier,
        "training_source_sha256":hashlib.sha256(Path('robodino_training.py').read_bytes()).hexdigest(),
        "checkpoint_selection":"clean_validation_macro_f1"}
    (root/"study_config.json").write_text(json.dumps(manifest,indent=2))
    print("Pilot split:",{key:len(value) for key,value in datasets.items()},flush=True)
    def factory(modality):
        return ns["SignalEncoder"](len(metadata["channels"]),int(.5*fs),8,"channel_time",32,2,2,2.,0.)
    def backbone():return ResearchBackbone(factory,32,2,"eeg")
    ssl_output=root/"eeg_dino_ssl";ssl_output.mkdir(exist_ok=True)
    research_seed(args.seed)
    ssl_loader=DataLoader(datasets["train"],batch_size=args.batch_size,shuffle=True,num_workers=0)
    teacher=pretrain_research(backbone(),ssl_loader,config,torch.device("cpu"),ssl_output)
    torch.save(teacher.state_dict(),root/"pretrained_teacher_backbone.pt")
    models={};results=[]
    for name in ("eeg_vit_scratch","eeg_dino_finetuned"):
        research_seed(args.seed)
        model_dir=root/name;model_dir.mkdir(exist_ok=True)
        encoder=backbone() if name=="eeg_vit_scratch" else copy.deepcopy(teacher)
        loader=DataLoader(datasets["train"],batch_size=args.batch_size,shuffle=True,num_workers=0,
                          generator=torch.Generator().manual_seed(args.seed))
        print("Fine-tuning",name,flush=True)
        predict=finetune_research(encoder,loader,datasets["val"],config,torch.device("cpu"),model_dir,3,
                                 pretrained=name!="eeg_vit_scratch")
        models[name]=predict
        val_z=predict_dataset(predict,datasets["val"],args.batch_size)
        temperature=fit_temperature(val_z,datasets["val"].y)
        test_z=predict_dataset(predict,datasets["test"],args.batch_size)
        metrics,cm,probs,_=prediction_metrics(test_z,datasets["test"].y,temperature)
        _,per_class,summary=metrics_from_cm(cm,metadata.get("class_names",("low","mid","high")))
        specificity=float(np.mean([row["specificity_pct"] for row in per_class]))
        row={"model":name,"accuracy_pct":summary["accuracy_pct"],"macro_f1_pct":summary["macro_f1_pct"],
             "sensitivity_macro_pct":summary["balanced_accuracy_pct"],"specificity_macro_pct":specificity,
             "ece":metrics["ece"],"brier":metrics["brier"],"temperature":temperature,
             "n_parameters":sum(p.numel() for p in predict.model.parameters())}
        results.append(row)
        write_csv(model_dir/"classwise_metrics.csv",per_class)
        np.savez_compressed(root/f"preds_fold{args.fold}_{name}.npz",probs=probs,logits=test_z,
            y=datasets["test"].y,subject=datasets["test"].subject,window_id=datasets["test"].windows.index.to_numpy(),
            target="arousal",fold=args.fold,class_names=np.asarray(["low","mid","high"]))
        pd.DataFrame(cm,index=["low","mid","high"],columns=["low","mid","high"]).to_csv(model_dir/"confusion_counts.csv")
        plot_confusion(cm,["low","mid","high"],name,model_dir/"confusion.png")
        # Subject-cluster intervals conditional on this single trained seed/fold.
        subject_cms={int(s):confusion_matrix(datasets["test"].y[datasets["test"].subject==s],
            probs[datasets["test"].subject==s].argmax(1),labels=range(3)) for s in np.unique(datasets["test"].subject)}
        rng=np.random.default_rng(args.seed)
        boot=[]
        for _ in range(400):
            sample=rng.choice(list(subject_cms),len(subject_cms),replace=True)
            b_cm=sum(subject_cms[int(s)] for s in sample)
            _,class_rows,b_summary=metrics_from_cm(b_cm)
            boot.append([b_summary["accuracy_pct"],b_summary["macro_f1_pct"],b_summary["balanced_accuracy_pct"],
                         np.mean([r["specificity_pct"] for r in class_rows])])
        for i,key in enumerate(("accuracy","macro_f1","sensitivity","specificity")):
            row[f"{key}_ci95_lo"],row[f"{key}_ci95_hi"]=np.percentile(np.asarray(boot)[:,i],[2.5,97.5])
        pd.DataFrame(results).to_csv(root/"metrics_comparison.csv",index=False)
        print(name,row,flush=True)
    from robodino_explainability import export_eeg_explanation,export_attention_maps,plot_metric_comparison
    plot_metric_comparison(pd.DataFrame(results),root/"metrics_comparison.png")
    # First example of every TRUE class, with no filtering for correct predictions.
    for label in range(3):
        index=int(np.flatnonzero(datasets["test"].y==label)[0])
        e,c,y,subject=datasets["test"][index]
        for name,predict in models.items():
            export_eeg_explanation(predict.model,e[None],c[None],fs,metadata["channels"],
                root/name/f"explain_true_{label}",true_class=y,subject=subject,
                sample_id=int(datasets["test"].windows.index[index]),ig_steps=32)
        export_attention_maps(teacher.eeg,e[None],metadata["channels"],fs,
            root/"eeg_dino_ssl"/f"attention_true_{label}",title="DINO teacher before supervised fine-tuning")
    manifest["duration_seconds"]=round(time.time()-started,2)
    (root/"study_config.json").write_text(json.dumps(manifest,indent=2))
    print(f"Study complete in {time.time()-started:.1f}s. Saved to {root}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssl-epochs",type=int,default=5)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--batch-size",type=int,default=128)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--fold",type=int,default=0,choices=range(5))
    parser.add_argument("--output-name",default="eeg_corrected_study",
                        help="Output directory under RoboDINO_Bio/results; preserves the faulty historical pilot.")
    run_study(parser.parse_args())
