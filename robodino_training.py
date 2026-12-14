"""Research runner that reuses the notebook's DREAMER loader and encoders.

Run notebook setup/preprocessing/model-definition cells first, then call
run_research_protocol(globals()). No historical results are overwritten.
"""
import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from robodino_benchmark import (
    BenchmarkConfig, engineer_features, prediction_metrics, stable_seed,
    run_benchmark, plot_benchmark,
)


@dataclass
class ResearchConfig:
    folds: tuple = (0,)
    seeds: tuple = (42,)
    label_fractions: tuple = (.1, .25, .5, 1.)
    ssl_epochs: int = 25
    supervised_epochs: int = 20
    batch_size: int = 128
    ssl_lr: float = 3e-4
    supervised_lr: float = 1e-3
    weight_decay: float = .01
    cross_modal_weight: float = 1.
    student_temperature: float = .1
    teacher_temperature_start: float = .04
    teacher_temperature_end: float = .07
    center_momentum: float = .9
    teacher_momentum: float = .996
    num_workers: int = 0
    classical_baselines: bool = True
    supervised_balance: str = "inverse_frequency"
    backbone_lr_multiplier: float = 1.
    head_warmup_epochs: int = 0
    validation_unit: str = "window"
    ssl_local_views: int = 2
    ssl_local_patches: int = 4
    freeze_prototypes_epochs: int = 1
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    def __post_init__(self):
        if not self.folds or not self.seeds or not self.label_fractions:
            raise ValueError("Specify folds, seeds, and label fractions.")
        if len(set(self.folds))!=len(self.folds) or len(set(self.seeds))!=len(self.seeds):
            raise ValueError("Fold IDs and training seeds must be unique.")
        if any(not 0 < f <= 1 for f in self.label_fractions):
            raise ValueError("Label fractions must lie in (0,1].")
        if min(self.ssl_epochs,self.supervised_epochs,self.batch_size) < 1:
            raise ValueError("Epochs and batch size must be positive.")
        if self.cross_modal_weight < 0 or self.student_temperature <= 0:
            raise ValueError("Invalid loss weights or temperature.")
        if self.supervised_balance not in ("none","inverse_frequency"):
            raise ValueError("Unknown supervised class-balancing policy.")
        if self.validation_unit not in ("window","trial"):
            raise ValueError("validation_unit must be window or trial.")
        if self.backbone_lr_multiplier<=0 or min(self.head_warmup_epochs,self.ssl_local_views,self.freeze_prototypes_epochs)<0:
            raise ValueError("Invalid learning-rate multiplier, warmup, or view count.")
        if self.ssl_local_patches<1:raise ValueError("Local crops need at least one patch.")


def research_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


class ResearchBackbone(nn.Module):
    """Modality-specific transformers, common D-dimensional projection space.

    Joint cross-attention uses both token streams; modality representations
    are also exposed BEFORE fusion for explicit cross-modal distillation.
    """
    def __init__(self, encoder_factory, dim, heads, modality="joint"):
        super().__init__()
        if modality not in ("joint","eeg","ecg"):
            raise ValueError(modality)
        self.modality,self.dim=modality,dim
        if modality in ("joint","eeg"):
            self.eeg=encoder_factory("eeg")
            self.eeg_projection=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim))
        if modality in ("joint","ecg"):
            self.ecg=encoder_factory("ecg")
            self.ecg_projection=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim))
        if modality=="joint":
            self.e_to_c=nn.MultiheadAttention(dim,heads,batch_first=True)
            self.c_to_e=nn.MultiheadAttention(dim,heads,batch_first=True)
            self.fusion=nn.Sequential(nn.LayerNorm(2*dim),nn.Linear(2*dim,dim))

    def forward(self,eeg,ecg,t_off=0):
        features={}
        if self.modality in ("joint","eeg"):
            e,et,_=self.eeg(eeg,t_off=t_off)
            features["eeg"]=self.eeg_projection(e)
        if self.modality in ("joint","ecg"):
            c,ct,_=self.ecg(ecg,t_off=t_off)
            features["ecg"]=self.ecg_projection(c)
        if self.modality=="joint":
            ex,_=self.e_to_c(e[:,None],ct,ct,need_weights=False)
            cx,_=self.c_to_e(c[:,None],et,et,need_weights=False)
            features["joint"]=self.fusion(torch.cat([
                features["eeg"]+ex[:,0],features["ecg"]+cx[:,0]],dim=-1))
        return features


class SharedPrototypeHead(nn.Module):
    def __init__(self,dim,prototypes=1024,bottleneck=128):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,bottleneck))
        self.prototypes=nn.Parameter(torch.randn(prototypes,bottleneck)*.02)

    def forward(self,x):
        return F.linear(F.normalize(self.mlp(x),dim=-1),F.normalize(self.prototypes,dim=-1))


class CrossModalDINO(nn.Module):
    """Two global views plus local views and cross-modal distillation.

    For joint models: teacher EEG(view 0) supervises student ECG(view 1),
    teacher ECG(view 0) supervises student EEG(view 1), and reverse views.
    A shared prototype head places both modalities in a common output space.
    No labels or batch-negative pairs are used by pretraining.
    """
    def __init__(self,backbone,config=None,prototypes=1024):
        super().__init__()
        self.config=config if config is not None else ResearchConfig()
        self.student=backbone
        self.teacher=copy.deepcopy(backbone)
        self.student_head=SharedPrototypeHead(backbone.dim,prototypes)
        self.teacher_head=copy.deepcopy(self.student_head)
        self.register_buffer("center",torch.zeros(1,prototypes))
        for param in list(self.teacher.parameters())+list(self.teacher_head.parameters()):
            param.requires_grad_(False)
        self.teacher.eval(); self.teacher_head.eval()

    def train(self,mode=True):
        super().train(mode)
        self.teacher.eval(); self.teacher_head.eval()
        return self

    def student_parameters(self):
        return list(self.student.parameters())+list(self.student_head.parameters())

    @staticmethod
    def augment(x):
        if x is None:
            return None
        amplitude=torch.empty((len(x),1,1),device=x.device).uniform_(.8,1.2)
        return x*amplitude+.05*torch.randn_like(x)

    def forward(self,eeg,ecg,progress=0.):
        cfg=self.config
        views=[(self.augment(eeg),self.augment(ecg),0) for _ in range(2)]
        token_encoder=self.student.eeg if self.student.modality!="ecg" else self.student.ecg
        patches=min(cfg.ssl_local_patches,token_encoder.tok.n_patches)
        for _ in range(cfg.ssl_local_views):
            offset=int(torch.randint(0,token_encoder.tok.n_patches-patches+1,(1,)))
            e,c=eeg,ecg
            if self.student.modality in ("eeg","joint"):
                patch=self.student.eeg.tok.patch
                e=eeg[...,offset*patch:(offset+patches)*patch]
            if self.student.modality in ("ecg","joint"):
                patch=self.student.ecg.tok.patch
                c=ecg[...,offset*patch:(offset+patches)*patch]
            views.append((self.augment(e),self.augment(c),offset))
        students=[{key:self.student_head(value) for key,value in self.student(view[0],view[1],t_off=view[2]).items()}
                  for view in views]
        with torch.no_grad():
            teacher_features=[self.teacher(view[0],view[1]) for view in views[:2]]
            teachers=[{key:self.teacher_head(value) for key,value in feat.items()} for feat in teacher_features]
            temperature=cfg.teacher_temperature_start+min(progress/.3,1.)*(
                cfg.teacher_temperature_end-cfg.teacher_temperature_start)
            distributions=[{key:F.softmax((value.float()-self.center)/temperature,dim=-1)
                            for key,value in view.items()} for view in teachers]
        def ce(student,teacher):
            return -(teacher*F.log_softmax(student.float()/cfg.student_temperature,dim=-1)).sum(-1).mean()
        key=self.student.modality
        dino=torch.stack([ce(student[key],distributions[teacher_view][key])
                         for teacher_view in (0,1) for student_view,student in enumerate(students)
                         if teacher_view!=student_view]).mean()
        cross=dino.new_zeros(())
        if key=="joint":
            terms=[ce(student[s],distributions[teacher_view][t])
                   for teacher_view in (0,1) for student_view,student in enumerate(students)
                   if teacher_view!=student_view for s,t in (("eeg","ecg"),("ecg","eeg"))]
            cross=torch.stack(terms).mean()
        with torch.no_grad():
            centered_keys=list(teachers[0]) if key=="joint" and cfg.cross_modal_weight>0 else [key]
            teacher_logits=torch.cat([view[k] for view in teachers for k in centered_keys])
            self.center.mul_(cfg.center_momentum).add_(teacher_logits.mean(0,keepdim=True),alpha=1-cfg.center_momentum)
            p=distributions[0][key]
            entropy=-(p*p.clamp_min(1e-9).log()).sum(-1).mean()
            feature_std=F.normalize(teacher_features[0][key],dim=-1).std(0,unbiased=False).mean()
            marginal=p.mean(0)
            marginal_entropy=-(marginal*marginal.clamp_min(1e-9).log()).sum()
        return dino+cfg.cross_modal_weight*cross,dict(
            dino=float(dino.detach()),cross_modal=float(cross.detach()),
            teacher_entropy=float(entropy),teacher_feature_std=float(feature_std),
            teacher_marginal_entropy=float(marginal_entropy),
            teacher_information_gap=float(marginal_entropy-entropy))

    @torch.no_grad()
    def ema_update(self,momentum):
        for student,teacher in ((self.student,self.teacher),(self.student_head,self.teacher_head)):
            for source,target in zip(student.parameters(),teacher.parameters()):
                target.mul_(momentum).add_(source,alpha=1-momentum)
            for source,target in zip(student.buffers(),teacher.buffers()):
                target.copy_(source)


class ResearchClassifier(nn.Module):
    def __init__(self,backbone,n_classes):
        super().__init__()
        self.backbone=backbone
        self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(backbone.dim,n_classes))

    def forward(self,eeg,ecg):
        return self.head(self.backbone(eeg,ecg)[self.backbone.modality])


def labeled_trial_indices(metadata,ycol,fraction,seed):
    """Nested, class-stratified label budgets selected at SUBJECT-TRIAL level."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0,1].")
    groups=metadata.groupby(["subject","trial_idx"],sort=True)
    if (groups[ycol].nunique()!=1).any():
        raise ValueError("A trial contains inconsistent labels.")
    trials=groups[ycol].first().reset_index()
    selected=[]
    for label,part in trials.groupby(ycol,sort=True):
        order=np.random.default_rng(stable_seed(seed,label)).permutation(len(part))
        count=max(1,int(np.ceil(fraction*len(part))))
        selected.extend(map(tuple,part.iloc[order[:count]][["subject","trial_idx"]].to_numpy()))
    keys=set(selected)
    indices=np.flatnonzero([key in keys for key in metadata[["subject","trial_idx"]].itertuples(index=False,name=None)])
    return indices,sorted(keys),len(trials)


def dataset_batches(dataset,metadata,batch_size):
    ids=metadata.index.to_numpy()
    start=0
    for eeg,ecg,y,subject in DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0):
        end=start+len(y)
        yield eeg.numpy(),ecg.numpy(),y.numpy(),subject.numpy(),ids[start:end]
        start=end


class TorchPredictor:
    def __init__(self,model,device):
        self.model=model.to(device).eval()
        self.device=device

    @torch.no_grad()
    def __call__(self,eeg,ecg):
        return self.model(torch.as_tensor(eeg,device=self.device),
                          torch.as_tensor(ecg,device=self.device)).float().cpu().numpy()


class FeaturePredictor:
    def __init__(self,estimator,modality,fs_eeg,fs_ecg,n_classes):
        self.estimator,self.modality=estimator,modality
        self.fs_eeg,self.fs_ecg,self.n_classes=fs_eeg,fs_ecg,n_classes

    def __call__(self,eeg,ecg):
        features=engineer_features(eeg,ecg,self.fs_eeg,self.fs_ecg,self.modality)
        model=self.estimator
        if hasattr(model,"decision_function"):
            scores=model.decision_function(features)
            if scores.ndim==1:
                scores=np.stack([-scores,scores],axis=1)
        else:
            scores=np.log(np.maximum(model.predict_proba(features),1e-12))
        if not np.array_equal(model.classes_,np.arange(self.n_classes)):
            raise ValueError("All classes must be represented in labeled training trials.")
        return scores


def pretrain_research(backbone,loader,config,device,output_dir):
    model=CrossModalDINO(backbone,config).to(device)
    optimizer=torch.optim.AdamW(model.student_parameters(),lr=config.ssl_lr,weight_decay=config.weight_decay)
    history=[]
    total=max(1,len(loader)*config.ssl_epochs)
    step=0
    for epoch in range(config.ssl_epochs):
        model.train()
        epoch_rows=[]
        for eeg,ecg,_,_ in loader:
            progress=step/max(1,total-1)
            # DINO uses a cosine learning-rate and teacher-EMA schedule.
            factor=.5*(1+np.cos(np.pi*progress))
            for group in optimizer.param_groups:
                group["lr"]=config.ssl_lr*(.01+.99*factor)
            loss,stats=model(eeg.to(device),ecg.to(device),progress)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite self-supervised loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if epoch<config.freeze_prototypes_epochs:
                model.student_head.prototypes.grad=None
            torch.nn.utils.clip_grad_norm_(model.student_parameters(),3.)
            optimizer.step()
            momentum=1-(1-config.teacher_momentum)*factor
            model.ema_update(momentum)
            epoch_rows.append({"loss":float(loss.detach()),**stats})
            step+=1
        row={"epoch":epoch,**pd.DataFrame(epoch_rows).mean().to_dict()}
        history.append(row)
        print(f"SSL {backbone.modality} cross_weight={config.cross_modal_weight}: {epoch+1}/{config.ssl_epochs}, loss={row['loss']:.4f}")
        torch.save(model.state_dict(),output_dir/"ssl_last.pt")
        pd.DataFrame(history).to_csv(output_dir/"ssl_history.csv",index=False)
    return copy.deepcopy(model.teacher).cpu()


def finetune_research(backbone,train_loader,val_dataset,config,device,output_dir,n_classes,pretrained=False):
    # An exported EMA teacher has requires_grad=False. Fine-tuning must undo
    # that flag; otherwise this function silently becomes a head-only probe.
    backbone.requires_grad_(True)
    model=ResearchClassifier(backbone,n_classes).to(device)
    initial_backbone={name:value.detach().cpu().clone() for name,value in model.backbone.named_parameters()}
    labels=dataset_labels(train_loader.dataset)
    counts=np.bincount(labels,minlength=n_classes)
    if (counts==0).any():raise ValueError("Fine-tuning requires every class in labeled training data.")
    if config.supervised_balance!="none" and isinstance(train_loader.sampler,torch.utils.data.WeightedRandomSampler):
        raise ValueError("Use class-weighted loss OR inverse-frequency sampling, not both.")
    weights=None
    if config.supervised_balance=="inverse_frequency":
        values=1./counts;values=values/values.mean()
        weights=torch.as_tensor(values,dtype=torch.float32,device=device)
    optimizer=torch.optim.AdamW([
        {"params":model.backbone.parameters(),"lr":config.supervised_lr*config.backbone_lr_multiplier},
        {"params":model.head.parameters(),"lr":config.supervised_lr}],weight_decay=config.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config.supervised_epochs)
    history=[]
    best=-np.inf
    best_state=None
    warmup=min(config.head_warmup_epochs,max(config.supervised_epochs-1,0))
    for epoch in range(config.supervised_epochs):
        model.backbone.requires_grad_(epoch>=warmup)
        model.train()
        losses=[]
        for eeg,ecg,y,_ in train_loader:
            logits=model(eeg.to(device),ecg.to(device))
            loss=F.cross_entropy(logits,y.to(device),weight=weights)
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite supervised loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        predictor=TorchPredictor(model,device)
        val_z=[]; val_y=[]
        for eeg,ecg,y,_ in DataLoader(val_dataset,batch_size=config.batch_size,shuffle=False,num_workers=0):
            val_z.append(predictor(eeg.numpy(),ecg.numpy()));val_y.extend(y.numpy())
        val_logits=np.concatenate(val_z);val_labels=np.asarray(val_y)
        if config.validation_unit=="trial":
            from research_evaluation import aggregate_trials
            if hasattr(val_dataset,"research_trial_keys"):
                keys=val_dataset.research_trial_keys
            elif hasattr(val_dataset,"windows"):
                keys=val_dataset.windows[["subject","trial_idx"]].to_numpy()
            else:raise ValueError("Trial validation requires subject/trial identities.")
            val_logits,val_labels,_=aggregate_trials(val_logits,val_labels,keys)
        metrics,cm,_,_=prediction_metrics(val_logits,val_labels)
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),
            encoder_trainable=epoch>=warmup,n_predicted_classes=int(np.count_nonzero(cm.sum(0))),**metrics))
        if epoch>=warmup and metrics["macro_f1"]>best:
            best=metrics["macro_f1"]
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            torch.save(best_state,output_dir/"classifier_best.pt")
        pd.DataFrame(history).to_csv(output_dir/"supervised_history.csv",index=False)
        if epoch==0 or (epoch+1)%5==0 or epoch+1==config.supervised_epochs:
            print(f"FT {output_dir.name} {epoch+1}/{config.supervised_epochs}: "
                  f"validation macro-F1={metrics['macro_f1']:.4f}, predicted classes={np.count_nonzero(cm.sum(0))}",flush=True)
    model.load_state_dict(best_state)
    model.backbone.requires_grad_(True)
    update_norm=float(np.sqrt(sum(float(((value.detach().cpu()-initial_backbone[name])**2).sum())
        for name,value in model.backbone.named_parameters())))
    if update_norm<=0:raise RuntimeError("Encoder did not update during fine-tuning.")
    (output_dir/"finetuning_audit.json").write_text(json.dumps({
        "pretrained":pretrained,"all_backbone_parameters_trainable":True,
        "backbone_update_l2":update_norm,"train_class_counts":counts.tolist(),
        "class_weights":weights.cpu().tolist() if weights is not None else None,
        "backbone_lr":config.supervised_lr*config.backbone_lr_multiplier,
        "head_lr":config.supervised_lr,"validation_unit":config.validation_unit,
        "best_validation_macro_f1":best,"head_warmup_epochs":warmup},indent=2))
    return TorchPredictor(model,device)


def dataset_labels(dataset):
    if isinstance(dataset,Subset):return dataset_labels(dataset.dataset)[np.asarray(dataset.indices)]
    if hasattr(dataset,"y"):return np.asarray(dataset.y,dtype=np.int64)
    return np.asarray([int(dataset[i][2]) for i in range(len(dataset))],dtype=np.int64)


def run_research_protocol(namespace,config=None):
    """Execute matched-label-budget experiments using existing notebook setup.

    For publication set folds to all five folds and seeds to multiple values.
    Defaults run one fold/seed and must be described as a pilot.
    """
    config=config or ResearchConfig()
    required=("SignalEncoder","DreamerWindows","SPLITS","wins_df","MC","P","TARGET",
              "N_EEG_CH","N_ECG_CH","PE","PC","NP","fs_eeg","fs_ecg")
    missing=[key for key in required if key not in namespace]
    if missing:
        raise RuntimeError(f"Run notebook setup, preprocessing and model definitions first: missing {missing}")
    ns=namespace
    target=ns["TARGET"]
    if target not in ("arousal","valence","dominance"):
        raise ValueError("DREAMER supplies affect ratings, not stress diagnoses/labels.")
    device=ns.get("DEVICE",torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    mc=ns["MC"]
    root=Path(ns["P"]["results"])/"research_v1"/target
    root.mkdir(parents=True,exist_ok=True)
    import scipy,sklearn
    versions={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
              "torch":torch.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__}
    dataset_path=ns.get("DREAMER_PATH")
    digest=None
    if dataset_path and Path(dataset_path).is_file():
        hasher=hashlib.sha256()
        with Path(dataset_path).open("rb") as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b""):
                hasher.update(chunk)
        digest=hasher.hexdigest()
    (root/"protocol.json").write_text(json.dumps({"config":asdict(config),"versions":versions,
        "model_config":mc,"preprocessing_config":ns.get("PRE"),
        "dataset_path":str(dataset_path) if dataset_path else None,"dataset_sha256":digest,
        "target":target,"labels":ns.get("CLASS_NAMES",["low","mid","high"]),
        "data":"DREAMER","evaluation_unit":"window","ci_unit":"subject",
        "repeated_cv_coverage":set(config.folds)==set(ns["SPLITS"]) and len(config.seeds)>=3,
        "external_validation_completed":False},indent=2))
    def encoder_factory(modality):
        return ns["SignalEncoder"](ns["N_EEG_CH"] if modality=="eeg" else ns["N_ECG_CH"],
            ns["PE"] if modality=="eeg" else ns["PC"],ns["NP"],
            mc["eeg_tokens"] if modality=="eeg" else mc["ecg_tokens"],
            mc["dim"],mc["depth"],mc["heads"],mc["mlp_ratio"],mc["drop"])
    def backbone(modality):
        return ResearchBackbone(encoder_factory,mc["dim"],mc["heads"],modality)
    all_curves=[]; all_scores=[]
    for seed in config.seeds:
        for fold in config.folds:
            split=ns["SPLITS"][fold]
            train_s,val_s,test_s=(set(split[key]) for key in ("train","val","test"))
            if train_s&val_s or train_s&test_s or val_s&test_s:
                raise ValueError("Subject leakage between training/validation/test splits.")
            research_seed(stable_seed(seed,fold))
            fold_dir=root/f"seed{seed}"/f"fold{fold}"
            fold_dir.mkdir(parents=True,exist_ok=True)
            datasets={key:ns["DreamerWindows"](split[key],fold,target) for key in ("train","val","test")}
            metadata={key:ns["wins_df"][ns["wins_df"].subject.isin(split[key])] for key in datasets}
            for key,ds in datasets.items():
                if len(ds)!=len(metadata[key]) or not np.array_equal(ds.y,metadata[key][f"{target}_cls"].values):
                    raise ValueError("Dataset and window metadata order differ.")
                ds.research_trial_keys=metadata[key][["subject","trial_idx"]].to_numpy()
            (fold_dir/"split_subjects.json").write_text(json.dumps({k:list(map(int,v)) for k,v in split.items()},indent=2))
            if "NORM" in ns:
                np.savez_compressed(fold_dir/"training_normalization.npz",**ns["NORM"][fold])
            loader=DataLoader(datasets["train"],batch_size=config.batch_size,shuffle=True,
                              num_workers=config.num_workers,drop_last=False)
            pretrained={}
            # Unimodal DINO, joint DINO, and joint DINO+explicit cross-modal loss.
            for name,modality,weight in (("eeg_dino","eeg",0.),("ecg_dino","ecg",0.),
                                        ("joint_dino","joint",0.),("joint_cross_dino","joint",config.cross_modal_weight)):
                research_seed(stable_seed(seed,fold,"ssl",modality))
                local=copy.deepcopy(config);local.cross_modal_weight=weight
                output=fold_dir/name;output.mkdir(exist_ok=True)
                pretrained[name]=pretrain_research(backbone(modality),loader,local,device,output)
            # Feature matrices are computed in minibatches; no raw-window concatenation is required.
            train_features={}
            if config.classical_baselines:
                for modality in ("eeg","ecg","joint"):
                    train_features[modality]=np.concatenate([engineer_features(e,c,ns["fs_eeg"],ns["fs_ecg"],modality)
                        for e,c,_,_,_ in dataset_batches(datasets["train"],metadata["train"],config.batch_size)])
            for fraction in config.label_fractions:
                out=fold_dir/f"labels{fraction:g}";out.mkdir(exist_ok=True)
                indices,trials,n_trials=labeled_trial_indices(metadata["train"],f"{target}_cls",fraction,stable_seed(seed,fold,"labels"))
                (out/"labeled_trials.json").write_text(json.dumps({"requested_fraction":fraction,
                    "realized_fraction":len(trials)/n_trials,"n_labeled_windows":len(indices),
                    "subject_trial_ids":[list(map(int,t)) for t in trials]},indent=2))
                supervised=Subset(datasets["train"],indices.tolist())
                models={}
                for modality in ("eeg","ecg","joint"):
                    for family in (("scratch","dino","cross_dino") if modality=="joint" else ("scratch","dino")):
                        name=f"{modality}_{family}"
                        research_seed(stable_seed(seed,fold,fraction,modality,"supervised"))
                        model_backbone=backbone(modality) if family=="scratch" else copy.deepcopy(pretrained[name])
                        loader=DataLoader(supervised,batch_size=config.batch_size,shuffle=True,
                            num_workers=config.num_workers,generator=torch.Generator().manual_seed(
                                stable_seed(seed,fold,fraction,"supervised_batch_order")))
                        model_dir=out/name;model_dir.mkdir(exist_ok=True)
                        # Scratch backbone construction consumes random numbers;
                        # reset AFTER it so all families start with the same head.
                        research_seed(stable_seed(seed,fold,fraction,modality,"supervised_head"))
                        models[name]=finetune_research(model_backbone,loader,datasets["val"],config,
                            device,model_dir,mc["n_classes"],family!="scratch")
                if config.classical_baselines:
                    import joblib
                    labels=datasets["train"].y[indices]
                    for modality in ("eeg","ecg","joint"):
                        estimators={
                            "logreg":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",random_state=seed)),
                            "svm":make_pipeline(StandardScaler(),SVC(C=1.,kernel="rbf",class_weight="balanced",decision_function_shape="ovr")),
                            "rf":RandomForestClassifier(n_estimators=200,class_weight="balanced",random_state=seed,n_jobs=-1),
                        }
                        for family,estimator in estimators.items():
                            name=f"{modality}_{family}"
                            estimator.fit(train_features[modality][indices],labels)
                            joblib.dump(estimator,out/f"{name}.joblib")
                            models[name]=FeaturePredictor(estimator,modality,ns["fs_eeg"],ns["fs_ecg"],mc["n_classes"])
                validation={}
                for name,predict in models.items():
                    logits=[];labels=[]
                    for e,c,y,_,_ in dataset_batches(datasets["val"],metadata["val"],config.batch_size):
                        logits.append(predict(e,c));labels.extend(y)
                    validation[name]=(np.concatenate(logits),np.asarray(labels))
                    np.savez_compressed(out/f"validation_{name}.npz",logits=validation[name][0],
                        y=validation[name][1],subject=metadata["val"].subject.to_numpy(),
                        window_id=metadata["val"].index.to_numpy())
                (out/"model_parameters.json").write_text(json.dumps({name:sum(p.numel() for p in model.model.parameters())
                    for name,model in models.items() if isinstance(model,TorchPredictor)},indent=2))
                comparisons=[(f"joint_{family}","eeg_dino","ecg_dino") for family in ("dino","cross_dino")]
                comparisons.append(("joint_scratch","eeg_scratch","ecg_scratch"))
                if config.classical_baselines:
                    comparisons.extend((f"joint_{f}",f"eeg_{f}",f"ecg_{f}") for f in ("logreg","svm","rf"))
                curves,scores=run_benchmark(models,
                    lambda:dataset_batches(datasets["test"],metadata["test"],config.batch_size),
                    validation,out,ns["fs_eeg"],ns["fs_ecg"],config.benchmark,comparisons,
                    tuple(ns.get("CLASS_NAMES",["low","mid","high"])))
                for table in (curves,scores):
                    table["seed"]=seed;table["fold"]=fold;table["label_fraction"]=fraction
                all_curves.append(curves);all_scores.append(scores)
                plot_benchmark(curves,out)
                pd.concat(all_curves).to_csv(root/"all_robustness_curves.csv",index=False)
                pd.concat(all_scores).to_csv(root/"all_cmrs_v1.csv",index=False)
                pd.concat(all_scores).groupby(["seed","fold","label_fraction","joint"]).agg(
                    cmrs_v1_pp=("cmrs_v1_pp","mean"),n_components=("cmrs_v1_pp","size")
                ).to_csv(root/"all_cmrs_v1_summary.csv")
                print(f"Saved fold={fold}, seed={seed}, labels={fraction} to {out}")
                del models
                if torch.cuda.is_available():torch.cuda.empty_cache()
    return pd.concat(all_curves,ignore_index=True),pd.concat(all_scores,ignore_index=True)
