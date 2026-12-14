"""EEG attention, integrated gradients and controlled input-removal probes.

Attention is descriptive, not a causal explanation. All class attributions
hold the target class fixed. Zero baselines mean the training-normalized mean.
"""
import copy
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR",str(Path.cwd()/".cache"/"matplotlib"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def logits_from_model(model,eeg,ecg):
    output=model(eeg,ecg)
    return output[0] if isinstance(output,tuple) else output


def randomize_linear_locally(layer,seed=123):
    """Match Linear.reset_parameters without changing CPU or CUDA global RNGs."""
    generator=torch.Generator(device=layer.weight.device).manual_seed(seed)
    torch.nn.init.kaiming_uniform_(layer.weight,a=math.sqrt(5),generator=generator)
    if layer.bias is not None:
        bound=1/math.sqrt(layer.in_features) if layer.in_features else 0
        torch.nn.init.uniform_(layer.bias,-bound,bound,generator=generator)


def attention_rollout(attentions):
    """Mean over heads, add identity residual, row-normalize, multiply layers.

    This is a heuristic attention-flow approximation, not a gradient or an
    exact decomposition of the transformer (MLPs/value projections are omitted).
    """
    if not attentions:
        raise ValueError("No attention layers were supplied.")
    first=attentions[0]
    if first.ndim!=4 or first.shape[-1]!=first.shape[-2]:
        raise ValueError("Expected (batch,heads,tokens,tokens) attention tensors.")
    n=first.shape[-1]
    identity=torch.eye(n,device=first.device,dtype=first.dtype)[None]
    rollout=identity.expand(first.shape[0],-1,-1).clone()
    for layer in attentions:
        if layer.shape[0]!=first.shape[0] or layer.shape[-2:]!=(n,n):
            raise ValueError("Attention shapes differ across layers.")
        matrix=layer.mean(1)+identity
        matrix=matrix/matrix.sum(-1,keepdim=True)
        rollout=matrix@rollout
    return rollout


def token_grid(weights,encoder):
    """Channel-major token order in the notebook: channel first, then time."""
    n_patches=encoder.tok.n_patches
    if encoder.tok.mode=="channel_time":
        return np.asarray(weights).reshape(encoder.tok.n_ch,n_patches)
    if encoder.tok.mode=="time":
        return np.asarray(weights).reshape(1,n_patches)
    raise ValueError("Unsupported tokenizer layout.")


def _save_figure(fig,stem):
    stem=Path(stem)
    stem.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(str(stem)+".png",dpi=180,bbox_inches="tight")
    fig.savefig(str(stem)+".pdf",bbox_inches="tight")
    plt.close(fig)


def _heatmap(ax,values,names,window_seconds,title,signed=False):
    vmax=max(float(np.max(np.abs(values))),1e-12)
    image=ax.imshow(values,aspect="auto",origin="upper",cmap="RdBu_r" if signed else "viridis",
        vmin=-vmax if signed else 0,vmax=vmax,extent=(0,window_seconds,len(names)-.5,-.5))
    ax.set_yticks(range(len(names)),names)
    ax.set(xlabel="Time within window (s)",ylabel="EEG channel" if len(names)>1 else "Token",title=title)
    return image


@torch.no_grad()
def export_attention_maps(encoder,eeg,channel_names,fs,output_dir,title="EEG encoder"):
    """Export true attention weights from a trained encoder; no synthetic maps."""
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    encoder.eval()
    device=next(encoder.parameters()).device
    eeg=torch.as_tensor(eeg,dtype=torch.float32,device=device)
    if eeg.shape[0]!=1:
        raise ValueError("Explain one window at a time to preserve example identity.")
    _,_,layers=encoder(eeg,return_attn=True)
    raw=layers[-1][0,:,0,1:].cpu().numpy()
    rollout=attention_rollout(layers)[0,0,1:].cpu().numpy()
    # Condition on signal tokens for display: remove CLS self-attention mass.
    display_raw=raw/np.maximum(raw.sum(1,keepdims=True),1e-12)
    display_rollout=rollout/max(rollout.sum(),1e-12)
    names=list(channel_names) if encoder.tok.mode=="channel_time" else ["All channels mixed"]
    grid=token_grid(display_raw.mean(0),encoder)
    rollout_grid=token_grid(display_rollout,encoder)
    duration=eeg.shape[-1]/fs
    fig,axes=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
    for ax,values,label in zip(axes,(grid,rollout_grid),("Last block: CLS attention","Residual attention rollout")):
        im=_heatmap(ax,values,names,duration,label)
        fig.colorbar(im,ax=ax,label="Conditional attention mass")
    fig.suptitle(title)
    _save_figure(fig,output/"attention_and_rollout")
    heads=raw.shape[0]
    columns=min(3,heads);rows=int(np.ceil(heads/columns))
    fig,axes=plt.subplots(rows,columns,figsize=(5*columns,4.5*rows),squeeze=False,constrained_layout=True)
    for head,ax in enumerate(axes.flat):
        if head>=heads:ax.axis("off");continue
        im=_heatmap(ax,token_grid(display_raw[head],encoder),names,duration,f"Head {head+1}")
        fig.colorbar(im,ax=ax)
    fig.suptitle(title+" — last-block heads")
    _save_figure(fig,output/"attention_heads")
    columns=min(3,len(layers));rows=int(np.ceil(len(layers)/columns))
    fig,axes=plt.subplots(rows,columns,figsize=(5*columns,4.5*rows),squeeze=False,constrained_layout=True)
    for index,ax in enumerate(axes.flat):
        if index>=len(layers):ax.axis("off");continue
        weights=layers[index][0,:,0,1:].mean(0).cpu().numpy()
        weights=weights/max(weights.sum(),1e-12)
        im=_heatmap(ax,token_grid(weights,encoder),names,duration,f"Encoder block {index+1}")
        fig.colorbar(im,ax=ax)
    fig.suptitle(title+" — attention by encoder block")
    _save_figure(fig,output/"attention_layers")
    np.savez_compressed(output/"attention_arrays.npz",last_cls_attention_raw=raw,
        last_cls_attention_conditional=display_raw,rollout_cls_raw=rollout,
        rollout_conditional=display_rollout,
        per_layer=np.stack([layer[0].cpu().numpy() for layer in layers]))
    pd.DataFrame(grid,index=names,columns=[f"patch_{i}" for i in range(grid.shape[1])]).to_csv(output/"attention_channel_time.csv")
    pd.DataFrame(rollout_grid,index=names).to_csv(output/"rollout_channel_time.csv")
    return grid,rollout_grid


def integrated_gradients(model,eeg,ecg,target_class,steps=32):
    """Gauss-Legendre IG for a FIXED class logit, relative to zero inputs.

    ECG attribution is zero when the model does not use ECG. Returned residual
    checks the numerical completeness relation: sum(IG) ~ f(x)-f(baseline).
    """
    if steps<2 or eeg.shape[0]!=1:
        raise ValueError("Use >=2 steps and one example.")
    model.eval()
    e=eeg.detach();c=ecg.detach()
    grad_e=torch.zeros_like(e);grad_c=torch.zeros_like(c)
    nodes,weights=np.polynomial.legendre.leggauss(steps)
    with torch.enable_grad():
        for alpha,weight in zip((nodes+1)/2,weights/2):
            ei=(alpha*e).detach().requires_grad_(True)
            ci=(alpha*c).detach().requires_grad_(True)
            score=logits_from_model(model,ei,ci)[0,target_class]
            ge,gc=torch.autograd.grad(score,(ei,ci),allow_unused=True)
            if ge is not None:grad_e+=weight*ge
            if gc is not None:grad_c+=weight*gc
    ig_e=e*grad_e;ig_c=c*grad_c
    with torch.no_grad():
        delta=float((logits_from_model(model,e,c)[0,target_class]-
                     logits_from_model(model,torch.zeros_like(e),torch.zeros_like(c))[0,target_class]).cpu())
    residual=delta-float((ig_e.sum()+ig_c.sum()).cpu())
    return ig_e.detach(),ig_c.detach(),dict(logit_difference=delta,completeness_residual=residual,
        relative_abs_residual=abs(residual)/max(abs(delta),1e-8),steps=steps,
        quadrature="Gauss-Legendre")


@torch.no_grad()
def input_removal_scores(model,eeg,ecg,target_class,channel_names,fs):
    """Fixed-target probability drops under mean replacement or band removal.

    Positive means the removed signal supported the original target; negative
    means its removal increased confidence. This is model sensitivity under an
    artificial intervention, not proof of a biological cause.
    """
    model.eval()
    def score(e):return float(logits_from_model(model,e,ecg).softmax(-1)[0,target_class].cpu())
    original=score(eeg)
    channels=[]
    for i,name in enumerate(channel_names):
        removed=eeg.clone();removed[:,i]=0
        after=score(removed)
        channels.append(dict(channel=name,original_probability=original,removed_probability=after,
                             probability_drop=original-after))
    bands=[]
    frequencies=torch.fft.rfftfreq(eeg.shape[-1],d=1/fs,device=eeg.device)
    spectrum=torch.fft.rfft(eeg,dim=-1)
    for name,lo,hi in (("delta",.5,4),("theta",4,8),("alpha",8,13),("beta",13,30),("gamma",30,45)):
        removed=spectrum.clone()
        removed[...,(frequencies>=lo)&(frequencies<hi)]=0
        after=score(torch.fft.irfft(removed,n=eeg.shape[-1],dim=-1))
        bands.append(dict(band=name,low_hz=lo,high_hz=hi,original_probability=original,
                          removed_probability=after,probability_drop=original-after))
    return pd.DataFrame(channels),pd.DataFrame(bands)


def export_eeg_explanation(model,eeg,ecg,fs,channel_names,output_dir,true_class=None,
                           subject=None,sample_id=None,ig_steps=32):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    device=next(model.parameters()).device
    eeg=torch.as_tensor(eeg,dtype=torch.float32,device=device)
    ecg=torch.as_tensor(ecg,dtype=torch.float32,device=device)
    model.eval()
    with torch.no_grad():
        logits=logits_from_model(model,eeg,ecg)
        target=int(logits.argmax(-1)[0])
        probabilities=logits.softmax(-1)[0].cpu().tolist()
    encoder=getattr(model.backbone,"eeg",None)
    if encoder is None:
        raise ValueError("Expected a classifier with backbone.eeg encoder.")
    export_attention_maps(encoder,eeg,channel_names,fs,output,title=f"Predicted class {target}; true class {true_class}")
    ig,ig_ecg,diagnostic=integrated_gradients(model,eeg,ecg,target,ig_steps)
    # Transformer normalization can make gradients change rapidly near the
    # baseline. Refine integration instead of silently plotting inaccurate IG.
    tolerance=1e-5+.01*abs(diagnostic["logit_difference"])
    while abs(diagnostic["completeness_residual"])>tolerance and diagnostic["steps"]<512:
        ig,ig_ecg,diagnostic=integrated_gradients(model,eeg,ecg,target,min(512,2*diagnostic["steps"]))
    diagnostic["completeness_tolerance"]=tolerance
    diagnostic["integration_converged"]=abs(diagnostic["completeness_residual"])<=tolerance
    values=ig[0].cpu().numpy()
    patch=encoder.tok.patch
    patch_ig=values.reshape(values.shape[0],-1,patch).sum(-1)
    channels,bands=input_removal_scores(model,eeg,ecg,target,channel_names,fs)
    channels["mean_abs_ig"]=np.mean(np.abs(values),axis=1)
    channels["signed_ig_sum"]=np.sum(values,axis=1)
    channels.to_csv(output/"channel_importance.csv",index=False)
    bands.to_csv(output/"band_removal.csv",index=False)
    np.savez_compressed(output/"integrated_gradients.npz",eeg=values,ecg=ig_ecg.cpu().numpy(),
                        fixed_target=target,baseline="zero_training_normalized_mean")
    fig,ax=plt.subplots(figsize=(10,6),constrained_layout=True)
    im=_heatmap(ax,patch_ig,list(channel_names),eeg.shape[-1]/fs,
        f"Signed integrated gradients for fixed class {target}",signed=True)
    fig.colorbar(im,ax=ax,label="Contribution to target logit relative to zero baseline")
    _save_figure(fig,output/"integrated_gradients_channel_time")
    fig,axes=plt.subplots(1,2,figsize=(13,4),constrained_layout=True)
    axes[0].bar(channels.channel,100*channels.probability_drop,color="steelblue")
    axes[0].tick_params(axis="x",labelrotation=60)
    axes[1].bar(bands.band,100*bands.probability_drop,color="darkorange")
    for ax,title in zip(axes,("Replace one channel with normalized mean","Remove one EEG frequency band")):
        ax.axhline(0,color="gray",linewidth=.8)
        ax.set(title=title,ylabel="Fixed-target probability drop (percentage points)")
    _save_figure(fig,output/"channel_and_frequency_removal")
    # Sanity probe: replace only the trained classifier's final linear layer.
    randomized=copy.deepcopy(model)
    linear_layers=[module for module in randomized.head.modules() if isinstance(module,torch.nn.Linear)]
    if linear_layers:
        randomize_linear_locally(linear_layers[-1])
        random_ig,_,_=integrated_gradients(randomized,eeg,ecg,target,diagnostic["steps"])
        np.save(output/"randomized_head_ig.npy",random_ig[0].cpu().numpy())
        diagnostic["randomized_head_mean_abs_ig_change"]=float((random_ig-ig).abs().mean().cpu())
    record=dict(true_class=true_class,predicted_class=target,subject=subject,sample_id=sample_id,
        raw_probabilities=probabilities,attribution_target="fixed predicted class logit",
        occlusion_target="fixed predicted class raw probability",attention_is_class_specific=False,
        biological_causality_established=False,**diagnostic)
    (output/"explanation_metadata.json").write_text(json.dumps(record,indent=2))
    return record


def plot_metric_comparison(results,path):
    columns=["accuracy_pct","macro_f1_pct","sensitivity_macro_pct","specificity_macro_pct"]
    labels=["Accuracy","Macro F1","Macro sensitivity","Macro specificity"]
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    x=np.arange(len(columns));width=.8/max(len(results),1)
    for i,(_,row) in enumerate(results.iterrows()):
        bars=ax.bar(x+(i-(len(results)-1)/2)*width,[row[c] for c in columns],width=width,label=row["model"])
        ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=8)
    ax.set(xticks=x,xticklabels=labels,ylabel="Percent",ylim=(0,105),
           title="Real DREAMER EEG pilot: same compact ViT, different initialization")
    ax.legend(fontsize=8)
    _save_figure(fig,Path(path).with_suffix(""))
