"""Create educational figures from model configuration and a real EEG window."""
import json
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR",str(Path.cwd()/".cache"/"matplotlib"))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
import numpy as np
import pandas as pd


def box(ax,x,y,w,h,text,color="#e7eef6"):
    patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02",facecolor=color,edgecolor="#7a8793",linewidth=.8)
    ax.add_patch(patch)
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=10)


def arrow(ax,start,end,text=None):
    ax.annotate("",xy=end,xytext=start,arrowprops=dict(arrowstyle="->",color="#394552",lw=1.3))
    if text:ax.text((start[0]+end[0])/2,(start[1]+end[1])/2+.12,text,ha="center",fontsize=9)


def save(fig,stem):
    for suffix in ("png","pdf"):fig.savefig(str(stem)+"."+suffix,dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    root=Path.cwd()/"RoboDINO_Bio"/"results"/"eeg_explainability_pilot"
    output=root/"study_diagrams";output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((root/"preprocessed"/"preprocessing.json").read_text())
    study=json.loads((root/"study_config.json").read_text())
    windows=pd.read_csv(root/"preprocessed"/"windows.csv")
    row=windows[windows.subject.isin(study["split"]["test"])].iloc[0]
    eeg=np.load(root/"preprocessed"/"eeg.npy",mmap_mode="r")
    fs=meta["fs"];start=int(row.start)
    x=np.array(eeg[start:start+int(4*fs)],copy=True)
    x=(x-x.mean(0))/(x.std(0)+1e-8)
    fig=plt.figure(figsize=(14,7),constrained_layout=True)
    grid=fig.add_gridspec(1,3,width_ratios=[2.,1.,1.2])
    ax=fig.add_subplot(grid[0])
    for i,name in enumerate(meta["channels"]):ax.plot(np.arange(len(x))/fs,x[:,i]*.18+i,lw=.7)
    for patch in range(1,8):ax.axvline(patch*.5,color="gray",alpha=.45,ls="--",lw=.7)
    ax.set(yticks=range(14),yticklabels=meta["channels"],xlabel="Seconds",title="Real held-out EEG: 14 channels × 512 samples")
    ax.invert_yaxis()
    ax=fig.add_subplot(grid[1])
    for channel in range(14):
        for patch in range(8):ax.add_patch(Rectangle((patch,channel),.9,.8,facecolor="#b9d6eb",edgecolor="none"))
    ax.set(xlim=(-.2,8),ylim=(14,-.5),xticks=[0,2,4,6],xticklabels=["0","1","2","3"],
           yticks=[0,6,13],yticklabels=[meta["channels"][i] for i in [0,6,13]],
           xlabel="Patch start (s)",title="112 channel/time tokens")
    ax=fig.add_subplot(grid[2]);ax.set(xlim=(0,5),ylim=(0,9));ax.axis("off")
    box(ax,.4,7,4,1,"One channel × 64 samples")
    box(ax,.4,5,4,1.1,"Linear projection\n64 → embedding dimension D")
    box(ax,.4,2.9,4,1.2,"Add channel, time and\nmodality embeddings")
    box(ax,.4,.6,4,1.3,"112 signal tokens + CLS\nOriginal D=192; pilot D=32")
    for top,bottom in [(7,6.1),(5,4.1),(2.9,1.9)]:arrow(ax,(2.4,top),(2.4,bottom))
    fig.suptitle("EEG patching — input structure, not an attention or importance map",fontsize=14)
    save(fig,output/"01_eeg_tokenization")

    fig,ax=plt.subplots(figsize=(15,8));ax.set(xlim=(0,15),ylim=(0,9));ax.axis("off")
    box(ax,.25,6.8,2,1.1,"EEG window\nTwo augmented views")
    box(ax,3.2,7.1,3.3,1.2,"Student transformer\nGradients update weights")
    box(ax,3.2,4.8,3.3,1.2,"Teacher transformer\nEMA weights; no gradients",color="#f9ead5")
    box(ax,7.3,7.1,2.7,1.2,"Student prototype head\n1024 outputs")
    box(ax,7.3,4.8,2.7,1.2,"Teacher prototype head\nCenter + sharpen",color="#f9ead5")
    box(ax,11,5.8,3.2,1.5,"Cross-view distribution match\nSelf-supervised loss\nNo emotion labels here")
    arrow(ax,(2.25,7.4),(3.2,7.7));arrow(ax,(2.25,7.2),(3.2,5.4))
    arrow(ax,(6.5,7.7),(7.3,7.7));arrow(ax,(6.5,5.4),(7.3,5.4))
    arrow(ax,(10,7.6),(11,6.8));arrow(ax,(10,5.4),(11,6.3))
    arrow(ax,(4.8,7.1),(4.8,6),"EMA")
    box(ax,.4,.55,4,2.3,"One encoder block\nLayerNorm → multi-head attention\n+ residual\nLayerNorm → MLP/GELU → + residual")
    box(ax,5.4,.55,4,2.3,"EEG encoder configuration\nOriginal: 6 blocks, 192 dimensions\n6 heads; MLP width 768\nPilot: 2 blocks, D=32, 2 heads")
    box(ax,10.2,.55,4,2.3,"Downstream supervised phase\nKeep pretrained teacher backbone\nReplace SSL head with classifier\nPredict low / mid / high arousal")
    fig.suptitle("DINO trains the transformer; it is not an extra classifier layer",fontsize=15)
    save(fig,output/"02_dino_and_transformer_layers")
    print("Saved educational PNG/PDF figures to",output)


if __name__=="__main__":main()
