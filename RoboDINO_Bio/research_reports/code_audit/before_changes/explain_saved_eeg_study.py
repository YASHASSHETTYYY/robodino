"""Regenerate EEG pilot explanations from saved checkpoints without retraining."""
import hashlib
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from robodino_training import ResearchBackbone,ResearchClassifier
from robodino_explainability import export_eeg_explanation
from run_eeg_study import EEGStudyDataset


def main(study_root=None):
    torch.set_num_threads(4)
    root=Path(study_root) if study_root else Path.cwd()/"RoboDINO_Bio"/"results"/"eeg_explainability_pilot"
    config=json.loads((root/"study_config.json").read_text())
    cache=Path(config.get('preprocessed_cache',root/'preprocessed'))
    windows=pd.read_csv(cache/"windows.csv")
    eeg=np.load(cache/"eeg.npy",mmap_mode="r")
    with np.load(root/"training_normalization.npz") as norm:
        ds=EEGStudyDataset(eeg,windows,config["split"]["test"],norm["mean"],norm["std"],int(4*config["fs"]))
    notebook=json.loads(Path("robo-dino-model-67947a.ipynb").read_text(encoding="utf-8"))
    source="".join(notebook["cells"][15]["source"])
    if hashlib.sha256(source.encode()).hexdigest()!=config["encoder_source_sha256"]:
        raise ValueError("Encoder definitions changed since this checkpoint was trained.")
    namespace={"torch":torch,"nn":nn,"F":F};exec(source,namespace)
    def factory(modality):return namespace["SignalEncoder"](14,64,8,"channel_time",32,2,2,2.,0.)
    for name in ("eeg_vit_scratch","eeg_dino_finetuned"):
        model=ResearchClassifier(ResearchBackbone(factory,32,2,"eeg"),3)
        model.load_state_dict(torch.load(root/name/"classifier_best.pt",map_location="cpu",weights_only=True))
        model.eval()
        for label in range(3):
            index=int(np.flatnonzero(ds.y==label)[0]);e,c,y,subject=ds[index]
            record=export_eeg_explanation(model,e[None],c[None],config["fs"],config["channels"],
                root/name/f"explain_true_{label}",true_class=y,subject=subject,
                sample_id=int(ds.windows.index[index]),ig_steps=32)
            print(name,label,"IG convergence",record["integration_converged"],
                  "steps",record["steps"],"relative residual",record["relative_abs_residual"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',default=None)
    main(parser.parse_args().study_root)
