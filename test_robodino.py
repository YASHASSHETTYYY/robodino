"""Scientific-invariant tests and a synthetic end-to-end protocol smoke run."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from robodino_benchmark import (
    ARTIFACTS,BenchmarkConfig,cmrs_v1,corrupt_signal,corrupt_pair,
    engineer_features,fit_temperature,paired_subject_cmrs_ci,prediction_metrics,
    run_benchmark,
)
from robodino_training import (
    CrossModalDINO,ResearchBackbone,ResearchClassifier,ResearchConfig,labeled_trial_indices,
    run_research_protocol,
)

torch.set_num_threads(1)


def notebook_encoder():
    notebook=json.loads(Path("robo-dino-model-67947a.ipynb").read_text(encoding="utf-8"))
    namespace={"torch":torch,"nn":nn,"F":F}
    exec("".join(notebook["cells"][15]["source"]),namespace)
    return namespace["SignalEncoder"]


class BenchmarkTests(unittest.TestCase):
    def test_corruptions_are_paired_and_rms_controlled(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(3,512)).astype(np.float32)
        original=x.copy()
        for artifact in ARTIFACTS:
            with self.subTest(artifact=artifact):
                clean=corrupt_signal(x,128,artifact,0,12)
                mild=corrupt_signal(x,128,artifact,.5,12)
                strong=corrupt_signal(x,128,artifact,1.,12)
                np.testing.assert_array_equal(x,original)
                np.testing.assert_array_equal(clean,x)
                np.testing.assert_allclose(strong-x,2*(mild-x),atol=1e-6)
                self.assertAlmostEqual(float(np.sqrt(np.mean((strong-x)**2))),2.,places=5)
                np.testing.assert_array_equal(strong,corrupt_signal(x,128,artifact,1.,12))

    def test_only_requested_modality_changes_and_batches_do_not_change_noise(self):
        e=np.ones((4,2,128),dtype=np.float32)
        c=np.ones((4,1,256),dtype=np.float32)
        cfg=BenchmarkConfig()
        noisy,unchanged=corrupt_pair(e,c,np.arange(4),128,256,"motion",.5,"eeg",0,cfg)
        np.testing.assert_array_equal(unchanged,c)
        first,_=corrupt_pair(e[:2],c[:2],np.arange(2),128,256,"motion",.5,"eeg",0,cfg)
        np.testing.assert_array_equal(first,noisy[:2])
        self.assertFalse(np.array_equal(noisy,e))

    def test_nyquist_is_checked(self):
        with self.assertRaises(ValueError):
            corrupt_signal(np.ones((2,64)),100,"powerline60",1,42)

    def test_brier_ece_and_fixed_class_metrics(self):
        y=np.array([0,1,2])
        metrics,cm,_,bins=prediction_metrics(np.zeros((3,3)),y,bins=15)
        self.assertAlmostEqual(metrics["brier"],2/3)
        self.assertAlmostEqual(metrics["ece"],0.)
        self.assertEqual(sum(b["count"] for b in bins),3)
        z=np.eye(3)*80
        metrics,cm,_,_=prediction_metrics(z,y)
        self.assertEqual(metrics["accuracy"],1.)
        self.assertEqual(metrics["balanced_accuracy"],1.)
        self.assertLess(metrics["brier"],1e-20)
        np.testing.assert_array_equal(cm,np.eye(3,dtype=int))

    def test_temperature_uses_clean_validation_and_reduces_nll(self):
        z=np.array([[8.,0,0],[0,8.,0],[0,8.,0]])
        y=np.array([0,1,2])
        temp=fit_temperature(z,y)
        before=prediction_metrics(z,y)[0]
        after=prediction_metrics(z,y,temp)[0]
        self.assertGreater(temp,1.)
        self.assertLess(after["nll"],before["nll"])
        self.assertEqual(before["accuracy"],after["accuracy"])

    def test_cmrs_signed_clean_adjusted_integral(self):
        severity=[0,.5,1]
        self.assertAlmostEqual(cmrs_v1(severity,[.8,.7,.6],[.7,.5,.3]),10.)
        self.assertAlmostEqual(cmrs_v1(severity,[.9,.8,.7],[.7,.5,.3]),10.)
        self.assertAlmostEqual(cmrs_v1(severity,[.7,.5,.3],[.8,.7,.6]),-10.)
        self.assertEqual(cmrs_v1(severity,[.5,.5,.5],[.5,.5,.5]),0.)
        with self.assertRaises(ValueError):
            cmrs_v1([.2,1],[.8,.7],[.8,.5])

    def test_subject_bootstrap_preserves_pairing(self):
        records=[]
        for model in ("joint","eeg"):
            for subject in (0,1,2):
                for severity in (0.,1.):
                    correct=8 if severity==0 else (7 if model=="joint" else 5)
                    cm=np.full((3,3),(10-correct)/2)
                    np.fill_diagonal(cm,correct)
                    records.append(dict(model=model,subject=subject,artifact="motion",scenario="eeg",
                        severity=severity,repeat=0,cm=cm.tolist()))
        point,lo,hi=paired_subject_cmrs_ci(records,"joint","eeg","eeg","motion",(0.,1.),50)
        self.assertAlmostEqual(point,10.)
        self.assertAlmostEqual(lo,point)
        self.assertAlmostEqual(hi,point)
        with self.assertRaises(ValueError):
            paired_subject_cmrs_ci(records[:-1],"joint","eeg","eeg","motion",(0.,1.),1)

    def test_trial_label_budgets_are_nested_and_grouped(self):
        meta=pd.DataFrame([dict(subject=s,trial_idx=t,arousal_cls=t%3)
            for s in (0,1,2) for t in range(6) for _ in range(2)])
        small,keys,_=labeled_trial_indices(meta,"arousal_cls",.25,42)
        large,_,_=labeled_trial_indices(meta,"arousal_cls",.5,42)
        self.assertTrue(set(small).issubset(large))
        self.assertEqual(len(small),2*len(keys))
        self.assertEqual(set(meta.iloc[small].arousal_cls),{0,1,2})

    def test_feature_baselines_handle_flat_signals(self):
        features=engineer_features(np.zeros((2,14,512)),np.zeros((2,2,1024)),128,256)
        self.assertEqual(features.shape,(2,14*12+2*10))
        self.assertTrue(np.isfinite(features).all())

    def test_distillation_gradients_and_teacher_ema(self):
        encoder=notebook_encoder()
        def factory(modality):
            return encoder(2 if modality=="eeg" else 1,8 if modality=="eeg" else 16,
                           4,"channel_time",8,1,2,2.,0.)
        config=ResearchConfig(ssl_epochs=1,supervised_epochs=1,batch_size=4)
        backbone=ResearchBackbone(factory,8,2,"joint")
        model=CrossModalDINO(backbone,config,prototypes=16)
        e,c=torch.randn(4,2,32),torch.randn(4,1,64)
        model.train()
        self.assertFalse(model.teacher.training)
        center=model.center.clone()
        loss,stats=model(e,c,.5)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(stats["cross_modal"],0.)
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in model.student.eeg.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.student.ecg.parameters()))
        self.assertTrue(all(p.grad is None for p in model.teacher.parameters()))
        self.assertFalse(torch.equal(center,model.center))
        source=next(model.student.parameters()); target=next(model.teacher.parameters())
        with torch.no_grad():source.add_(.01)
        expected=.9*target.clone()+.1*source
        model.ema_update(.9)
        torch.testing.assert_close(target,expected)

    def test_benchmark_rejects_reordered_test_windows(self):
        calls=[0]
        e=np.ones((3,2,32),dtype=np.float32);c=np.ones((3,1,64),dtype=np.float32)
        def batches():
            calls[0]+=1
            yield e,c,np.arange(3),np.zeros(3,dtype=int),np.arange(3) if calls[0]==1 else np.arange(3)[::-1]
        predict=lambda e,c:np.tile([1.,0,0],(len(e),1))
        config=BenchmarkConfig(artifacts=("motion",),scenarios=("eeg",),severities=(0.,1.),
                               noise_repeats=1,bootstrap_repeats=0,save_probabilities=False)
        with tempfile.TemporaryDirectory(dir=".") as folder:
            with self.assertRaises(ValueError):
                run_benchmark({"fixture":predict},batches,{"fixture":(np.eye(3),np.arange(3))},
                              folder,128,256,config)

    def test_full_protocol_synthetic_smoke(self):
        """Exercise every training family, exports, calibration and CMRS together."""
        encoder=notebook_encoder()
        rng=np.random.default_rng(8)
        metadata=pd.DataFrame([dict(subject=s,trial_idx=t,arousal_cls=t)
            for s in range(6) for t in range(3) for _ in range(2)])
        all_e=rng.normal(size=(len(metadata),2,32)).astype(np.float32)
        all_c=rng.normal(size=(len(metadata),1,64)).astype(np.float32)
        class Dataset(torch.utils.data.Dataset):
            def __init__(self,subjects,fold,target):
                self.indices=np.flatnonzero(metadata.subject.isin(subjects))
                self.y=metadata.iloc[self.indices].arousal_cls.to_numpy()
            def __len__(self):return len(self.indices)
            def __getitem__(self,i):
                index=self.indices[i]
                return torch.from_numpy(all_e[index]),torch.from_numpy(all_c[index]),int(self.y[i]),int(metadata.iloc[index].subject)
        cfg=ResearchConfig(ssl_epochs=1,supervised_epochs=1,batch_size=8,label_fractions=(.5,),
            benchmark=BenchmarkConfig(artifacts=("powerline50",),scenarios=("eeg","ecg"),
                severities=(0.,1.),noise_repeats=1,bootstrap_repeats=2,save_probabilities=True))
        with tempfile.TemporaryDirectory(dir=".") as folder:
            namespace=dict(SignalEncoder=encoder,DreamerWindows=Dataset,wins_df=metadata,
                SPLITS={0:dict(train=[0,1,2],val=[3],test=[4,5])},
                MC=dict(dim=8,depth=1,heads=2,mlp_ratio=2.,drop=0.,eeg_tokens="channel_time",
                        ecg_tokens="channel_time",n_classes=3),
                P=dict(results=folder),TARGET="arousal",N_EEG_CH=2,N_ECG_CH=1,
                PE=8,PC=16,NP=4,fs_eeg=128,fs_ecg=256,DEVICE=torch.device("cpu"))
            initial_heads={}
            class ObservedClassifier(ResearchClassifier):
                def __init__(self,backbone,n_classes):
                    super().__init__(backbone,n_classes)
                    initial_heads.setdefault(backbone.modality,[]).append(
                        {key:value.detach().clone() for key,value in self.head.state_dict().items()})
            with patch('robodino_training.ResearchClassifier',ObservedClassifier):
                curves,scores=run_research_protocol(namespace,cfg)
            for heads in initial_heads.values():
                self.assertGreaterEqual(len(heads),2)
                for head in heads[1:]:
                    for key in head:torch.testing.assert_close(head[key],heads[0][key],rtol=0,atol=0)
            self.assertEqual(curves.model.nunique(),16)
            self.assertEqual(len(curves),16*2*2)
            self.assertEqual(len(scores),6*2)
            root=Path(folder)/"research_v1"/"arousal"
            self.assertTrue((root/"all_cmrs_v1.csv").exists())
            self.assertTrue(list(root.rglob("*_confusion.png")))
            self.assertTrue(list(root.rglob("*.joblib")))
            self.assertTrue(list(root.rglob("classifier_best.pt")))
            self.assertTrue(np.isfinite(curves[["accuracy","ece","brier"]]).all().all())
            self.assertTrue(np.isfinite(scores.cmrs_v1_pp).all())


if __name__=="__main__":
    unittest.main(verbosity=2)
