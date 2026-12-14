import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from robodino_explainability import (
    attention_rollout,token_grid,integrated_gradients,input_removal_scores,export_eeg_explanation,
)
from robodino_training import ResearchBackbone,ResearchClassifier
from test_robodino import notebook_encoder


class LinearEEG(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Linear(24,3)
        with torch.no_grad():
            self.head.weight.copy_(torch.arange(72).reshape(3,24)/100)
            self.head.bias.zero_()
    def forward(self,eeg,ecg):return self.head(eeg.flatten(1))


class ExplainabilityTests(unittest.TestCase):
    def test_rollout_includes_residual_and_preserves_probability_rows(self):
        a=torch.tensor([[[[.7,.3],[.2,.8]]]])
        b=torch.tensor([[[[.4,.6],[.1,.9]]]])
        r=attention_rollout([a,b])
        expected=((b[0,0]+torch.eye(2))/2)@((a[0,0]+torch.eye(2))/2)
        torch.testing.assert_close(r[0],expected)
        torch.testing.assert_close(r.sum(-1),torch.ones(1,2))

    def test_layout_preserves_channel_major_order(self):
        encoder=SimpleNamespace(tok=SimpleNamespace(n_ch=2,n_patches=3,mode="channel_time"))
        np.testing.assert_array_equal(token_grid(np.arange(6),encoder),[[0,1,2],[3,4,5]])
        encoder.tok.mode="time"
        self.assertEqual(token_grid(np.arange(3),encoder).shape,(1,3))

    def test_ig_exact_linear_model_and_unused_ecg(self):
        model=LinearEEG()
        e=torch.linspace(-1,1,24).reshape(1,3,8)
        c=torch.ones(1,1,8)
        ig,ecg,diagnostic=integrated_gradients(model,e,c,target_class=1,steps=8)
        expected=e*model.head.weight[1].reshape(1,3,8)
        torch.testing.assert_close(ig,expected)
        torch.testing.assert_close(ecg,torch.zeros_like(c))
        self.assertLess(abs(diagnostic["completeness_residual"]),1e-5)

    def test_occlusion_uses_fixed_target_and_does_not_mutate_inputs(self):
        model=LinearEEG()
        e=torch.ones(1,3,128)
        # Match this longer example without changing the scoring semantics.
        model.head=nn.Linear(3*128,3,bias=False)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.weight[0,:128]=.01
        before=e.clone()
        channels,bands=input_removal_scores(model,e,torch.zeros(1,1,1),0,["A","B","C"],128)
        self.assertGreater(channels.iloc[0].probability_drop,0)
        self.assertAlmostEqual(channels.iloc[1].probability_drop,0)
        torch.testing.assert_close(e,before)
        self.assertEqual(len(bands),5)

    def test_exports_are_from_actual_weights_and_model_stays_unchanged(self):
        encoder=notebook_encoder()
        def factory(modality):return encoder(2,8,4,"channel_time",8,1,2,2.,0.)
        model=ResearchClassifier(ResearchBackbone(factory,8,2,"eeg"),3).eval()
        e=torch.randn(1,2,32);c=torch.zeros(1,1,1)
        before={key:value.clone() for key,value in model.state_dict().items()}
        with tempfile.TemporaryDirectory(dir=".") as folder:
            record=export_eeg_explanation(model,e,c,128,["A","B"],folder,true_class=1,ig_steps=4)
            paths={p.name for p in Path(folder).iterdir()}
            self.assertIn("attention_and_rollout.png",paths)
            self.assertIn("integrated_gradients_channel_time.pdf",paths)
            self.assertIn("channel_importance.csv",paths)
            self.assertIn("band_removal.csv",paths)
            self.assertFalse(record["attention_is_class_specific"])
            self.assertFalse(record["biological_causality_established"])
            with np.load(Path(folder)/"attention_arrays.npz") as weights:
                np.testing.assert_allclose(weights["last_cls_attention_conditional"].sum(1),1,atol=1e-6)
        for key,value in model.state_dict().items():torch.testing.assert_close(value,before[key])


if __name__=="__main__":unittest.main(verbosity=2)
