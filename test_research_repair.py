"""Regressions for the frozen-teacher bug and independent trial evaluation."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
from robodino_training import ResearchBackbone,CrossModalDINO,ResearchConfig,finetune_research
from research_evaluation import aggregate_trials,equal_trial_indices,clustered_seed_summary
from test_robodino import notebook_encoder


class RepairTests(unittest.TestCase):
    def test_frozen_teacher_is_really_finetuned_and_loss_weights_are_train_only(self):
        Encoder=notebook_encoder()
        def factory(modality):return Encoder(2,8,4,'channel_time',8,1,2,2.,0.)
        teacher=CrossModalDINO(ResearchBackbone(factory,8,2,'eeg'),prototypes=16).teacher
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        before={name:p.clone() for name,p in teacher.named_parameters()}
        y=torch.tensor([0]*6+[1]*3+[2]*3)
        ds=TensorDataset(torch.randn(12,2,32),torch.zeros(12,1,1),y,torch.zeros(12,dtype=torch.long))
        cfg=ResearchConfig(ssl_epochs=1,supervised_epochs=2,head_warmup_epochs=1,batch_size=4)
        with tempfile.TemporaryDirectory(dir='.') as folder:
            predictor=finetune_research(teacher,DataLoader(ds,batch_size=4),ds,cfg,
                torch.device('cpu'),Path(folder),3,pretrained=True)
            audit=json.loads((Path(folder)/'finetuning_audit.json').read_text())
            self.assertGreater(audit['backbone_update_l2'],0)
            self.assertTrue(all(p.requires_grad for p in predictor.model.backbone.parameters()))
            self.assertTrue(any(not torch.equal(p,before[name]) for name,p in predictor.model.backbone.named_parameters()))
            np.testing.assert_allclose(audit['class_weights'],[.6,1.2,1.2],rtol=1e-6)
            self.assertEqual(audit['backbone_lr'],audit['head_lr'])

    def test_double_class_reweighting_is_rejected(self):
        Encoder=notebook_encoder()
        def factory(modality):return Encoder(2,8,4,'channel_time',8,1,2,2.,0.)
        ds=TensorDataset(torch.randn(6,2,32),torch.zeros(6,1,1),torch.tensor([0,1,2]*2),torch.zeros(6,dtype=torch.long))
        loader=DataLoader(ds,batch_size=3,sampler=WeightedRandomSampler(torch.ones(6),6))
        with tempfile.TemporaryDirectory(dir='.') as folder:
            with self.assertRaises(ValueError):
                finetune_research(ResearchBackbone(factory,8,2,'eeg'),loader,ds,ResearchConfig(),
                    torch.device('cpu'),Path(folder),3)

    def test_trial_ids_cannot_merge_different_subjects(self):
        z=np.array([[4,0,0],[3,0,0],[0,4,0],[0,3,0]],float)
        logits,y,keys=aggregate_trials(z,np.array([0,0,1,1]),np.array([[0,0],[0,0],[1,0],[1,0]]))
        np.testing.assert_array_equal(y,[0,1])
        np.testing.assert_array_equal(logits.argmax(1),[0,1])
        np.testing.assert_array_equal(keys,[[0,0],[1,0]])
        with self.assertRaises(ValueError):aggregate_trials(z,np.array([0,1,1,1]),np.array([[0,0],[0,0],[1,0],[1,0]]))

    def test_trial_budget_is_even_and_label_independent(self):
        meta=pd.DataFrame({'subject':[0]*13,'trial_idx':[0]*10+[1]*3})
        np.testing.assert_array_equal(equal_trial_indices(meta,2),[0,9,10,12])

    def test_repeated_seeds_are_not_extra_independent_subjects(self):
        record=dict(y=np.array([0,1,2]*2),pred=np.array([0,1,1,0,2,2]),
                    subject=np.repeat([0,1],3),keys=np.array([[s,t] for s in (0,1) for t in range(3)]))
        one=clustered_seed_summary({42:record},n_boot=30)
        repeated=clustered_seed_summary({42:record,43:record},n_boot=30)
        np.testing.assert_allclose(one['ci_lo'],repeated['ci_lo'])
        np.testing.assert_allclose(one['ci_hi'],repeated['ci_hi'])
        self.assertEqual(repeated['n_subjects'],2)
        self.assertEqual(repeated['n_trials'],6)


if __name__=='__main__':unittest.main(verbosity=2)
