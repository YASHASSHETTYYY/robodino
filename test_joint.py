"""Numerical invariants for the new synchronized trial pipeline."""
import unittest
import copy
import torch
from joint_train import backbone, CrossModalDINO, ResearchConfig
import numpy as np
from joint_data import GRID,features
from joint_stats import scores,confusion,calibration,subject_weights
from joint_predict import inference_grid,CONDITIONS
from joint_gate import fuse
from joint_train import selection
from robodino_benchmark import prediction_metrics,cmrs_v1
from scipy.special import softmax

class JointStudyTests(unittest.TestCase):
    def test_zero_weight_excludes_cross_loss_even_when_logged(self):
        a=CrossModalDINO(backbone([112,18],'joint'),ResearchConfig(cross_modal_weight=0.),prototypes=32)
        b=copy.deepcopy(a)
        b.config.cross_modal_weight=1.
        e,c=torch.randn(4,112,10),torch.randn(4,18,10)
        with torch.random.fork_rng():
            torch.manual_seed(13)
            loss_a,log_a=a(e,c)
            torch.manual_seed(13)
            loss_b,log_b=b(e,c)
        self.assertGreater(log_a['cross_modal'],0.)
        self.assertAlmostEqual(log_a['cross_modal'],log_b['cross_modal'],places=6)
        self.assertAlmostEqual(loss_a.item(),log_a['dino'],places=6)
        self.assertAlmostEqual((loss_b-loss_a).item(),log_b['cross_modal'],places=5)
        loss_a.backward()
        loss_b.backward()
        self.assertFalse(torch.allclose(a.student.eeg.embed.weight.grad,b.student.eeg.embed.weight.grad))

    def test_all_scenarios_are_paired(self):
        joint,order=inference_grid('joint')
        self.assertEqual(len(order),181)
        for i,(sc,a,r,s) in enumerate(CONDITIONS):
            for m,name in enumerate(['eeg','ecg']):
                rows,lookup=inference_grid(name)
                self.assertEqual(rows[m,lookup[i]],joint[m,i])
                self.assertEqual(joint[m,i]!=0,sc in ('both',name))
            if sc=='both':self.assertEqual(joint[0,i],joint[1,i])

    def test_calibration_and_metrics_match_original_scalar_methods(self):
        rng=np.random.default_rng(3)
        z=rng.normal(size=(3,7,45,3))
        t=rng.uniform(.1,2,(3,1,45,1))
        y=np.arange(45)%3
        met,bins=calibration(z,y,t)
        self.assertTrue(np.all(bins[0].sum(-1)==45))
        disp,_=scores(confusion(y,z.argmax(-1)))
        for i in range(3):
            for j in range(7):
                expected=prediction_metrics(z[i,j]/t[i,0],y)[0]
                for k in ('accuracy','macro_f1','balanced_accuracy','brier','ece','nll'):
                    self.assertAlmostEqual({**met,**disp}[k][i,j],expected[k],places=10)

    def test_participant_resampling_yields_balanced_accuracy_and_signed_cmrs(self):
        y=np.tile([0,1,1,2],5)
        keys=np.column_stack([np.repeat(np.arange(5),4),np.tile(np.arange(4),5)])
        w=subject_weights(keys,y,100)
        np.testing.assert_allclose(w@np.eye(3)[y],1/3)
        rng=np.random.default_rng(1)
        j,u=rng.integers(0,2,(2,5,20))
        value=np.trapezoid((j-u)-(j-u)[0],GRID,axis=0)
        self.assertAlmostEqual(100*w[0]@value,cmrs_v1(GRID,j@w[0],u@w[0]))

    def test_quality_gate_can_ignore_the_corrupted_sensor(self):
        p=np.array([[.9,.05,.05],[.1,.2,.7],[.3,.4,.3]])
        np.testing.assert_allclose(softmax(fuse(p,np.array([0.,1.]),True)),p[1])
        np.testing.assert_allclose(softmax(fuse(p,np.array([1.,0.]),True)),p[0])
        self.assertTrue(np.isfinite(fuse(p,np.zeros(2),True)).all())

    def test_nested_budgets_exclude_held_out_subjects(self):
        y=np.arange(90)%3
        train=np.arange(54)
        last=set()
        for b in [10,25,50,100]:
            chosen=selection(train,y,43,1,b)
            self.assertEqual(set(y[chosen]),{0,1,2})
            self.assertTrue(last<=set(chosen)<=set(train))
            last=set(chosen)
        self.assertEqual(last,set(train))

    def test_paired_features_independent_across_participants(self):
        rng=np.random.default_rng(3)
        for m,c,fs in [(0,14,128),(1,2,256)]:
            a=rng.normal(size=(2,10,c,fs*6)).astype('f')
            before=features(a,m)
            a[1]*=100
            np.testing.assert_allclose(features(a,m)[0],before[0])
            self.assertTrue(np.isfinite(before).all())

if __name__=='__main__':unittest.main()
