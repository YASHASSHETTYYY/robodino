import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from evaluate_research_grade import canonical,paired_delta,evaluate


class EvaluationTests(unittest.TestCase):
    def test_outer_test_cannot_run_before_training_completes(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            root=Path(folder).resolve()
            (root/'protocol.json').write_text(json.dumps(dict(status='training',identity={})))
            with patch('evaluate_research_grade.prepare_eeg') as loader:
                with self.assertRaises(RuntimeError):
                    evaluate(SimpleNamespace(run_name=str(root),threads=1,bootstrap=10))
                loader.assert_not_called()

    def test_paired_subject_delta_uses_the_same_participants_across_seeds(self):
        record=dict(y=np.array([0,1,2]*2),pred=np.array([0,1,2]*2),
                    subject=np.repeat([0,1],3),keys=np.array([[s,t] for s in (0,1) for t in range(3)]))
        bad={**record,'pred':np.zeros(6,dtype=int)}
        point,lo,hi=paired_delta({42:record,43:record},{42:bad,43:bad},n_boot=30)
        np.testing.assert_allclose(point,[200/3,250/3,200/3,100/3])
        np.testing.assert_allclose(lo,point)
        np.testing.assert_allclose(hi,point)
        mismatched={**bad,'keys':bad['keys'][::-1]}
        with self.assertRaises(ValueError):paired_delta({42:record},{42:mismatched},n_boot=2)

    def test_canonical_order_preserves_prediction_identity(self):
        record=dict(keys=np.array([[1,0],[0,1],[0,0]]),y=np.array([2,1,0]),pred=np.array([1,2,0]))
        result=canonical(record)
        np.testing.assert_array_equal(result['keys'],[[0,0],[0,1],[1,0]])
        np.testing.assert_array_equal(result['y'],[0,1,2])
        np.testing.assert_array_equal(result['pred'],[0,2,1])

    def test_saved_outer_folds_cover_each_subject_once(self):
        splits=json.loads(Path('RoboDINO_Bio/results/splits_subjectwise.json').read_text())['folds']
        tested=[]
        for split in splits.values():
            train,val,test=(set(split[key]) for key in ('train','val','test'))
            self.assertFalse(train&val or train&test or val&test)
            self.assertEqual(train|val|test,set(range(23)))
            tested.extend(test)
        self.assertEqual(sorted(tested),list(range(23)))


if __name__=='__main__':unittest.main(verbosity=2)
