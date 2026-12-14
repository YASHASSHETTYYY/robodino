"""Focused regressions for the post-study code audit; no new model claims."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from research_integrity import write_integrity_manifest,verify_integrity_manifest
from research_evaluation import labels_to_cm,clustered_seed_summary
from robodino_benchmark import BenchmarkConfig,corrupt_pair,paired_subject_cmrs_ci,energy_snr_db
from robodino_explainability import randomize_linear_locally
from evaluate_research_grade import evaluate


class CodeAuditTests(unittest.TestCase):
    def test_silent_signal_does_not_claim_infinite_snr_when_noise_is_present(self):
        self.assertEqual(energy_snr_db(0.,1.),-np.inf)
        self.assertTrue(np.isnan(energy_snr_db(0.,0.)))
        self.assertEqual(energy_snr_db(1.,0.),np.inf)
        self.assertAlmostEqual(energy_snr_db(10.,1.),10.)

    def verify_fixture(self,root):
        source='pass\n'
        identity=dict(source_sha256={},encoder_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                      seeds=[42],folds=[0])
        fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        (root/'encoder_definition.py').write_text(source,encoding='utf-8')
        (root/'protocol.json').write_text(json.dumps(dict(identity=identity,fingerprint=fingerprint,
            status='all_registered_training_completed')))
        output=root/'seed42/fold0';output.mkdir(parents=True)
        artifact=output/'classifier.pt';artifact.write_bytes(b'weights')
        write_integrity_manifest(output,[artifact])
        (output/'training_complete.json').write_text(json.dumps(dict(fingerprint=fingerprint,
            artifact_integrity_required=True)))
        return SimpleNamespace(run_name=str(root.resolve()),threads=1,bootstrap=2,verify_only=True),artifact

    def test_verify_only_checks_artifacts_without_loading_data(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            args,artifact=self.verify_fixture(Path(folder))
            with patch('evaluate_research_grade.prepare_eeg') as loader:
                evaluate(args)
                artifact.write_bytes(b'changed')
                with self.assertRaisesRegex(RuntimeError,'Artifact changed'):evaluate(args)
                loader.assert_not_called()

    def test_encoder_and_protocol_edits_are_rejected(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            root=Path(folder);args,_=self.verify_fixture(root)
            (root/'encoder_definition.py').write_text('raise RuntimeError\n')
            with self.assertRaisesRegex(RuntimeError,'encoder definition'):evaluate(args)
            protocol=json.loads((root/'protocol.json').read_text())
            protocol['identity']['folds']=[1]
            (root/'protocol.json').write_text(json.dumps(protocol))
            with self.assertRaisesRegex(RuntimeError,'fingerprint'):evaluate(args)

    def test_integrity_detects_same_size_edits_and_missing_files(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            root=Path(folder);artifact=root/'weights.pt';artifact.write_bytes(b'original')
            write_integrity_manifest(root,[artifact])
            verify_integrity_manifest(root)
            artifact.write_bytes(b'modified')
            with self.assertRaises(RuntimeError):verify_integrity_manifest(root)
            artifact.unlink()
            with self.assertRaises(RuntimeError):verify_integrity_manifest(root)

    def test_manifest_cannot_escape_its_directory(self):
        with tempfile.TemporaryDirectory(dir='.') as folder:
            root=Path(folder)
            with self.assertRaises(ValueError):write_integrity_manifest(root,[Path(__file__)])
            (root/'artifact_integrity.json').write_text(json.dumps(dict(schema=1,files={
                '../test_code_audit.py':dict(bytes=1,sha256='bad')})))
            with self.assertRaises(ValueError):verify_integrity_manifest(root)

    def test_fractional_nonfinite_and_text_labels_are_rejected(self):
        for labels in ([1.9],[np.nan],['1']):
            with self.subTest(labels=labels),self.assertRaises(ValueError):labels_to_cm(labels,[1])
        np.testing.assert_array_equal(labels_to_cm([0.,1.,2.],[0,1,2]),np.eye(3,dtype=int))

    def test_bootstrap_rejects_duplicate_trial_identity(self):
        record=dict(y=np.array([0,1]),pred=np.array([0,1]),subject=np.array([0,0]),
                    keys=np.array([[0,0],[0,0]]))
        with self.assertRaises(ValueError):clustered_seed_summary({42:record},n_boot=2)

    def test_legacy_notebook_fallback_fails_before_any_file_io(self):
        notebook=json.loads(Path('robo-dino-model-67947a.ipynb').read_text(encoding='utf-8'))
        source=next(''.join(c['source']) for c in notebook['cells']
                    if 'def _build_dreamer_pipeline(' in ''.join(c.get('source',[])))
        function=next(n for n in ast.parse(source).body
                      if isinstance(n,ast.FunctionDef) and n.name=='_build_dreamer_pipeline')
        namespace={};exec(ast.get_source_segment(source,function),namespace)
        with self.assertRaisesRegex(RuntimeError,'Canonical preprocessing'):
            namespace['_build_dreamer_pipeline']()

    def test_notebook_seed_does_not_depend_on_python_hash_seed(self):
        notebook=json.loads(Path('robo-dino-model-67947a.ipynb').read_text(encoding='utf-8'))
        source=next(''.join(c['source']) for c in notebook['cells']
                    if 'def stable_run_offset(' in ''.join(c.get('source',[])))
        node=next(n for n in ast.parse(source).body
                  if isinstance(n,ast.FunctionDef) and n.name=='stable_run_offset')
        script='import hashlib\n'+ast.get_source_segment(source,node)+'\nprint(stable_run_offset("bal_eeg_dino",997))'
        answers=[subprocess.check_output([sys.executable,'-c',script],env={**os.environ,
            'PYTHONHASHSEED':str(seed)},text=True).strip() for seed in (1,2)]
        self.assertEqual(answers[0],answers[1])

    def test_head_sanity_probe_preserves_global_rng(self):
        layer=torch.nn.Linear(8,3)
        state=torch.get_rng_state().clone()
        randomize_linear_locally(layer)
        torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)
        expected=layer.weight.detach().clone();randomize_linear_locally(layer)
        torch.testing.assert_close(layer.weight,expected,rtol=0,atol=0)
        if torch.cuda.is_available():
            layer=layer.cuda();states=torch.cuda.get_rng_state_all()
            randomize_linear_locally(layer)
            for before,after in zip(states,torch.cuda.get_rng_state_all()):
                torch.testing.assert_close(before,after,rtol=0,atol=0)

    def test_corruption_preserves_fractional_noise_and_rejects_missing_ids(self):
        e=np.ones((2,2,128),dtype=int);c=np.ones((2,1,256),dtype=int)
        config=BenchmarkConfig()
        noisy,_=corrupt_pair(e,c,[0,1],128,256,'motion',.1,'eeg',0,config)
        self.assertEqual(noisy.dtype,np.float32)
        self.assertTrue(np.any(noisy!=np.floor(noisy)))
        with self.assertRaises(ValueError):corrupt_pair(e,c,[0],128,256,'motion',.1,'eeg',0,config)

    def test_cmrs_rejects_duplicate_paired_observations(self):
        records=[dict(model=model,subject=0,artifact='motion',scenario='eeg',severity=s,
            repeat=0,cm=np.eye(3,dtype=int).tolist()) for model in ('joint','eeg') for s in (0.,1.)]
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            paired_subject_cmrs_ci(records+[records[0]],'joint','eeg','eeg','motion',(0.,1.),2)


if __name__=='__main__':unittest.main(verbosity=2)
