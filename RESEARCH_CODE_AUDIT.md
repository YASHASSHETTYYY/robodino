# RoboDINO-Bio code and research audit

Audit date: 12 December 2026. Confirmed defects were found and repaired. This is not a guarantee that every possible defect has been excluded.

The completed `research_grade_v2` measurements and frozen source snapshots were preserved. Changes in this audit apply to future executions. No new empirical DREAMER performance claim follows from these changes.

## Confirmed findings

| Priority | Finding and evidence | Scope and repair |
| --- | --- | --- |
| High | The legacy notebook `_build_dreamer_pipeline` fallback loaded raw signals without the canonical filtering, while using canonical cache filenames. Running selected cells could silently change preprocessing or overwrite a cache. | Alternate notebook execution; not the completed v2 driver. Removed the fallback and made it require canonical setup/preprocessing. |
| High | Legacy experiment seeds used Python `hash()`, which changes between processes. The same experiment name produced different offsets with different process hash seeds; setting `PYTHONHASHSEED` after Python starts does not fix this. | Historical notebook paths. Replaced these offsets with SHA-256 based offsets and tested in two separate processes. Saved historical outputs remain historical. |
| High | `run_research_protocol` reseeded before constructing a scratch backbone, while the pretrained branch copied a backbone without consuming equivalent random numbers. Identically named seeds therefore produced different initial classifier heads. | Generic multimodal runner; the completed v2 EEG driver already reseeded after backbone construction. Added a reset immediately before fine-tuning and verified identical initial heads across all compared families in the synthetic integration test. |
| High | Reproducibility checks covered only four source files. They omitted preprocessing/metric dependencies and did not validate the saved encoder source, runtime, cached file contents, or training artifact contents. A completion marker alone could not detect an overwritten checkpoint. | Added broader source freezing, encoder/protocol/runtime checks, cache manifests, and per-run artifact manifests. New caches also register preprocessing implementation identity. Existing caches with incompatible provenance are rejected rather than overwritten. These safeguards cannot retroactively prove the contents of old unsealed artifacts. |
| Medium | Confusion-matrix construction converted fractional class labels to integers before checking them: label `1.9` could be accepted as class `1`. Duplicate trial identities were also accepted by a bootstrap helper. | Added rejection of fractional/nonfinite/text labels and duplicate or inconsistent subject/trial identities. Existing v2 labels were independently checked and are integer-valued and correct. |
| Medium | Corrupting an integer signal batch could round fractional noise; mismatched ID counts could leave part of a batch uncorrupted. Duplicate CMRS observations could silently overwrite entries in the pairing lookup. Silent signals with nonzero injected noise were incorrectly assigned positive infinite SNR. | Corruptions now use float32 batches and validate identity alignment. CMRS rejects duplicate observations. SNR handles silence and noise explicitly. The completed clean EEG study does not use these corruption paths. |
| Medium | The attribution sanity probe seeded all CUDA generators but restored only CPU state. IG refinement could exceed its stated 512-step refinement ceiling for some starting values. | Replaced global seeding with a local device generator and capped refinement doubling. CPU regression passed; CUDA-specific execution was unavailable on this host. |
| Low | The repeated EEG driver's nested configuration retained default single-fold/single-seed values even though top-level registration correctly listed all 15 runs. A generic metadata field also implied publication readiness from run count alone. | Future registrations now store consistent fold/seed configuration. Metadata describes repeated-CV coverage and explicitly records absence of external validation. Completed v2 top-level registration and actual run coverage were correct. |

The earlier frozen-teacher fine-tuning defect is documented separately in `RESEARCH_REPAIR_REPORT.md`. It was already fixed before the completed v2 study; all 30 selected neural checkpoints recorded nonzero encoder updates.

## Checks on existing empirical results

The audit independently checked the existing v2 outputs before modifying implementation files:

- Recomputed accuracy, macro-F1 and balanced accuracy from all 18 out-of-fold prediction files: six methods, three seeds. They match the primary report within numerical tolerance.
- Checked 414 unique subject/trial identities per seed and their held-out fold assignments. No train/validation/test subject overlap was found in those assignments.
- Compared all 414 trial labels with the original DREAMER MATLAB ratings and confirmed the three-class arousal mapping.
- Reconstructed filtering directly from the raw MATLAB recordings for three selected trials. Their cached float32 values matched exactly. This is a spot check of filtering, not verification of every cached sample.
- Verified that all four originally registered source hashes matched at the beginning of the audit. Archived-source replay still passes registered-source, saved-encoder, runtime and completion checks.

Machine-readable evidence: `RoboDINO_Bio/research_reports/code_audit/existing_results_checks.json`. Pre-audit Python sources are retained in `RoboDINO_Bio/research_reports/code_audit/before_changes/`.

## Research conclusions that remain unresolved

1. **Some models still collapse.** DINO fine-tuning collapsed to one predicted class in 2 of 15 held-out runs. All runs remain in the reported averages. Debugging cannot legitimately guarantee class diversity by changing test predictions.
2. **A DINO advantage has not been demonstrated.** Mean trial macro-F1 is 33.20% for fine-tuned DINO and 33.48% for the supervised transformer. The paired difference is -0.28 percentage points, with a participant-bootstrap 95% interval of [-1.98, +1.66]. Mean DINO accuracy is 38.57%; the training-majority baseline achieves 43.72% accuracy but much worse macro-F1. Accuracy alone conceals class imbalance.
3. **The full proposed research has not been empirically completed.** The repeated study is EEG-only classification. It does not validate joint EEG-ECG representations, one-clean/one-noisy modality recovery, or CMRS on a completed joint-model experiment.
4. **CMRS is a proposed measure, not proof of robustness.** A weak or constant predictor can degrade very little. Report clean performance, noise curves, calibration, collapsed runs and unimodal controls alongside it. The supplied artifacts are synthetic approximations.
5. **There is no established SOTA ranking.** Published binary-label results cannot be directly ranked against this three-class, trial-level protocol. A matched implementation under the same splits and labels is still required. Novelty claims require a documented literature review.
6. **Attention is not a causal explanation.** Attention, integrated gradients and removal probes describe model behavior. They do not establish physiological importance or causality. Existing explanation images belong to the particular saved checkpoint used to produce them.
7. **Validation remains internal.** DREAMER participants and stimuli form a small dataset, earlier pilot test exposure exists, and the bootstrap intervals are conditional on the registered training/evaluation procedure. External confirmation remains outstanding.

## Validation and execution

The 38 regression/integration tests passed. Notebook schema, code syntax and embedded definitions passed validation. A separate synthetic one-fold run exercised the audited repeated-study driver, source snapshots, checkpoint exports and artifact verification; it was not a new biosignal result. See `RoboDINO_Bio/research_reports/code_audit/new_driver_smoke.json`.

The tests include actual frozen-teacher fine-tuning, matched classifier initialization, every generic model family, corruption pairing, calibration, trial aggregation, participant bootstrap identities, checkpoint-change detection and notebook fallback/seed behavior. They do not establish statistical superiority or exhaustively test every notebook training configuration.

Verify the preserved v2 registration without regenerating predictions:

```powershell
.\.venv\Scripts\python.exe evaluate_research_grade.py --run-name research_grade_v2 --source-dir RoboDINO_Bio/results/research_grade_v2/frozen_sources --verify-only
```

The verifier explicitly reports that legacy v2 has no pre-existing per-run artifact manifests. Do not add present-day hashes and describe them as pre-evaluation evidence.

Future repeated-study runs default to `research_grade_v3_audited`, use a new `eeg_canonical_v3` cache, and preserve the completed v2 directory. The new version has not been trained on DREAMER in this audit. For a later v3 replay after code changes, execute that run's archived evaluator entrypoint with its `--source-dir`; the evaluator itself is now registered.
