# DINO training repair and research evaluation

Completed joint study update. See [JOINT_RESEARCH_RESULTS.md](JOINT_RESEARCH_RESULTS.md) for the full internal EEG?ECG evaluation. Its primary robustness result was negative. The earlier EEG-only results below remain historical records.


Post-study audit: [RESEARCH_CODE_AUDIT.md](RESEARCH_CODE_AUDIT.md) records additional notebook, comparison-initialization and reproducibility defects repaired after the frozen v2 study. Its measured scores are unchanged. Future commands default to a separate `research_grade_v3_audited` experiment; verification of v2 uses its archived sources.

## Confirmed defect

The compact pilot's DINO teacher was exported with `requires_grad=False`. The downstream training function added its parameters to an optimizer but never re-enabled gradients. Optimizer membership does not enable gradients. Thus the old run trained a classifier on frozen DINO features; it did **not** perform the encoder fine-tuning claimed by its label.

This defect was in the new research/pilot helper, not evidence that the original six-layer Kaggle experiments used frozen encoders. Those classifiers construct new trainable backbones and load teacher state dictionaries.

A direct checkpoint comparison confirmed that **36 of 36 backbone tensors were exactly unchanged** in the faulty pilot (update L2 norm = 0). In the first corrected registered DINO run, the selected encoder update L2 norm was **1.4342**. This audit uses weights only, not test predictions.

The earlier pilot's numerical predictions remain a valid record of that faulty recipe. Its all-high predictions must not be interpreted as a valid test of end-to-end DINO fine-tuning.

## Implemented repairs

- Fine-tuning explicitly re-enables all backbone gradients. It records the selected checkpoint's change from its starting encoder weights and fails if the encoder never changed.
- A regression test supplies an actual frozen teacher and verifies that the returned fine-tuned encoder is trainable and has different weights.
- Class weights are fitted from labeled training data only. Inverse-frequency sampling and inverse-frequency loss cannot be combined accidentally.
- Scratch and DINO classifiers use identical optimizer rates, class balancing, classifier initialization seed, batch order, and head warmup. Warmup checkpoints cannot be selected as if they had fine-tuned the encoder.
- Validation selects checkpoints using trial macro-F1. A subject/trial identity is required so trials with the same index in different subjects cannot merge.
- DINO pretraining includes aligned local views, first-epoch prototype freezing, and teacher diversity diagnostics. These are documented recipe changes, not a claim that any particular setting guarantees useful features.
- Invalid or collapsed predictions are exposed in the results; scores are never repaired by forcing quotas of predicted classes or adjusting against test labels.

The core pipeline, explanation tests, and regression suite passed 22 tests. Four additional evaluator tests check participant pairing, exact subject-fold coverage, prediction identity, and refusal to evaluate the outer test before all training completes.

## Frozen evaluation protocol

The completed study is stored under `RoboDINO_Bio/results/research_grade_v2/`. To check its registered provenance without regenerating results:

```powershell
.\.venv\Scripts\python.exe evaluate_research_grade.py --run-name research_grade_v2 --source-dir RoboDINO_Bio/results/research_grade_v2/frozen_sources --verify-only
```

The protocol registers five fixed subject-disjoint folds and three training seeds: 15 seed/fold runs. Within each fold, the training, validation, and test subjects are disjoint. It uses the archived subject IDs instead of regenerating folds according to the installed scikit-learn version.

The primary evaluation unit is a **subject/trial**, because DREAMER assigns one arousal rating to an entire film trial. Eight evenly spaced windows are selected per trial without consulting labels. This gives each trial the same exposure and avoids treating thousands of overlapping windows as independent labels. Window-level neural metrics are retained as secondary diagnostics.

The architecture remains a compact two-block EEG transformer with 32-dimensional embeddings and two heads. The fixed compute budget is 12 self-supervised epochs, 16 supervised epochs, and two head-warmup epochs. These bounded experiments evaluate a particular compact recipe; they do not establish that optimization is converged or that the configuration is optimal.

All model choices use training/validation data. Scalar calibration temperatures are fitted on validation trial logits. Outer-test predictions are generated only after every registered training run completes. A source/configuration fingerprint prevents silent changes to a resumed experiment; source snapshots and dependency versions are saved with the study.

Six methods are reported:

1. Supervised ViT from scratch.
2. DINO-initialized ViT with real encoder fine-tuning.
3. Frozen DINO features with a balanced, standardized linear probe.
4. Random encoder features with the same linear-probe procedure.
5. Engineered EEG statistics/band powers with balanced logistic regression.
6. A majority-class baseline whose class is chosen from training trials.

The probes use a registered regularization grid, selected on validation trial macro-F1. The random-feature control is essential: good performance from an untrained encoder would weaken an attribution of improvements to self-supervised learning.

## Reporting rules and limits

Each subject/trial appears in an outer test exactly once per seed. Results report the metric mean and variation across the three seeds, plus participant-clustered 95% bootstrap intervals. Repeated seeds are kept paired and are not counted as additional independent participants. The DINO-versus-scratch contrast uses paired subject resampling.

Every fold and seed is retained, including weak or collapsed runs. Class-wise recall, precision, F1, specificity, calibrated ECE/Brier/NLL, confusion matrices, and encoder-update audits are exported. Average confusion matrices represent mean counts per seed, not a fictitious larger sample of independent trials.

The original pilot and historical Kaggle results are not pooled with this study: their subject assignments, training recipes, and evaluation exposure differ.

This is **internal research evaluation**, not external confirmation or a state-of-the-art claim. Earlier pilots have already exposed parts of DREAMER to the development process. Independent data and further validation would be needed to establish generalization beyond this dataset. Correcting a training bug does not guarantee a superior model, and any remaining failures must remain visible.

## Results

All **15 registered seed/fold runs** completed training before outer-test evaluation. Every selected supervised/DINO checkpoint passed the encoder-update audit. The unique evaluation data contain **23 participants and 414 trials**, evaluated once per seed; three seeds are not 1,242 independent trials.

| Method | Accuracy | Macro-F1 [95% CI] | Macro sensitivity | Macro specificity | Collapsed test runs |
| --- | --- | --- | --- | --- | --- |
| Supervised ViT | 37.04% | 33.48% [29.89, 36.28] | 34.14% | 67.23% | 0/15 |
| DINO + real fine-tuning | 38.57% | 33.20% [29.11, 36.64] | 34.50% | 67.43% | 2/15 |
| DINO + balanced linear probe | 35.27% | 33.86% [30.33, 36.89] | 34.00% | 66.90% | 0/15 |
| Random encoder + same probe | 34.22% | 32.27% [28.92, 35.14] | 32.49% | 66.14% | 0/15 |
| Engineered EEG + logistic regression | 34.54% | 33.74% [28.70, 38.90] | 34.09% | 66.79% | 0/15 |
| Training-majority baseline | 43.72% | 20.28% [18.33, 21.93] | 33.33% | 66.67% | 15/15 |

The table averages per-seed out-of-fold metrics, not whichever seed performed best. Macro sensitivity is balanced accuracy. Intervals resample participants and keep seed/model observations paired.

The pooled out-of-fold DINO predictions are no longer a single class in any of the registered seeds. Single-class prediction still occurs in 2/15 individual outer-test runs and is not hidden.

The primary paired DINO-minus-supervised macro-F1 difference is **-0.28 percentage points**, with participant-clustered 95% interval **[-1.98, +1.66]**. The paired interval includes zero. This study does not establish a macro-F1 advantage from DINO.

![Repeated subject-CV metrics](RoboDINO_Bio/results/research_grade_v2/primary_metrics.png)

### Class-wise recall

| True class | Unique trial support per seed | Supervised ViT recall | DINO fine-tuning recall |
| --- | --- | --- | --- |
| low | 114 | 30.70% | 27.78% |
| mid | 119 | 18.49% | 14.57% |
| high | 181 | 53.22% | 61.14% |

Class support is the number of unique subject/trials, not the number of overlapping windows. The full CSV includes precision, F1, specificity and seed variation.

### DINO confusion matrix

| True / predicted | Low | Mid | High |
| --- | --- | --- | --- |
| low | 31.7 | 18.3 | 64.0 |
| mid | 33.3 | 17.3 | 68.3 |
| high | 43.3 | 27.0 | 110.7 |

These are **mean counts per seed**, so fractional cells are expected. They sum to 414 trials, not a pool of repeated seed copies. Rows are true classes; columns are predicted classes.

![Class-wise comparison of all registered methods](RoboDINO_Bio/results/research_grade_v2/oof_confusion_comparison.png)

### What is fixed, and what is not established

The frozen-teacher fine-tuning bug is fixed and regression-tested. Encoder gradients and actual weight changes are audited. Class balancing, matched optimization, group separation, prospective validation selection, complete seed/fold reporting, and participant-level uncertainty are implemented.

This does not establish useful generalization, clinical validity, or state-of-the-art performance. Research quality requires reporting the weak results and any collapsed folds, not just obtaining predictions in every class. These compact, fixed-budget EEG experiments also do not validate the full joint EEG-ECG robustness contribution. The original one-fold window-level pilot cannot be used as a paired before/after numerical comparison with this trial-level repeated evaluation.

### Reproducibility files

- [Primary metrics](RoboDINO_Bio/results/research_grade_v2/primary_summary.csv)
- [Class-wise metrics](RoboDINO_Bio/results/research_grade_v2/classwise_summary.csv)
- [Every outer fold and seed](RoboDINO_Bio/results/research_grade_v2/outer_fold_metrics.csv)
- [Paired DINO-versus-supervised contrast](RoboDINO_Bio/results/research_grade_v2/paired_dino_vs_scratch.csv)
- [Encoder-update audits](RoboDINO_Bio/results/research_grade_v2/encoder_update_audits.csv)
- Frozen protocol, source snapshots, dependency versions, normalization, selected checkpoints, validation searches, calibration, and identified out-of-fold predictions are saved beside these files.
