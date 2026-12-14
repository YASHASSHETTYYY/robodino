# Actual EEG pilot: ViT versus DINO-initialized ViT

**Audit correction:** the old DINO encoder remained frozen because of a fine-tuning bug. These historical numbers describe classifier-head training on frozen features, not end-to-end DINO fine-tuning. See [RESEARCH_REPAIR_REPORT.md](RESEARCH_REPAIR_REPORT.md) for the fix and separate repeated evaluation.

These are **new, real DREAMER results**, from the saved local model checkpoints. They are separate from the earlier six-layer Kaggle experiment. The compact pilot used a two-block, 32-dimensional EEG transformer with two attention heads and 21,219 classifier parameters.

See [EEG_SOTA_COMPARISON.md](EEG_SOTA_COMPARISON.md) for the published-method comparison and both exact confusion matrices.

## Performance

| Training recipe | Accuracy | Macro-F1 | Macro sensitivity | Macro specificity |
| --- | --- | --- | --- | --- |
| ViT from scratch | 39.86% | 35.33% | 35.97% | 67.96% |
| DINO-initialized ViT | 46.61% | 21.19% | 33.33% | 66.67% |

**DINO predicted high arousal for every test window.** Its higher accuracy reflects the high-class frequency, not successful three-class recognition. Its balanced accuracy/macro sensitivity is exactly 33.33%, and low/mid recall is zero. The scratch model has better macro-F1 and sensitivity but still weak performance. This experiment does not establish a benefit from DINO or a state-of-the-art result.

![Measured metrics](RoboDINO_Bio/results/eeg_explainability_pilot/metrics_comparison.png)

## Class-wise accuracy (recall)

| True class | Test windows | Scratch ViT recall | DINO recall |
| --- | --- | --- | --- |
| low | 2433 | 16.73% | 0.00% |
| mid | 2487 | 35.95% | 0.00% |
| high | 4295 | 55.23% | 100.00% |

The DINO confusion matrix has true classes as rows and predictions as columns:

| True / predicted | Low | Mid | High |
|---|---:|---:|---:|
| Low | 0 | 0 | 2,433 |
| Mid | 0 | 0 | 2,487 |
| High | 0 | 0 | 4,295 |

![DINO confusion matrix](RoboDINO_Bio/results/eeg_explainability_pilot/eeg_dino_finetuned/confusion.png)

## Actual attention and importance visualizations

The following example is the first true-low test window, from held-out subject 1 (zero-based), window ID 1843. It was selected without requiring a correct prediction. DINO predicts high for it; the scratch ViT predicts mid. These figures therefore also help investigate model errors.

![Trained DINO attention and rollout](RoboDINO_Bio/results/eeg_explainability_pilot/eeg_dino_finetuned/explain_true_0/attention_and_rollout.png)

The DINO attention is close to uniform over channel/time patches. A bright region in this nearly uniform map is not evidence of a decisive physiological feature. Attention maps describe token mixing; they do not directly explain the class decision.

![Scratch-model signed attribution](RoboDINO_Bio/results/eeg_explainability_pilot/eeg_vit_scratch/explain_true_0/integrated_gradients_channel_time.png)

Signed integrated gradients explain the fixed predicted-class logit relative to the normalized mean baseline. Positive and negative regions have different effects; magnitude alone does not say whether a feature supports a correct class. The numerical completeness checks converged for all six saved classifier examples, with relative residual below 0.1% after refinement.

![Scratch-model channel and band removal](RoboDINO_Bio/results/eeg_explainability_pilot/eeg_vit_scratch/explain_true_0/channel_and_frequency_removal.png)

For this example, replacing F8 with its normalized training mean lowers the scratch model's **wrong mid-class probability by 39.22 percentage points**. That supports the claim that F8 influences this particular wrong prediction under this replacement test. It does not prove that F8 causes arousal or is generally the most informative electrode. Removing a band can increase the target probability; a negative removal score is an opposing influence, not absence of influence.

Each trained model has corresponding head-wise and layer-wise attention, rollout, signed attribution, channel replacement, and band removal files for the first example of every true class. Teacher attention before supervised fine-tuning is saved separately. These three examples per model are local illustrations, not global feature rankings.

## Protocol and limits

- Dataset: DREAMER; three-class arousal (ratings 1?2 / 3 / 4?5).
- Windows: 4 seconds, 2-second stride; 14-channel EEG at 128 Hz.
- Fixed preprocessing: remove trial mean, 0.5?45 Hz bandpass, 50 Hz notch; normalize with training-subject statistics only.
- Split: 14 training, 4 validation, 5 test subjects; 25,802 / 7,372 / 9,215 windows.
- Test subjects, zero-based: [1, 8, 10, 16, 22]. Exact IDs are saved in `study_config.json`.
- Five SSL epochs on training subjects only; eight supervised epochs for each classifier. All labeled training windows were available.
- Both models share architecture, data, labels, batch order, and head learning rate. The configured backbone learning rate is 0.001 from scratch and 0.0002 for pretrained fine-tuning. This compares two recipes, not initialization alone.
- Checkpoints are selected using clean validation macro-F1. Calibration temperature is fitted on clean validation logits; test labels are not used for selection or calibration.
- Window counts match the historical fold sizes, but regenerated subject assignments/class counts differ from the archived run. Do not compare the new numbers to old Kaggle numbers as if only the architecture had changed.
- One fold and one seed, with overlapping windows. The 400-repeat bootstrap resamples subjects; intervals are conditional on the trained model, not uncertainty across independent training runs.

| Model | Accuracy, 95% CI | Macro-F1, 95% CI |
| --- | --- | --- |
| eeg_vit_scratch | 32.78?46.92% | 27.96?41.01% |
| eeg_dino_finetuned | 32.18?60.74% | 16.23?25.19% |

A scratch-model temperature near the permitted upper bound indicates substantial validation overconfidence; it should not be described as fully solved calibration. Neither attractive maps nor post-hoc calibration rescues the DINO model's failure to distinguish the three classes.

## Saved files and study guide

The [study guide](DINO_EEG_STUDY_GUIDE.md) explains transformers, DINO training, exact layer shapes, attribution interpretation, and papers to read. The numerical table is [metrics_comparison.csv](RoboDINO_Bio/results/eeg_explainability_pilot/metrics_comparison.csv). Both checkpoints, full test predictions, class-wise CSVs, normalization, subject IDs, dataset checksum, and explanation arrays are saved under `RoboDINO_Bio/results/eeg_explainability_pilot/`.
