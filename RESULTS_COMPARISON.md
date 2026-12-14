# DREAMER: recorded results and state-of-the-art context

**Training repair:** [RESEARCH_REPAIR_REPORT.md](RESEARCH_REPAIR_REPORT.md) contains the corrected encoder training and completed repeated evaluation. The old compact DINO pilot had an accidentally frozen encoder. Archived Kaggle predictions are now present; exact class-wise exports are available under `RoboDINO_Bio/results/classwise_arousal_fold0/`.

**New local EEG experiment:** real predictions, exact class-wise metrics, and attention/attribution figures are now available in [EEG_PILOT_RESULTS.md](EEG_PILOT_RESULTS.md). It uses a smaller model and a regenerated subject split. The tables below preserve the historical Kaggle results and should not be pooled with that pilot.

The notebook's executed task is **arousal**, with three fixed classes: low = ratings 1–2, mid = 3, high = 4–5. Although an early configuration cell says valence, the preprocessing cell changes the target to arousal before training.

The recorded experiment uses fold 0 of a five-fold subject partition: 14 training subjects, 4 validation subjects, and 5 test subjects. These results are from **one test fold**, not the average of five trained folds. Inputs are 4-second windows with a 2-second stride. The test set contains 9,215 windows from 90 trials.

## Recorded model results

All values below are percentages transcribed from existing notebook outputs, not a new model run. Balanced accuracy is mean class recall. Tables are descriptive; they do not select a checkpoint using test performance.

| Model | Input | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---:|---:|---:|
| ViT, trained from scratch | EEG | 43.86 | 22.21 | 33.34 |
| DINO initialization | EEG | 39.47 | 31.59 | 33.78 |
| ViT, trained from scratch | EEG + ECG | 37.02 | 25.84 | 31.67 |
| DINO initialization | EEG + ECG | **42.46** | **34.24** | **35.67** |
| DINO with modality dropout | EEG + ECG | 33.65 | 27.70 | 28.62 |
| Always predict high (baseline derived from recorded counts) | None | 44.12 | 20.41 | 33.33 |

For EEG + ECG, DINO improves accuracy by 5.44 percentage points and macro-F1 by 8.40 points over the corresponding scratch ViT. Its accuracy remains below the always-high baseline, and its balanced accuracy is only slightly above 33.33%. These outputs do not establish state-of-the-art performance or a statistically significant improvement.

The high class is the most frequent class in training (12,991 of 25,802 windows), so the baseline choice can be made using training labels alone. Its test accuracy is 4,066 / 9,215. This baseline is distinct from the trained model.

The recorded subject-cluster bootstrap intervals are wide because the test fold contains only five subjects:

| Model | Balanced accuracy, 95% CI | Macro-F1, 95% CI |
|---|---:|---:|
| EEG ViT | 32.21–33.95 | 19.58–24.04 |
| EEG DINO | 29.78–40.75 | 25.89–37.80 |
| EEG + ECG ViT | 28.86–35.27 | 19.45–30.12 |
| EEG + ECG DINO | 29.14–41.53 | 25.96–41.46 |
| DINO with modality dropout | 24.56–35.08 | 21.64–34.52 |

The notebook also records experiments with class-balanced sampling and loss:

| Model | Input | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---:|---:|---:|
| Balanced DINO | EEG | 32.40 | 31.73 | 33.44 |
| Balanced ViT | EEG | 27.90 | 24.86 | 34.86 |
| Balanced DINO | ECG | 34.96 | 32.97 | 33.52 |
| Balanced ViT | ECG | 28.91 | 26.56 | 30.95 |

## Comparison with recent published methods

These are references for state-of-the-art context, not a common-protocol leaderboard. Neither paper below matches this notebook's three-class task and single held-out fold. This search does not establish an exhaustive state-of-the-art ranking for three-class arousal.

| Method | Dataset / task | Input | Evaluation | Reported accuracy | Comparable directly? |
|---|---|---|---|---:|---|
| This notebook: DINO | DREAMER, 3-class arousal | EEG + ECG | One subject-disjoint test fold | 42.46% | Reference experiment |
| BRAD-Net (2026) | DREAMER, binary arousal | EEG | Leave-one-subject-out | 72.80% | No: different labels, inputs, and folds |
| EmoDLNet (2026) | DREAMER, binary arousal | EEG | 23-fold leave-one-subject-out | 89.4% headline | No: different labels, inputs, windows, and folds |

[BRAD-Net, Table 5 and Sections 3.1–3.2](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1810609/full) reports binary labels at a rating threshold of 3 and 72.80% arousal accuracy under LOSO. Its much higher subject-dependent scores use a different evaluation setting.

[EmoDLNet, abstract and Results](https://link.springer.com/article/10.1007/s12559-026-10585-8) reports 89.4% headline binary arousal accuracy, with ratings below 3 as low and ratings of 3 or above as high. It uses 1-second EEG windows. The Results section separately gives 87.5% mean per-fold arousal accuracy; these two reported numbers should not be conflated. The paper reports class recalls of 59% for low and 97% for high arousal. Those are that paper's binary results, not this notebook's class-wise results.

A defensible direct comparison requires training the reference methods with the same three labels, preprocessing, subject partitions, validation selection, and evaluation unit. Report all held-out folds and uncertainty over subjects before making a superiority claim.

## Class-wise accuracy and confusion matrices

**Exact historical Kaggle class-wise metrics cannot be recovered from its aggregate outputs.** At the time of the earlier comparison, the workspace contained the notebook and DREAMER.mat without the Kaggle prediction arrays or checkpoints. The aggregate scores and true/predicted class totals do not uniquely determine a confusion matrix. The new CPU pilot now has its own predictions and checkpoints, with exact class-wise results in the linked report above.

| True arousal class | Test windows | DINO EEG + ECG class accuracy |
|---|---:|---|
| Low | 1,807 | Requires saved predictions |
| Mid | 3,342 | Requires saved predictions |
| High | 4,066 | Requires saved predictions |

The added final notebook cells calculate exact class accuracy as **recall = correct predictions for a class / all true samples of that class**. They export precision, recall, F1, specificity, support, and both raw-count and row-percentage confusion matrices. Matrix rows are true classes; columns are predicted classes. Missing true classes have undefined recall, displayed as N/A, rather than a fabricated zero accuracy.

The cells can use existing `bal_records` / `rem_rows` in a live kernel, or saved `preds_fold0_*.npz` files. Future training runs now save predictions and task metadata for every model family. A restarted kernel cannot recover unsaved predictions from old aggregate outputs.

Run the final evaluation cells after training, or use:

```powershell
python classwise_evaluation.py --results-dir RoboDINO_Bio/results --target arousal --fold 0
```

The standalone evaluator needs NumPy and Matplotlib. Generated reports, CSVs, PNGs, and PDFs are saved under `RoboDINO_Bio/results/classwise_arousal_fold0/` inside this workspace. The notebook's input and project paths now default to its working folder; set `WORKSPACE_ROOT` to this folder if launching its kernel elsewhere. Existing saved notebook outputs retain the paths of the earlier Kaggle run.
