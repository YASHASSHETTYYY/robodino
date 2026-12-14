# EEG pilot versus recent published DREAMER methods

**Audit correction:** the pilot DINO encoder was accidentally frozen. These tables preserve that historical run; they are not a sound end-to-end fine-tuning comparison. See [RESEARCH_REPAIR_REPORT.md](RESEARCH_REPAIR_REPORT.md) for the corrected pipeline.

The current DINO pilot is not demonstrated to be state of the art. It predicts high arousal for all 9,215 held-out windows, matching an always-high classifier on this test set. The scratch ViT has better macro-F1 and balanced accuracy.

## Measured results on identical test windows

| Method | Accuracy | Macro-F1 | Macro sensitivity | Macro specificity |
|---|---:|---:|---:|---:|
| Scratch EEG ViT | 39.86% | 35.33% | 35.97% | 67.96% |
| DINO-initialized EEG ViT | 46.61% | 21.19% | 33.33% | 66.67% |

Both are compact two-block models with 32-dimensional embeddings, one training seed, and one subject-disjoint test fold. These are distinct from the older six-layer Kaggle results. They share test samples and labels; the backbone learning rates differ between the scratch and pretrained training recipes.

## Published state-of-the-art context

| Method | DREAMER task | Evaluation | Reported accuracy | Directly comparable? |
|---|---|---|---:|---|
| Our DINO pilot | Three-class arousal | One subject-disjoint fold | 46.61% | Reference experiment |
| BRAD-Net (2026) | Binary arousal | Leave-one-subject-out | 72.80% | No: two classes and different folds/preprocessing |
| EmoDLNet (2026) | Binary arousal | 23-fold leave-one-subject-out | 89.4% headline | No: two classes, different windows and folds |

[BRAD-Net, Table 5](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1810609/full) reports 72.80% arousal accuracy in its subject-independent DREAMER experiment. Its label definition is binary at a rating threshold of 3.

[EmoDLNet, abstract and Results](https://link.springer.com/article/10.1007/s12559-026-10585-8) reports 89.4% headline binary arousal accuracy; its Results section separately states 87.5% mean per-fold accuracy. That reporting distinction should be retained. It uses 1-second EEG windows and combines ratings 3-5 into the high class, whereas our task keeps rating 3 as a separate mid class.

These are selected published references, not an exhaustive or common-protocol leaderboard. They were not retrained locally. A fair direct comparison requires the same class definitions, preprocessing, windowing, subject splits, label budgets, and evaluation unit. A numerical accuracy gap across these different tasks does not establish the size of a model improvement.

## Class-wise accuracy is recall

Recall = correct predictions for a true class / all test samples of that class.

| True class | Support | Scratch ViT recall | DINO recall |
|---|---:|---:|---:|
| Low | 2,433 | 16.73% | 0.00% |
| Mid | 2,487 | 35.95% | 0.00% |
| High | 4,295 | 55.23% | 100.00% |

## Exact confusion matrices

Rows are true classes; columns are predicted classes. Counts were recomputed from the saved prediction files, and identical window IDs, labels, and subject identities were verified for both models.

**Scratch ViT**

| True / predicted | Low | Mid | High |
|---|---:|---:|---:|
| Low | 407 | 678 | 1,348 |
| Mid | 402 | 894 | 1,191 |
| High | 656 | 1,267 | 2,372 |

**DINO-initialized ViT**

| True / predicted | Low | Mid | High |
|---|---:|---:|---:|
| Low | 0 | 0 | 2,433 |
| Mid | 0 | 0 | 2,487 |
| High | 0 | 0 | 4,295 |

![Counts and row-normalized confusion matrices](RoboDINO_Bio/results/eeg_explainability_pilot/confusion_comparison.png)

The high-class result is achieved by always predicting high; zero low/mid recall makes the limitation explicit. Specificity is macro one-versus-rest specificity, and macro sensitivity equals balanced accuracy. Neither overall accuracy nor specificity alone supports a claim of useful three-class discrimination.

The [class-wise CSV](RoboDINO_Bio/results/eeg_explainability_pilot/classwise_comparison.csv) includes precision, recall, F1, specificity, support, and predicted counts. The [full pilot report](EEG_PILOT_RESULTS.md) includes the training protocol and subject-cluster confidence intervals.
