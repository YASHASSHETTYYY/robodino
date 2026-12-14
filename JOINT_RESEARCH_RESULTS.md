# Completed joint DREAMER research

The joint EEG–ECG implementation and internal evaluation are complete. The primary experiment did not establish DINO robustness superiority or state-of-the-art performance.

The study used all 414 DREAMER trials, five subject-disjoint folds, three seeds and four training-label budgets. It evaluated seven neural variants, nine classical controls and a majority baseline over 181 conditions per trial. All empirical inputs originate from the local DREAMER.mat file. Synthetic data are used for software tests and injected disturbances.

| Full-label result | Accuracy | Macro-F1 | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: |
| Joint cross-modal DINO | 35.35% | 35.17% | 36.26% | 68.10% |
| Joint supervised transformer | 37.20% | 37.02% | 37.95% | 68.96% |
| EEG-only SVM | 41.06% | 40.90% | 41.53% | 70.44% |

Cross-modal DINO had no single-class collapses in 15 full-label runs. Its CMRS was −0.28 percentage points, with a participant-bootstrap 95% interval of [−2.97, 2.50]. The primary robustness criterion was not met. Calibration, noise curves, all classes and all budgets are reported.

A separately labeled exploratory quality-gated SVM ensemble improved noisy balanced accuracy against affected unimodal SVMs by 3.92 points [1.11, 6.57]. Its CMRS interval included zero and it does not use DINO. The follow-up cannot establish the proposed DINO contribution.

The new transformer uses spectral window features and an unlabeled resting baseline from each participant. This differs from the older raw-waveform study and assumes a baseline is available during deployment. Noise is synthetic and external validation remains incomplete.

All 45 software tests passed. Independent checks verified 414 raw labels, 420 selected encoder updates, 960 calibration fits, 1,428 metric rows, paired modality invariance and scalar CMRS reproduction.

- [Manuscript draft](RoboDINO_Bio/results/joint_dreamer_v1/MANUSCRIPT.md)
- [Four-page results PDF](RoboDINO_Bio/results/joint_dreamer_v1/RoboDINO_Bio_results.pdf)
- [Clean metrics and intervals](RoboDINO_Bio/results/joint_dreamer_v1/analysis/clean.csv)
- [Class-wise metrics](RoboDINO_Bio/results/joint_dreamer_v1/analysis/classwise.csv)
- [Robustness comparisons](RoboDINO_Bio/results/joint_dreamer_v1/analysis/robustness.csv)
- [Independent verification](RoboDINO_Bio/results/joint_dreamer_v1/analysis/checks.json)
- [Published-method comparison](RoboDINO_Bio/results/joint_dreamer_v1/SOTA_COMPARISON.md)

The manuscript and artifacts are ready for scientific review. The evidence does not support a publication claim of SOTA or proven cross-modal DINO robustness. Author details, data permissions and journal-specific submission requirements still need review.
