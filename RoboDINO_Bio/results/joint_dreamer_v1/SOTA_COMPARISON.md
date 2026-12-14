# Published-method comparison

The local EEG SVM led the matched main comparison with 40.90% macro-F1. Joint cross-modal DINO achieved 35.17%. These values use three-class arousal, trial-level predictions and unseen participants. No global SOTA claim is supported.

| Source | Reported result or local measurement | Protocol distinction |
| --- | --- | --- |
| Local joint cross-modal DINO | 35.35% accuracy, 35.17% macro-F1 | Five fixed subject-disjoint folds, three seeds, three classes, trial unit |
| Local EEG SVM | 41.06% accuracy, 40.90% macro-F1 | Same trial labels, participant splits and spectral preprocessing |
| Local EEGNet-8,2 adaptation | 35.59% accuracy, 30.97% macro-F1 | Same participants and labels, raw EEG, limited ten-epoch training, supplementary comparison |
| Local fixed-kernel GP EEG control | 40.34% accuracy, 28.12% macro-F1 | Same participants and labels, fixed RBF kernel, supplementary comparison |
| Piho 2019, Table 4.12 | 71.95% arousal accuracy for three-class DREAMER GP | Section 4.3 describes random 80/20 pooled-data splits repeated 500 times. Participant separation is not established by that description |
| BRAD-Net, Table 5 | 72.80% arousal accuracy | Binary task and different preprocessing/evaluation |
| EmoDLNet | 89.4% headline arousal accuracy, 87.5% mean per-fold result in Results section | Binary task, one-second windows, different threshold and evaluation unit |

Local supplementary EEGNet and GP models are bounded adaptations. They do not reproduce optimized paper configurations. Their paired differences are in matched_references/summary.csv. Primary comparisons and every classical control are in analysis/clean.csv and paired_clean.csv. Comparisons added after the primary result are explicitly supplementary.

Sources checked during this work include the [Piho thesis](https://wrap.warwick.ac.uk/id/eprint/151076/1/WRAP_Theses_Piho_2019.pdf), [public EEGNet implementation](https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py), [BRAD-Net](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1810609/full), and [EmoDLNet](https://link.springer.com/article/10.1007/s12559-026-10585-8).

The earlier EEG_SOTA_COMPARISON.md preserves the older pilot and its defect disclosure. Its scores are not the results of this completed joint study. A systematic literature review, optimized matched implementations and external data remain necessary for a global superiority claim.
