# RoboDINO-Bio joint EEG–ECG study

This completed internal DREAMER study evaluates cross-modal self-distillation, unimodal controls, calibration and paired synthetic interference. The registered primary experiment did not demonstrate improved robustness or state-of-the-art classification. All reported runs, including weak results, are retained.

## Abstract

Joint physiological representations may help recognition when one sensor is contaminated. We evaluated a compact DINO-style framework on 414 synchronized EEG–ECG film trials from 23 DREAMER participants. Five fixed subject-disjoint folds and three seeds produced 15 training/evaluation runs, with four nested training-label budgets. A shared prototype head distilled teacher distributions across EEG and ECG, while joint features used bidirectional cross-attention. Seven neural variants, nine classical controls and a training-majority baseline were evaluated under 181 clean or corrupted conditions. Five synthetic interference types were injected independently into EEG, ECG or both, with four nonzero severities and three paired realizations. Clean-validation temperatures were held fixed throughout testing. With all training labels, joint cross-modal DINO achieved 35.35% accuracy and 35.17% macro-F1, with no single-class collapse in its 15 selected models. An EEG-only SVM achieved 40.90% macro-F1. The primary clean-adjusted Cross-Modal Robustness Score was −0.28 percentage points, with a participant-bootstrap 95% interval of [−2.97, 2.50]. The experiment therefore does not establish a robustness advantage for cross-modal DINO. A subsequent exploratory quality-gated SVM ensemble improved noisy balanced accuracy over affected single-sensor SVMs by 3.92 points [1.11, 6.57], while its CMRS interval continued to include zero. These results provide a reproducible internal benchmark and expose the distinction between calibrated probabilities, low degradation and useful discrimination.

## Data and preprocessing

The sole empirical dataset is the local DREAMER.mat file. The original dataset records self-reported affect, including arousal ratings, using EEG and ECG [1]. We verified synchronized stimulus durations for all 414 subject/trial pairs. The task is three-class arousal, with ratings 1–2 mapped to low, rating 3 to mid and ratings 4–5 to high. Counts are 114, 119 and 181 trials. These labels do not establish clinical stress.

For every recording we applied a fourth-order 0.5–45 Hz Butterworth filter using forward/backward filtering. We retained the final 60 seconds and divided them into ten nonoverlapping six-second windows. Equal duration prevents total film length from acting as a trial identifier. Film content still recurs across participants. This experiment measures generalization to people viewing known stimuli and does not establish generalization to new films.

The implementation uses window spectral features as transformer tokens. It is a different representation and evaluation recipe from the earlier raw-waveform EEG pilot and v2 study. Their numerical results must not be pooled.

EEG log spectral powers cover 0.5–4, 4–8, 8–13, 13–20, 20–30, 30–45 and 45–63 Hz, with log variance per channel. ECG powers cover 0.5–2, 2–5, 5–10, 10–20, 20–40 and 40–63 Hz, with log variance and two autocorrelation summaries per channel. The resulting window dimensions are 112 EEG features and 18 ECG features. The high-frequency band can detect residual line interference injected after filtering. It has little clean signal after the low-pass filter.

We subtract the mean feature vector from the corresponding resting baseline recording, then standardize using stimulus features from training participants only and clip standardized features to [−5, 5]. Baseline subtraction uses an unlabeled resting recording from each test participant. This is a deployment assumption that requires an available resting baseline. It is not a claim of generalization without participant calibration. Six-second ECG autocorrelation provides a periodicity proxy and is not a validated long-term HRV estimate.

## Model and training

Each modality has a learned linear projection, learned temporal positions, one two-head transformer block, a 48-unit feed-forward layer and a 24-dimensional output. Bidirectional cross-attention operates between modality token streams, followed by a joint projection. A shared 128-prototype head provides a common distillation output space. The teacher follows an exponential moving average of the student and receives no gradients. This is an adaptation of DINO [2].

The pretraining objective is joint same-modality teacher–student cross-entropy plus a weighted EEG-to-ECG and ECG-to-EEG distillation term across different views. Two global views and one aligned local view are used. The local view includes five consecutive windows. No labeled test or validation examples enter pretraining. The zero-cross-loss joint control computes diagnostic cross-entropy but multiplies it by zero in the objective. A direct regression test verifies both loss composition and the resulting gradient difference.

Pretraining runs for 16 epochs with AdamW at learning rate 0.001. The teacher momentum increases from 0.94 toward 0.999. Teacher temperature is 0.04, student temperature 0.1 and the prototypes are frozen for the first epoch. Supervised fine-tuning runs for 24 epochs with AdamW at 0.002, weight decay 0.03, inverse-frequency training weights and label smoothing 0.05. Joint supervised variants share stochastic modality dropout, removing EEG or ECG separately with probability 0.1. All matched neural families use the same initial head seed and supervised batch sequence. Scratch models share their initial backbone with the corresponding pretraining branch. Validation trial macro-F1 selects the checkpoint.

The EEG classifier has 8,595 parameters, ECG 6,339 and joint classifier 20,931. Capacity differs across modalities, which limits causal attribution of any fusion improvement. All selected encoders changed during fine-tuning.

Seven neural variants comprise scratch and DINO for EEG, ECG and joint inputs, plus joint DINO with cross-modal loss. Classical logistic regression, RBF SVM and random forest use each of the three modality choices, giving nine controls. Classical inputs summarize each trial by feature means and standard deviations. Scalers fit training examples only. These classical settings are fixed controls with no extensive hyperparameter optimization.

Four label budgets request 10%, 25%, 50% and 100% of training trials. Selection is nested and stratified within training labels. Ceil rounding gives actual small-budget fractions of approximately 10.68–10.71%, 25.40–25.64% and 50.40–50.43%. Validation labels are additional annotation cost. The primary analysis uses all training labels. Lower-budget results remain secondary and are reported in full.

## Robustness and reliability

Artifacts approximate transient motion, electrode noise/impulses, 50 Hz interference, 60 Hz interference and 0.1–0.5 Hz baseline wander. Injection occurs after fixed filtering and before spectral extraction, with perturbation RMS set to twice the clean six-second window RMS at severity 1. A given artifact/window/repeat has one fixed realization, scaled by severity. The sensor whose scenario specifies clean remains numerically unchanged. These are synthetic residual sensor disturbances. Claims about real electrode failures require measured corruption data.

The severity grid is 0, 0.25, 0.5, 0.75 and 1. There are three noise repeats. Three scenarios cover EEG alone, ECG alone and both, producing 180 nonzero conditions plus clean. Every model receives identically paired corruptions. Predictions and condition identities are saved.

We report accuracy, macro-F1, macro sensitivity or balanced accuracy, macro one-vs-rest specificity, class-wise precision/recall/F1, NLL, ECE and multiclass Brier score. ECE uses 15 equal-width confidence bins. Brier is the sum of squared class probability errors averaged over trials, with range 0–2. One scalar temperature is fitted on clean validation data for every trained model and label budget. It remains fixed for all noisy tests. Raw and calibrated reliability metrics are exported.

The proposed CMRS v1 is 100 times the integral over severity of the difference between unimodal and joint balanced-accuracy degradation from their respective clean scores. Trapezoidal integration uses the fixed severity grid. The primary score averages the five artifacts and the EEG-only/ECG-only contamination scenarios equally. Simultaneous contamination is a separate stress test. A positive score indicates lower degradation. A constant weak classifier may also have little degradation, so absolute noisy balanced accuracy and the clean opposite-modality control are reported alongside CMRS. The term is proposed for this benchmark. Its novelty has not been established by a systematic review.

## Evaluation and uncertainty

The archived five-fold split assigns each participant to exactly one test fold per seed. Train, validation and test subjects are disjoint within each fold. Seeds are 42, 43 and 44. Training for every registered run finished before the new outer-test prediction stage. This remains internal evaluation because earlier work inspected parts of DREAMER.

Primary estimates average metrics across seeds. Confidence intervals use 5,000 participant bootstrap draws, retaining all trials and paired model/noise/seed predictions for each sampled person. Three seeds are not treated as 69 independent participants. Intervals are conditional on the fixed trained models and splits. They do not refit training in every resample. The joint robustness hypothesis requires both a positive lower CMRS bound and a positive lower bound for absolute noisy balanced-accuracy gain. Neither primary criterion was met.

## Results

All values below use the full training-label budget and average the three seeds. Sensitivity is macro class recall.

| Method | Accuracy % | Macro-F1 % | Sensitivity % | Specificity % |
| --- | ---: | ---: | ---: | ---: |
| EEG supervised transformer | 36.55 | 36.20 | 37.35 | 68.56 |
| EEG DINO | 35.99 | 35.48 | 36.82 | 68.24 |
| ECG supervised transformer | 35.59 | 34.57 | 35.14 | 67.52 |
| ECG DINO | 34.70 | 34.03 | 34.55 | 67.15 |
| Joint supervised transformer | 37.20 | 37.02 | 37.95 | 68.96 |
| Joint DINO | 36.47 | 36.19 | 37.28 | 68.63 |
| Joint cross-modal DINO | 35.35 | 35.17 | 36.26 | 68.10 |
| EEG SVM | 41.06 | 40.90 | 41.53 | 70.44 |
| Joint SVM | 39.37 | 38.83 | 39.16 | 69.49 |
| Joint random forest | 39.29 | 38.22 | 38.23 | 68.72 |
| Training majority | 43.72 | 20.28 | 33.33 | 66.67 |

Joint cross-modal DINO macro-F1 was 35.17% [31.02, 38.68]. Its paired difference from joint supervised macro-F1 was −1.85 points [−4.11, 0.47], and from EEG SVM was −5.72 [−10.11, −1.09]. These intervals are unadjusted exploratory comparisons. The full primary and secondary outputs include every model and budget.

The selected full-label cross-modal classifiers had zero single-class collapses across 15 runs. Mid-class recall was 36.97%, while high-class recall was 30.57%. Low-class recall was 41.23%. This removes the earlier all-high failure for this recipe but leaves weak overall discrimination.

The mean clean cross-modal confusion matrix follows. Counts are averaged over seeds and therefore can be fractional. Each seed has 414 unique trials.

| True / predicted | Low | Mid | High |
| --- | ---: | ---: | ---: |
| Low | 47.00 | 36.67 | 30.33 |
| Mid | 44.00 | 44.00 | 31.00 |
| High | 55.67 | 70.00 | 55.33 |

Cross-modal DINO clean ECE was 0.0554 and Brier 0.6722 after calibration, versus raw values 0.1408 and 0.7126. The majority control had Brier 0.6573, illustrating that calibration and classification performance require separate interpretation.

Under single-sensor contamination, mean cross-modal DINO balanced accuracy was 35.06%, versus 34.79% for the affected unimodal DINO control. The gain of 0.27 points had interval [−2.76, 3.07]. CMRS was −0.28 [−2.97, 2.50]. The pooled gain relative to the clean opposite-modality DINO predictor was −0.62 [−2.36, 1.39]. Cross-modal distillation did not show a reliable advantage over zero-cross-loss joint DINO or joint supervised training.

## Supplementary comparisons and exploratory refinement

After inspecting the primary experiment, we added clean EEGNet-8,2 and Gaussian-process comparisons. These are supplementary comparisons on the same participant splits and labels, rather than prospective primary experiments. The PyTorch EEGNet adaptation follows the public model structure [3], with temporal, depthwise spatial and separable convolutions, dropout 0.5 and norm constraints. It receives filtered raw EEG, uses training-only normalization and averages window probabilities within each trial. Training uses ten epochs and clean validation selection every two epochs. It has different input features and a different optimization budget from the transformer. This is a limited-budget adaptation and does not reproduce an optimized published DREAMER result.

The Gaussian-process classifier uses standardized EEG summaries, a fixed RBF kernel and no kernel optimization. Its clean accuracy was 40.34% with macro-F1 28.12%. EEGNet achieved 35.59% accuracy and 30.97% macro-F1. Joint cross-modal DINO exceeded these controls in macro-F1, with paired differences of 4.20 [0.43, 8.28] and 7.05 [0.87, 12.99] points respectively. These findings do not establish superiority to optimized implementations or a global SOTA.

A quality-aware fusion follow-up estimates sensor quality from feature deviation and variability. A random forest distinguishes clean from synthetically contaminated training-participant signals. No test labels or explicit test condition identifiers enter quality prediction. It combines calibrated EEG, ECG and joint expert probabilities, reducing the weight of experts dependent on a degraded modality. The quality detector is trained with the same synthetic artifact family as the benchmark. Generalization to different noise mechanisms is untested.

The gated DINO ensemble achieved a noisy balanced-accuracy gain of 0.77 points [−2.15, 3.49] over its affected unimodal experts. Gated SVM achieved a gain of 3.92 [1.11, 6.57] points, with CMRS 2.49 [−2.09, 7.17]. Its gain relative to static SVM fusion was 2.33 [−0.44, 5.09]. Thus the exploratory ensemble shows a positive absolute comparison against affected unimodal SVMs, while evidence for improved degradation and a gating-specific benefit remains inconclusive. It uses no DINO representation. This result cannot substantiate the proposed DINO contribution.

## Interpretation

Cross-attention weights were approximately uniform across the ten temporal windows when averaged over held-out participants and seeds. Uniform averages do not imply every individual attention map is uniform. We reproduced all 1,242 clean cross-modal trial predictions from saved checkpoints before attribution. Replacing all EEG tokens with training means reduced the fixed predicted-class calibrated probability by an average 4.89 percentage points. Replacing ECG reduced it by 2.23 points. Per-window replacement and cross-attention arrays are exported. These probes describe sensitivity to input replacement and do not establish physiological causality. Earlier integrated-gradient figures refer to their original checkpoints.

## Published comparisons and limitations

A 2019 thesis reports 71.95% three-class DREAMER arousal accuracy for Gaussian-process classification [4]. Its stated “subject-independent” procedure randomly partitions pooled data 80/20 and repeats the split, which differs from holding out participants in this work. Its number therefore cannot be used as a matched subject-disjoint benchmark. The supplementary fixed-kernel GP here does not reproduce that complete method.

Selected recent DREAMER papers also vary in binary thresholds, window units and participant splits. A published-source review is included in SOTA_COMPARISON.md. A global SOTA claim requires comparable optimized methods, complete protocol review and stronger evidence than this study provides.

The dataset is small, the same films recur across subjects, test-participant baselines are available, budgets and optimization are bounded, noise is simulated, the primary result is negative and the refinement was developed after test exposure. No external dataset or new participant cohort was evaluated. Label-shuffle controls and leave-film-out validation have not been completed. No results here establish clinical utility. Novelty and journal suitability require further expert review.

## Reproducibility and artifact index

The data cache, each training run, predictions, exploratory ensemble and matched-reference package have SHA-256 manifests. Training source files and their dependencies were frozen with the protocol. Later evaluator, statistics, attribution and reporting sources are saved separately. Verification checks raw labels, subject identities, nested budgets, actual encoder updates, validation checkpoint selection, temperature fitting and unaffected modality invariance. Of 36,924 primary metric rows, 1,428 were independently recomputed with scikit-learn and direct probability calculations. The scalar CMRS implementation independently reproduced −0.2783224099 points.

All 45 regression/integration tests passed using a noninteractive Matplotlib backend. Tests establish software behavior within their scope and do not establish scientific superiority.

- protocol.json and trained.json record the design and completed runs.
- predictions/ contains sealed logits, temperatures, labels and subject/trial identities.
- analysis/clean.csv contains point estimates and participant intervals.
- analysis/classwise.csv contains class-wise metrics and mean confusion counts.
- analysis/curves.csv and all_metrics.csv contain severity, artifact and calibration results.
- analysis/robustness.csv contains CMRS and paired absolute comparisons.
- analysis/reliability_bins.npz contains counts and confidence sums for reliability diagrams.
- analysis/attention.npz and attention.csv contain the joint-model visualization data.
- analysis/checks.json, training_checks.csv and label_budgets.csv contain verification evidence.
- exploratory_fusion/ contains the follow-up quality models and results.
- matched_references/ contains saved EEGNet/GP models and paired comparisons.
- figures/ contains vector PDFs and high-resolution PNGs.
- RoboDINO_Bio_results.pdf is a four-page visual results brief.

The complete original DREAMER recording is not redistributed in the package. Author names, institutional affiliations, ethics/data-license statements, journal formatting and external confirmation must be supplied and reviewed before submission. This document is a manuscript draft reporting completed internal experiments. A claim of SOTA or proven DINO robustness is unsupported.

## References

1. Katsigiannis S, Ramzan N. DREAMER. IEEE Journal of Biomedical and Health Informatics, 2018. [Dataset paper](https://pubmed.ncbi.nlm.nih.gov/28368836/).
2. Caron M et al. Emerging Properties in Self-Supervised Vision Transformers. ICCV, 2021. [Original DINO paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf).
3. Lawhern et al. EEGNet. [Public implementation and paper reference](https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py).
4. Piho. 2019 doctoral thesis, Section 4.3 and Table 4.12. [Full thesis](https://wrap.warwick.ac.uk/id/eprint/151076/1/WRAP_Theses_Piho_2019.pdf).

