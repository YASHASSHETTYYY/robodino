# RoboDINO-Bio: A Cross-Modal Self-Supervised Framework for Joint EEG-ECG Representation Learning with a Standardized Robustness-Reliability Benchmark

Completed joint study update. See [JOINT_RESEARCH_RESULTS.md](JOINT_RESEARCH_RESULTS.md) for the full internal EEG?ECG evaluation. Its primary robustness result was negative. The earlier EEG-only results below remain historical records.


**Implementation repair and completed internal EEG evaluation:** see [RESEARCH_REPAIR_REPORT.md](RESEARCH_REPAIR_REPORT.md). The corrected helper unfreezes the teacher for fine-tuning; the repeated EEG study does not evaluate the full joint-modality robustness benchmark.

This is the implemented experimental protocol for a **proposed** research contribution. The existing recorded notebook scores belong to the earlier model. They do not evaluate the new cross-modal objective or this benchmark.

A separate, real EEG-only CPU pilot and attention/attribution study has since been completed; see [EEG_PILOT_RESULTS.md](EEG_PILOT_RESULTS.md). It does not evaluate the full joint-model robustness protocol below.

## Research question and scope

When one sensing modality is contaminated, does a joint EEG–ECG representation preserve discrimination and calibration better than a corresponding unimodal representation?

The local dataset is DREAMER: synchronized EEG and ECG with affect ratings. The default task is three-class **arousal**, using low = ratings 1–2, mid = 3, high = 4–5. These are not stress labels. A stress experiment needs a suitable labeled dataset and a separately defined protocol.

## Part A: model and controls

Two modality-specific signal transformers produce EEG and ECG features. Separate learned projections map them into a common D-dimensional space. Bidirectional cross-attention produces a joint feature. A shared prototype head is applied to joint and unimodal features during pretraining.

The student learns from two augmented synchronized windows. The teacher is a frozen exponential moving average of the student. Teacher distributions use centering and temperature sharpening; student distributions use a separate temperature. The teacher stays in evaluation mode and receives no gradients.

The objective is

\[
L = L_{\mathrm{DINO,joint}} + \lambda_{\mathrm{cross}}L_{\mathrm{cross}},
\]

where the first term predicts a teacher joint distribution from the other student view. The cross-modal term averages teacher-EEG → student-ECG and teacher-ECG → student-EEG cross-entropies, in both view directions. All heads share the same prototypes. This supplies explicit cross-modal distillation without treating overlapping windows as contrastive negatives. Teacher entropy and normalized feature spread are logged to expose collapse.

The new implementation uses two global views. The earlier notebook's multi-crop DINO experiments are historical controls, not results from this implementation.

Pretraining sees **training subjects only**, without using their class labels. Downstream models are fine-tuned with nested, class-stratified fractions of labeled subject–trial groups. Every overlapping window in a selected trial receives the same label-budget decision. All methods use the same selected trials and neural models use matched training batch orders. The label budget counts training trials; the full validation annotation cost is additional.

The runner trains seven neural variants:

- EEG transformer: scratch and unimodal DINO.
- ECG transformer: scratch and unimodal DINO.
- Joint transformer: scratch, joint DINO without cross loss, and joint DINO with cross loss.

It also trains logistic regression, RBF SVM, and random forest on engineered EEG-only, ECG-only, and combined features: nine classical controls. Features include per-channel signal moments, Hjorth parameters, and spectral band powers. Scalers are fitted only on labeled training data. Four-second windows are not presented as reliable long-term HRV estimates.

Neural checkpoints are selected using clean validation macro-F1. Joint architectures are identical across their three training variants; joint models have more capacity than unimodal models. Parameter counts are saved, so results should not be attributed solely to fusion without considering capacity. Classical hyperparameters are fixed protocol choices.

## Part B: corruption and reliability benchmark

The default severity grid is `{0, 0.25, 0.5, 0.75, 1}`. Each condition contaminates EEG alone, ECG alone, or both. There are five artifact settings:

| Setting | Synthetic disturbance |
|---|---|
| Motion | Local smooth bursts and contact-like steps |
| Electrode noise | Broadband noise and impulses on a fixed subset of channels |
| Powerline 50 Hz | Sinusoidal interference with random channel phases |
| Powerline 60 Hz | Separate sinusoidal-interference condition |
| Baseline wander | Low-frequency drift from 0.1–0.5 Hz |

The default maximum perturbation RMS is 2 in training-normalized signal units, averaged over the modality's channels and samples. Severity scales a fixed perturbation linearly. The benchmark saves realized modality SNRs. Frequencies at or above Nyquist are rejected.

Artifacts are **synthetic approximations**, not validated recordings of real sensor failures. Injection occurs after the notebook's fixed filtering and training-only normalization. Thus the experiment measures model sensitivity to residual corruption; it does not measure an entire sensor-and-cleaning pipeline. Raw-signal injection before filtering would answer a different question and must be reported separately.

Seeds derive from artifact, modality, noise repeat, and stable window ID. They exclude model name, batch boundaries, and severity. Every model receives the same perturbations, severity levels scale the same realization, and the uncorrupted modality stays unchanged. Test IDs, labels, and subject identities are checked for consistent ordering.

At every severity the benchmark reports accuracy, balanced accuracy, macro-F1, negative log likelihood, ECE, and multiclass Brier score. ECE uses 15 equal-width confidence bins. Brier is the mean **sum** of squared class-probability errors, with range 0–2. Raw and calibrated ECE, Brier, and NLL are saved.

One scalar temperature per model is fitted on **clean validation data** and frozen for all test corruptions. It is never fitted on noisy test data. Confidence matrices, class-wise reports, reliability-bin tables, and accuracy/calibration degradation plots are exported. Prediction files preserve per-window probabilities and identities.

## Proposed Cross-Modal Robustness Score: CMRS v1

Let `J(s)` be joint-model balanced accuracy at severity `s`, and `U_m(s)` the corresponding unimodal model's balanced accuracy when modality `m` is contaminated. For artifact `a`, define

\[
\mathrm{CMRS}_{a,m}=100\int_0^1\left[
\{U_m(0)-U_m(s)\}-\{J(0)-J(s)\}
\right]ds.
\]

Integration uses the trapezoidal rule on the registered grid. Scores average repeated noise realizations, then weight artifact–modality components equally. The overall score includes EEG-only and ECG-only contamination; simultaneous contamination is a separate stress test.

A **positive** score means the joint model loses less balanced accuracy than the affected unimodal model. Zero means equal degradation; negative means worse degradation. Units are signed percentage points of integrated degradation difference. This is not a bounded 0–100 retention percentage. Improvements under noise remain visible rather than being clipped.

CMRS uses clean-adjusted differences rather than dividing by clean performance, avoiding unstable ratios near chance. Nevertheless, a weak clean model may have little performance left to lose. Always report clean scores, absolute corrupted scores, and performance relative to the other, clean unimodal model alongside CMRS. ECE and Brier remain separate reliability outcomes; they are not mixed into an arbitrary weighted composite.

Per-component 95% intervals resample whole held-out subjects while preserving model, severity, and noise-repeat pairing. These are conditional on a trained fold and seed. Aggregate component confidence limits are **not averaged** into an overall CI. Full inference must also account for variation across training seeds and held-out folds, and multiple comparisons if many components are tested.

Evidence supporting the hypothesis would require consistent positive CMRS, useful clean and corrupted absolute performance, and calibration behavior that does not undermine the discrimination advantage. Multimodal learning does not guarantee those outcomes.

## Prior art and novelty boundary

The broad themes already have related work. [PhysioOmni](https://arxiv.org/abs/2504.19596) studies multimodal physiological pretraining with robustness to missing modalities. [PhysioME](https://arxiv.org/abs/2510.11110) combines contrastive and masked objectives with missing-modality restoration. [Foltyn et al. (2024)](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2024.1371181/full) evaluate robustness and uncertainty for multimodal task-load models.

Therefore, joint biosignal SSL, corruption evaluation, and calibration assessment are not sufficient first-ever claims. Candidate contributions are this particular cross-modal DINO design and the explicitly defined, paired EEG–ECG benchmark with CMRS v1. Originality of the exact metric requires a broader systematic prior-art review and empirical validation; absence of an identical phrase in a search does not establish novelty.

## Running and saved artifacts

Run the notebook's setup, DREAMER preprocessing, and model definitions through original cell index 16. Then jump to the appended **RoboDINO-Bio research protocol** cells. The benchmark/training implementations are embedded, so the notebook remains portable without separate Python files. Earlier expensive training cells can be skipped for this new protocol.

The execution cell runs one fold and seed with 10% and 100% label budgets as a pilot. For the full study, set all five folds, at least three training seeds, the full label-fraction grid, and at least three noise repeats. This is a substantial GPU workload; the local test environment uses CPU PyTorch and has not completed the DREAMER study.

Results are saved under `RoboDINO_Bio/results/research_v1/arousal/`. Each seed/fold/label-budget directory contains classifier checkpoints, baseline estimators, labeled trial IDs, validation logits, fixed calibration temperatures, per-window test predictions, class-wise reports, confusion matrices, robustness curves, and CMRS tables. The manifest includes package versions, model/preprocessing configuration, dataset checksum, subject splits, and training-only normalization statistics.

The defaults are a pilot, not a standardized community benchmark or an established state-of-the-art result. Freeze a protocol version before the final study, retain adverse results, and compare published reference implementations under the same labels and subject splits.

Local validation:

```powershell
.\.venv\Scripts\python.exe -m unittest test_robodino
```

The tests include exact metric cases, paired corruption and leakage checks, teacher-gradient/EMA checks, and a synthetic end-to-end run covering all 16 variants. Synthetic smoke-test outputs are temporary and are not DREAMER performance results.
