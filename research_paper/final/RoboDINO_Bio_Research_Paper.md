# RoboDINO-Bio
## Cross-modal self-distillation for joint EEG–ECG arousal representation learning and an internal robustness–reliability benchmark

Academic research manuscript • Completed internal DREAMER study • 12 December 2026

**Study status.** Completed internal DREAMER experiments. The primary robustness hypothesis was not supported. No state-of-the-art claim is established. This document reports the frozen joint_dreamer_v1 study and clearly identified supplementary analyses. Author names, affiliations and submission declarations await the research team's review.

## Abstract

Multimodal biosignal models may retain useful discrimination when one sensor is contaminated, but low degradation alone can conceal weak prediction. We evaluated a compact DINO-style joint EEG–ECG framework on 414 DREAMER film trials from 23 participants. Two modality-specific transformer encoders, a common prototype space and bidirectional cross-attention were trained using self-distillation and an explicit cross-modal loss. Five subject-disjoint folds, three seeds and four nested label budgets compared seven neural variants, nine classical controls and a training-majority baseline. Ten nonoverlapping spectral windows represented each final 60-second trial segment, with an unlabeled resting reference from each participant. Evaluation covered clean recordings and 180 paired contamination conditions involving motion-like bursts, electrode noise, 50/60 Hz interference and baseline wander. Temperatures fitted on clean validation participants remained fixed throughout testing. With all training labels, cross-modal DINO achieved 35.35% accuracy, 35.17% macro-F1, 36.26% macro sensitivity and 68.10% macro specificity. All 15 selected full-label models predicted multiple classes. An EEG-only SVM achieved 40.90% macro-F1. The primary proposed Cross-Modal Robustness Score was −0.28 percentage points, with a participant-bootstrap 95% interval of [−2.97, 2.50]. The absolute noisy balanced-accuracy gain over affected unimodal DINO was 0.27 points [−2.76, 3.07]. A subsequent exploratory quality-gated SVM ensemble improved absolute noisy balanced accuracy by 3.92 points [1.11, 6.57], but its clean-adjusted robustness interval included zero. The findings establish a reproducible internal benchmark and a negative primary result for this compact cross-modal DINO recipe. They do not demonstrate external generalization, clinical stress detection or state-of-the-art performance.

**Keywords.** DREAMER, EEG, ECG, transformer, DINO, cross-modal distillation, arousal, calibration, corruption robustness, participant-disjoint evaluation.

## 1. Introduction

### 1.1 Motivation

Physiological affect recognition aims to infer a person's reported state from measured signals. EEG and ECG offer distinct measurements, and simultaneous availability creates a practical question about whether one stream can compensate when the other is disturbed. The DREAMER dataset provides synchronized EEG, ECG and trial-level self-assessments suitable for investigating that question [1]. The present task uses arousal ratings. It does not convert those ratings into medically validated stress diagnoses.

A model can appear accurate by favoring a prevalent class. It can also appear robust if it produces nearly constant outputs before and after contamination. These behaviors make a combined evaluation necessary. Discrimination, class coverage, probability error, calibration and contamination response need separate measurements. This study therefore evaluates the model and the benchmark together, with explicit unimodal and classical controls.

### 1.2 Research questions and testable expectations

RQ1 asks whether a compact transformer can learn useful joint EEG–ECG features through DINO-style self-distillation. RQ2 asks whether explicit cross-modal teacher–student supervision improves trial-level classification relative to a joint model with zero cross-loss weight. RQ3 asks whether joint prediction degrades less than the affected unimodal model under single-sensor contamination while retaining better absolute noisy discrimination. RQ4 asks how clean-validation temperature scaling behaves as contamination increases. RQ5 asks which temporal windows and modalities influence the selected joint model's predictions.

The primary evaluation uses the 100% training-label budget and compares joint cross-modal DINO with the affected EEG-only or ECG-only DINO model. A robustness conclusion requires positive lower paired 95% bounds for both the clean-adjusted degradation advantage and absolute noisy balanced-accuracy gain. This operational rule is recorded in the saved protocol. It is an internal protocol registration after earlier DREAMER pilot exposure and should not be described as external preregistration.

### 1.3 Scope and contributions

The completed contributions are a source-grounded implementation, a paired synthetic corruption benchmark, trial-level participant-disjoint evaluation, reliability reporting and transparent negative findings. CMRS is a proposed benchmark statistic whose novelty has not been established by a systematic review. Joint EEG–ECG learning itself has substantial prior art. Improved robustness and state-of-the-art performance remain hypotheses requiring evidence. The exploratory quality-gated fusion analysis was developed after the primary test result and is reported as a follow-up.

### 1.4 Research gap and bounded contribution

The gap addressed here is a reproducible evaluation of this compact cross-modal DINO recipe under paired single-sensor contamination, with discrimination and probability reliability reported together. Prior physiological alignment work already establishes joint EEG–ECG learning. Accordingly, the contribution rests on the implemented distillation and evaluation procedure, the auditable trial-level evidence and the negative primary finding. The proposed CMRS formalizes a comparison for this benchmark, while its novelty and wider validity remain unestablished.

## 2. Literature review and positioning

### 2.1 Transformers and Vision Transformers

Vaswani et al. introduced the Transformer architecture around attention and feed-forward transformations [2]. Queries, keys and values allow each token to combine information from other tokens. In this study, a token represents a six-second biosignal feature vector, so attention models relationships among temporal windows. Attention by itself does not encode the physiological meaning of a feature.

Dosovitskiy et al. applied a Transformer to projected image patches in the Vision Transformer, or ViT [3]. The relevant design principle is a sequence of learned token embeddings with positional information. The current experiment adapts that principle to spectral windows. It has no image patches and no classification token, and it averages encoded window representations. Describing it as an exact raw-signal or image ViT reproduction would obscure the actual representation.

### 2.2 DINO and self-distillation

Caron et al. developed DINO through self-distillation between a student and a slowly updated teacher [4]. Teacher sharpening, centering and multiple views provide an unlabeled prediction target. This study uses the same general mechanism with short physiological trial sequences, a much smaller encoder and shared prototypes across modalities. Performance in the original image setting supplies motivation, without establishing a transfer guarantee for DREAMER.

DINOv2 illustrates subsequent work on broad visual representation learning [5]. Its data scale and visual training recipe are far removed from this local compact model. The evaluated code loads no DINOv2 weights. An empirical failure of the present recipe therefore does not falsify self-supervised learning generally, while successful software execution does not demonstrate the representation quality associated with larger published systems.

### 2.3 EEG representation learning and physiological alignment

EEGNet introduced a compact EEG convolutional architecture with temporal and depthwise spatial filtering [6]. A limited-budget PyTorch adaptation supplies a supplementary raw-EEG comparison here. It differs from the spectral-token transformer in representation, window aggregation and optimization budget. Its locally measured score should accompany those qualifications.

LaBraM develops generic EEG representations through a large brain-model approach [7]. CBraMod uses a criss-cross architecture to model EEG spatial and temporal structure [8]. These works show that contemporary EEG representation learning extends beyond small single-dataset supervised models. Neither model was retrained in this experiment, and this report does not assign them comparable DREAMER scores without a matched implementation.

Brant-X is particularly relevant prior art because it aligns EEG with other physiological signals and evaluates EEG–ECG emotion recognition on DREAMER [9]. Its paper frames those emotion tasks as binary classifications and describes participant partitions in a 3:1:1 ratio. This establishes that joint physiological alignment predates the present work. The proposed contribution must therefore be evaluated at the level of its particular distillation recipe and benchmark, with direct experimental support.

The multimodal-learning taxonomy of Baltrušaitis et al. distinguishes representation, alignment, fusion and co-learning [10]. RoboDINO-Bio combines these ideas through modality-specific encoders, a shared prototype space and attention-based fusion. Shared output prototypes encourage common predictions. They do not, without additional analysis, prove that Euclidean distances between EEG and ECG embeddings have acquired a meaningful physiological interpretation.

### 2.4 Robustness, calibration and explanation

Hendrycks and Dietterich developed a standardized common-corruption evaluation in vision [11]. This study adopts the principle of fixed corruption families and severities for biosignals. Its disturbances are simulated residual artifacts, and they do not substitute for field recordings of sensor failures. The benchmark's transfer to real contamination remains an empirical question.

Guo et al. studied probability calibration and temperature scaling [12]. We fit one temperature on clean validation labels and retain it under contamination, allowing probability reliability to be tested as the input distribution changes. Brier's probability score supplies a complementary squared-error measure [13]. Neither a low ECE nor a low Brier score alone establishes useful class discrimination.

Jain and Wallace showed reasons for caution when interpreting attention as an explanation in their studied language tasks [14]. The relevance here is methodological. We accompany cross-attention with fixed-target input replacement and report their different meanings. A predictive sensitivity result does not establish that an EEG channel, ECG signal or time segment causally determines arousal.

### 2.5 Review boundaries

This is a targeted, source-verified review, not a systematic review or an exhaustive leaderboard. Foundational papers, physiological alignment work and selected DREAMER comparisons were consulted on 12 December 2026. Sources were chosen for architectural relevance and protocol clarity. Numeric comparisons across tasks are excluded from direct ranking when class definitions, participant separation or reporting units differ. Table 15 later documents those distinctions.

## 3. Dataset, task and preprocessing

### 3.1 Dataset identity and annotation unit

The sole empirical dataset is the local DREAMER.mat recording [1]. A SHA-256 checksum identifies the input in the data manifest. It contains 23 participants and 18 film trials per participant. EEG has 14 channels sampled at 128 Hz, and ECG has two channels at 256 Hz. Raw stimulus lengths were checked for a 2:1 sample ratio in all subject/trial pairs. Labels belong to the complete film trial, and the ten retained windows inherit the same label.

Treating those windows as ten independent emotion annotations would inflate the apparent sample size. The independent reporting unit in this study is therefore the subject/trial pair. Repeated seeds yield repeated predictions for those same pairs, not additional participants.

**Table 1.** Three-class arousal mapping and trial support per seed.

| Reported rating | Class index | Class | Trials |
| --- | --- | --- | --- |
| 1–2 | 0 | Low | 114 |
| 3 | 1 | Mid | 119 |
| 4–5 | 2 | High | 181 |
| All | — | Total | 414 |

$$
y(r)=\left\{0\ (r\leq2),\quad 1\ (r=3),\quad 2\ (r\geq4)\right\}
$$

**Equation 1.** Arousal-label mapping for valid integer DREAMER ratings r in {1, 2, 3, 4, 5}.

### 3.2 Filtering and equal trial duration

Each entire recording is filtered with a fourth-order 0.5–45 Hz Butterworth bandpass using forward/backward filtering. The final 60 seconds are retained and divided into ten nonoverlapping six-second windows. At 128 Hz an EEG window has 768 samples per channel. At 256 Hz an ECG window has 1,536 samples per channel. The resting-reference recording undergoes the same preprocessing.

Equal duration removes direct recording-length information from model input. It does not remove film-specific stimulus signatures, since the same film set occurs across people. Forward/backward filtering also uses future samples and is suitable for this offline experiment. Real-time deployment would require a causal preprocessing implementation and a fresh evaluation.

### 3.3 Spectral and periodicity features

A Hann window precedes the real FFT used for band powers. For EEG, seven bands cover 0.5–4, 4–8, 8–13, 13–20, 20–30, 30–45 and 45–63 Hz. Each channel also contributes log variance, giving 14 × 8 = 112 features. For ECG, six bands cover 0.5–2, 2–5, 5–10, 10–20, 20–40 and 40–63 Hz. Log variance and two periodicity summaries give 2 × 9 = 18 features.

The periodicity summaries derive from inverse-FFT autocorrelation after retaining 5–32 Hz spectral energy. The maximum normalized autocorrelation and its lag over approximately 0.38–1.45 seconds supply a peak-strength proxy and a rate proxy. These are not validated R-peak detections, beat-to-beat intervals or long-term HRV estimates. The implementation uses circular FFT autocorrelation. Its limitations should accompany any physiological interpretation.

The clean 45–63 Hz feature has little signal after low-pass filtering. It can nevertheless respond to the simulated 50/60 Hz residual interference injected after filtering. Thus the noise experiment measures sensitivity to contamination that reaches feature extraction, rather than the ability of the original filter to suppress raw sensor interference.

$$
\phi_b(x)=\log\left(10^{-8}+|I_b|^{-1}\sum_{k\in I_b}|\mathcal{F}(w x)_k|^2\right)
$$

**Equation 2.** Log band feature. I_b contains FFT bins in a band and w is the Hann window. The expression describes the implemented mean FFT power and is not a claim of an absolute calibrated PSD.

### 3.4 Resting reference and training-only standardization

For each trial and modality, the mean feature vector from the associated resting recording is subtracted from every stimulus window. Training-participant stimulus features then determine the feature-wise mean and standard deviation. Standard deviations are floored at 10⁻⁵ and the standardized values are clipped to [−5, 5]. No test labels enter these transformations.

The test participant's own unlabeled resting recording is used. Availability of this reference is an explicit deployment assumption. The experiment therefore cannot establish performance in a setting without a resting reference. Contamination is applied to stimulus windows while the reference remains clean, which is an additional robustness assumption.

$$
\widetilde{f}_{i,t}^{m}=\mathrm{clip}\left((\phi(x_{i,t}^{m})-\overline{\phi(b_i^m)}-\mu_{\rm train}^{m})/\sigma_{\rm train}^{m},-5,5\right)
$$

**Equation 3.** Baseline-referenced standardized features for trial i, window t and modality m. Training statistics are computed separately inside each fold.

Figure 1 connects the resting-reference preprocessing, spectral token construction, student–teacher learning and the held-out robustness evaluation. It makes explicit where training-only statistics and participant baselines enter the pipeline.

![Figure 1](figures/figure_1.png)

**Figure 1.** Implemented data and model workflow. The resting reference and spectral feature extraction are part of the evaluated recipe. All SSL training uses training participants only, followed by clean validation selection and outer-test evaluation.

## 4. Architecture and cross-modal learning

### 4.1 Encoders and token geometry

EEG and ECG use distinct input projections because their feature dimensions differ. Each maps a window to 24 dimensions, adds a learned temporal position and applies one pre-normalized transformer encoder block with two attention heads, a 48-unit feed-forward expansion, GELU activation and zero encoder dropout. A final layer normalization precedes mean pooling. A modality projection applies another layer normalization and a 24-to-24 linear layer.

The encoder has no class token. Its summary is a mean over available temporal tokens. Local crops retain aligned EEG and ECG window positions, and positional offsets preserve their original location in the ten-window sequence. This prevents the local view from losing its temporal identity while keeping both sensors synchronized.

**Table 2.** Dimensions and downstream classifier parameter counts. Prototype heads used only during pretraining are excluded from downstream counts.

| Component | EEG | ECG | Joint |
| --- | --- | --- | --- |
| Input sequence | 10 × 112 | 10 × 18 | Both streams |
| Embedding width | 24 | 24 | 24 |
| Encoder blocks / heads | 1 / 2 | 1 / 2 | 1 per stream / 2 |
| Feed-forward width | 48 | 48 | 48 per stream |
| Classifier parameters | 8,595 | 6,339 | 20,931 |
| Prototype outputs | 128 | 128 | 128 shared |

$$
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\left(QK^{\mathsf{T}}/\sqrt{d_k}\right)V
$$

**Equation 4.** Scaled dot-product attention within each two-head encoder and cross-attention module. The total 24-dimensional width is divided across two heads.

### 4.2 Bidirectional fusion

The pooled EEG query attends to ECG tokens, and the pooled ECG query attends to EEG tokens. Each cross-attention result is added to the projected summary for its query modality. The two resulting 24-dimensional vectors are concatenated, layer-normalized and linearly mapped to a 24-dimensional joint representation. A dropout layer with probability 0.1 and a linear three-class head form the downstream classifier.

The EEG-only and ECG-only controls expose their own projected representation. Joint variants share the same architecture. Joint and unimodal models differ in parameter count, so performance differences between them cannot isolate fusion from model capacity. A capacity-matched control was not evaluated.

$$
h_J=W_F\mathrm{LN}\left([h_E+\mathrm{MHA}(\bar{e},C,C)\ ;\ h_C+\mathrm{MHA}(\bar{c},E,E)]\right)+b_F
$$

**Equation 5.** Fusion uses raw pooled encoder queries, encoded token matrices E and C, projected summaries h_E and h_C, and a learned fusion projection.

### 4.3 Shared prototypes and teacher distributions

The shared head maps a 24-dimensional feature through a 24→48→128 MLP with GELU. The 128-dimensional bottleneck and each of 128 learned prototype rows are L2-normalized before their dot product. The teacher head initially copies the student head. A teacher output is centered and divided by temperature 0.04 before softmax. The student uses temperature 0.1.

Only student parameters receive gradients. Teacher encoder and prototype parameters follow an exponential moving average. Over 16 epochs the implemented teacher momentum is 0.94 + 0.059e/16 for zero-based epoch e. Its last value is approximately 0.99531, so the implementation approaches but does not reach 0.999 during this schedule. The center momentum is 0.9. Prototype gradients are disabled for the first pretraining epoch.

$$
p_{T,k}^{m}=\mathrm{softmax}_k((g_T(h_T^m)-c)/0.04),\qquad p_{S,k}^{m}=\mathrm{softmax}_k(g_S(h_S^m)/0.1)
$$

**Equation 6.** Teacher and student prototype probabilities. Teacher probabilities are detached from backpropagation.

$$
\theta_T\leftarrow a_e\theta_T+(1-a_e)\theta_S,\quad a_e=0.94+0.059e/16,\quad c\leftarrow0.9c+0.1\overline{g_T}
$$

**Equation 7.** Actual epoch-wise EMA and center updates. The center receives unsharpened teacher logits selected according to the experimental arm.

### 4.4 Global views, aligned local crops and objective

Each training trial generates two global views and one five-window local view. A per-example amplitude multiplier sampled uniformly from [0.8, 1.2] and additive Gaussian noise with standard deviation 0.05 act on standardized features. These augmentations are feature-space perturbations. They are distinct from the waveform-level evaluation artifacts. The local offset is shared across modalities.

For each global teacher view, the student predicts that distribution from all other views. There are four valid teacher–student view pairs because each teacher excludes its identically indexed student global view and also supervises the local view. The joint loss averages cross-entropies for the joint representation. The cross-modal term averages EEG-teacher to ECG-student and ECG-teacher to EEG-student terms over those same four pairs. No contrastive negative pairs are used.

$$
\mathcal{L}_{D}=|\mathcal{P}|^{-1}\sum_{(v,u)\in\mathcal{P}}H(p_T^{J,v},p_S^{J,u}),\quad H(p,q)=-\sum_{k=1}^{128}p_k\log q_k
$$

**Equation 8.** Joint same-output distillation over the valid teacher-global/student-global-or-local view pairs P.

$$
\mathcal{L}_{X}=\frac{1}{2|\mathcal{P}|}\sum_{(v,u)\in\mathcal{P}}[H(p_T^{E,v},p_S^{C,u})+H(p_T^{C,v},p_S^{E,u})],\quad\mathcal{L}=\mathcal{L}_{D}+\lambda\mathcal{L}_{X}
$$

**Equation 9.** Cross-modal supervision with lambda = 1 in joint cross-modal DINO and lambda = 0 in the joint DINO control.

### 4.5 An important ablation qualification

The saved implementation changes centering inputs along with the cross-loss weight. For the zero-weight joint model, the center uses joint teacher logits. With a positive weight, it uses EEG, ECG and joint teacher logits. Thus the difference between these two arms combines the explicit loss and this centering-policy change. It should not be described as a pure one-factor causal estimate of the cross-loss term. This does not alter the measured scores, but it limits interpretation of the ablation.

The common prototype head provides common output coordinates. This encourages predictive alignment across modalities, without proving a physiologically meaningful embedding geometry. Retrieval, representation similarity and alignment against temporally shuffled sensor pairs were not evaluated.

## 5. Experimental design and optimization

### 5.1 Participants, folds and nested label budgets

Each seed evaluates five archived subject-disjoint folds. Each participant occurs in exactly one outer test fold per seed. The seeds are 42, 43 and 44. The fold assignment is identical across seeds, so the seed variation reflects training randomness rather than different participant partitions. The fixed split file supplies subject identifiers and is checked against the protocol.

**Table 3.** Participant counts and held-out participant identifiers. Identifiers are zero-based indices in the local MATLAB extraction.

| Fold | Train people | Validation people | Test people | Test identifiers |
| --- | --- | --- | --- | --- |
| 0 | 14 | 4 | 5 | 3, 6, 15, 17, 19 |
| 1 | 14 | 5 | 4 | 0, 2, 7, 8 |
| 2 | 13 | 5 | 5 | 5, 10, 11, 13, 18 |
| 3 | 14 | 4 | 5 | 4, 9, 14, 16, 20 |
| 4 | 14 | 5 | 4 | 1, 12, 21, 22 |

For each training class, a deterministic permutation orders trials. Taking the first ceil(bn_c) trials yields nested label budgets b of 0.10, 0.25, 0.50 and 1.00. Ceiling gives every class labeled examples at low budgets. It also makes the actual fractions slightly higher than requested. All neural and classical models share the same selected trials. SSL still uses all training trials without arousal labels, and validation-label cost is additional.

### 5.2 Optimization and model selection

Pretraining uses AdamW with learning rate 0.001 and weight decay 0.01. Each epoch splits a random trial permutation into four chunks, so batch size depends on the fold. The local joint runner uses an epoch-dependent EMA schedule and a constant learning rate. It does not invoke the different cosine schedule defined in the older generic helper.

Fine-tuning uses 24 epochs of AdamW with learning rate 0.002 and weight decay 0.03. Two chunks of a training-trial permutation are processed per epoch. Inverse class-frequency weights and label smoothing 0.05 are applied in cross-entropy. Joint variants use the same sampled modality masks, setting EEG to its normalized mean with probability 0.1 or ECG to its normalized mean with probability 0.1. Every matched family is reseeded immediately before constructing its classifier and beginning its supervised sequence.

The checkpoint with the highest clean validation trial macro-F1 is selected. Equal-score ties retain the earlier checkpoint. Each selected encoder is compared with its starting weights. A nonzero L2 difference establishes that fine-tuning updated parameters, without establishing that the update improved generalization. Fine-tuning budgets are equal across neural arms, but the joint models receive different augmentation operations from unimodal controls because only joint models have modality dropout.

**Table 4.** Fixed main-study training settings.

| Stage | Setting | Value |
| --- | --- | --- |
| SSL | Epochs / trial chunks | 16 / 4 per epoch |
| SSL | AdamW LR / decay | 0.001 / 0.01 |
| SSL | Teacher / student temperature | 0.04 / 0.1 |
| SSL | Global / local views | 2 / 1, local length 5 |
| SSL | Prototype freeze | First epoch |
| Supervised | Epochs / trial chunks | 24 / 2 per epoch |
| Supervised | AdamW LR / decay | 0.002 / 0.03 |
| Supervised | Class weighting / smoothing | Inverse training frequency / 0.05 |
| Supervised | Selection | Clean validation macro-F1 |
| Calibration | Selection set | Clean validation, never noisy test |

### 5.3 Main and supplementary controls

EEG and ECG each have a supervised-from-scratch and a unimodal-DINO classifier. The joint architecture has supervised, zero-cross-loss DINO and cross-modal DINO arms. Classical controls comprise balanced logistic regression, balanced RBF SVM and balanced random forest for EEG, ECG and combined inputs. Their trial features concatenate temporal means and standard deviations. Classical standardization is fitted only to labeled training trials. The random forest has 64 trees and a minimum leaf size of two. The training-majority model uses the most prevalent labeled-training class and its training class prior for probabilities.

Supplementary EEGNet and Gaussian-process controls were added after primary test inspection. EEGNet follows the public EEGNet-8,2 design using temporal, depthwise spatial and separable convolutions [6]. It uses filtered raw EEG, ten epochs, one window per trial per epoch and validation selection every two epochs. Trial predictions average window probabilities. A fixed-RBF Gaussian-process classifier uses standardized EEG summary features without kernel optimization. Their compute budgets and representations differ from the transformer. No claim of faithful optimized-paper reproduction is made.

### 5.4 Registration and analysis chronology

The protocol and training-source hashes precede this study's outer-test prediction stage. All 15 runs completed before the prediction script evaluated the held-out people. Earlier DREAMER pilots had already exposed portions of the dataset, so the completed study remains internal validation. The full-label cross-modal robustness comparison is primary. Lower label budgets, many pairwise contrasts and artifact-specific components are secondary. The later quality-gated ensemble and supplementary reference controls are explicitly post-primary analyses.

## 6. Paired corruption benchmark

### 6.1 Disturbance construction

Five artifact settings are generated in waveform space after fixed filtering and before feature extraction. For every modality, trial, window, artifact and repeat, a digest-derived seed defines one realization shared across all methods. Severity scales that realization. Noise draws do not depend on model name or batch boundaries. The baseline reference remains clean. Every model therefore encounters the same disturbed sensor input for a given condition.

**Table 5.** Synthetic artifact settings. These approximate disturbance morphology without validating real-device failure distributions.

| Artifact | Construction | Interpretive boundary |
| --- | --- | --- |
| Motion | Three smooth oscillatory bursts plus a contact-like step | Approximate transient disturbance |
| Electrode | Gaussian noise plus impulses on ceil(0.3C) channels | RMS normalized across all channels |
| Powerline 50 Hz | 50 Hz sinusoid with random channel phase | Injected after the low-pass filter |
| Powerline 60 Hz | 60 Hz sinusoid with random channel phase | Separate condition below Nyquist |
| Baseline wander | Random-phase sinusoid at 0.1–0.5 Hz | Short-window synthetic drift |

$$
x_s=x+s\,\mathrm{RMS}(x)\,\delta,\qquad\mathrm{RMS}(\delta)=2,\qquad s\in\{0,0.25,0.5,0.75,1\}
$$

**Equation 10.** Waveform perturbation scaling. RMS is over all channels and samples within the modality window, not per channel. Baseline recordings remain clean.

$$
\mathrm{SNR}_{\rm dB}(s)=20\log_{10}(1/(2s)),\quad s>0
$$

**Equation 11.** Nominal energy ratio implied by the perturbation scaling. Severities 0.25, 0.5, 0.75 and 1 correspond to approximately +6.02, 0, −3.52 and −6.02 dB.

### 6.2 Conditions and benchmark scope

The three scenarios contaminate EEG alone, ECG alone or both sensors. Five artifacts, three repeats and four nonzero severities yield 180 nonzero conditions, plus one clean condition. At every condition, 17 methods are evaluated for each seed and label budget. The main metric table therefore has 3 × 4 × 17 × 181 = 36,924 rows. Each row evaluates the same 414 unique trial identities within a seed after combining outer test folds.

The intervention preserves alignment, arousal labels and trial identity. For a unimodal model whose sensor remains clean, logits are verified as unchanged. Simultaneous contamination tests loss of redundancy, while the primary CMRS uses only single-sensor conditions. Artifacts are applied before spectral extraction, and the spectral feature can react nonlinearly to increasing waveform noise. A monotonic decline in accuracy is not guaranteed. Clipping and an already weak predictor can also flatten apparent degradation.

## 7. Metrics, calibration and statistical analysis

### 7.1 Class-wise and aggregate discrimination

Confusion-matrix rows are true classes and columns predicted classes. For class k, TP, FP, FN and TN are one-vs-rest counts. Class-wise accuracy in this report means recall, which answers how many trials of a true class were identified correctly. Macro specificity averages one-vs-rest specificity and can remain high when discrimination is weak in a three-class task. Accuracy alone is especially vulnerable to class imbalance.

$$
\mathrm{Recall}_k=\frac{TP_k}{TP_k+FN_k},\quad \mathrm{Precision}_k=\frac{TP_k}{TP_k+FP_k},\quad \mathrm{Specificity}_k=\frac{TN_k}{TN_k+FP_k}
$$

**Equation 12.** One-vs-rest class metrics. Precision/F1 with no predictions use zero in the saved implementation. All three true classes occur in the pooled evaluation.

$$
\mathrm{BA}=\frac{1}{3}\sum_k\mathrm{Recall}_k,\quad F1_{\rm macro}=\frac{1}{3}\sum_k\frac{2TP_k}{2TP_k+FP_k+FN_k},\quad\mathrm{Accuracy}=\frac{\sum_kTP_k}{N}
$$

**Equation 13.** Balanced accuracy equals the macro sensitivity reported in the result tables. Percentage tables multiply these proportions by 100.

### 7.2 Probability calibration and loss

A positive temperature rescales logits without changing their argmax class. It is optimized on clean validation negative log likelihood and applied to clean and contaminated tests. ECE uses 15 equal-width confidence bins. Bin means compare maximum probability with classification correctness. Brier compares the entire three-class probability vector with the one-hot outcome. Raw and calibrated metrics are saved separately. ECE depends on binning and sample size, and a constant prior can have low ECE while making uninformative individual predictions [12,13].

$$
p_{ik}(T)=\mathrm{softmax}_k(z_i/T),\quad T^*=\arg\min_{T>0}-\frac{1}{N_v}\sum_{i\in v}\log p_{i,y_i}(T)
$$

**Equation 14.** Clean-validation temperature scaling. The fitted scalar is fixed for every corruption condition of the corresponding model and budget.

$$
\mathrm{ECE}=\sum_{b=1}^{15}\frac{|B_b|}{N}|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|,\quad\mathrm{Brier}=\frac{1}{N}\sum_i\sum_{k=1}^3(p_{ik}-\mathbf{1}[y_i=k])^2
$$

**Equation 15.** Confidence-bin calibration error and sum-over-classes multiclass Brier score. Brier lies in [0,2] under this convention. Empty ECE bins contribute zero.

### 7.3 Proposed Cross-Modal Robustness Score

Let J(s) be joint balanced accuracy and U(s) the affected unimodal balanced accuracy, expressed as proportions. The score compares their losses from clean performance across severity. It retains improvements under noise rather than clipping them. It is a signed percentage-point quantity, not a bounded retention percentage. The primary score averages five artifacts, two single-modality scenarios and paired repeats with equal condition weighting.

$$
\mathrm{CMRS}_{a,m}=100\int_0^1\left([U_{a,m}(0)-U_{a,m}(s)]-[J_{a,m}(0)-J_{a,m}(s)]\right)\,ds
$$

**Equation 16.** CMRS v1 for artifact a and affected modality m. Trapezoidal integration uses the registered five-point grid. A positive score means the joint model loses less balanced accuracy.

$$
\Delta_{\rm noisy}=\frac{100}{4}\sum_{s\in\{0.25,0.5,0.75,1\}}[J(s)-U(s)]
$$

**Equation 17.** Absolute noisy balanced-accuracy gain, subsequently averaged across artifacts, repeats and affected modalities. This helps expose weak models with little performance left to lose.

For a constant predictor, both clean and noisy balanced accuracy may stay at one-third, producing negligible degradation. A positive CMRS can still be misleading if clean accuracy is poor or the affected unimodal model is a weak reference. We therefore include absolute noisy balanced accuracy, training-majority performance and the opposite clean unimodal sensor as additional controls. Calibration remains a separate outcome rather than an arbitrarily weighted part of CMRS.

### 7.4 Participant-paired uncertainty

Point estimates average seed-specific metrics. For 5,000 bootstrap draws, the 23 participant identities are sampled with replacement. All trials and paired predictions belonging to a sampled person are retained together. For balanced accuracy, bootstrap trial weights are normalized within each true class before averaging correctness. Repeated seeds, conditions and trial windows do not create new independent participants.

The same participant draws are used for paired model contrasts. The 2.5th and 97.5th percentiles form the reported intervals. Models are not retrained in every draw, so these are conditional uncertainty intervals for the trained models and fixed split procedure. They do not capture the full uncertainty of model selection, architecture exploration or external deployment. Multiple secondary comparisons are unadjusted and should be interpreted descriptively. The primary decision requires both lower bounds to exceed zero, which was not observed.

## 8. Results

### 8.1 Clean discrimination

Table 6 reports every main method at full training labels. Each seed contributes one prediction for every subject/trial pair. None of the seven neural arms collapsed to a single predicted class in any full-label run. This differs from the earlier faulty frozen-encoder pilot and the separate raw-waveform v2 recipe. Those older results do not supply additional independent evidence for this study.

**Table 6.** Full-label clean results. Accuracy, macro-F1, sensitivity and specificity are percentages. Brackets give participant-bootstrap 95% intervals for macro-F1. Counts show single-class runs out of 15.

| Method | Accuracy | Macro-F1 [95% CI] | Sensitivity | Specificity | Collapsed |
| --- | --- | --- | --- | --- | --- |
| EEG supervised | 36.55 | 36.20 [31.90, 40.33] | 37.35 | 68.56 | 0 |
| EEG DINO | 35.99 | 35.48 [31.57, 39.13] | 36.82 | 68.24 | 0 |
| ECG supervised | 35.59 | 34.57 [31.50, 37.19] | 35.14 | 67.52 | 0 |
| ECG DINO | 34.70 | 34.03 [31.11, 36.43] | 34.55 | 67.15 | 0 |
| Joint supervised | 37.20 | 37.02 [32.93, 40.59] | 37.95 | 68.96 | 0 |
| Joint DINO | 36.47 | 36.19 [32.18, 39.82] | 37.28 | 68.63 | 0 |
| Joint cross-modal DINO | 35.35 | 35.17 [31.02, 38.68] | 36.26 | 68.10 | 0 |
| EEG logistic regression | 38.16 | 37.26 [31.61, 42.72] | 37.42 | 68.67 | 0 |
| EEG SVM | 41.06 | 40.90 [36.51, 44.77] | 41.53 | 70.44 | 0 |
| EEG random forest | 39.94 | 38.54 [35.25, 41.67] | 38.54 | 69.06 | 0 |
| ECG logistic regression | 31.16 | 30.06 [25.81, 33.92] | 30.56 | 65.24 | 0 |
| ECG SVM | 35.02 | 33.72 [30.62, 36.70] | 33.79 | 66.63 | 0 |
| ECG random forest | 36.80 | 34.43 [31.04, 37.59] | 34.52 | 67.12 | 0 |
| Joint logistic regression | 34.06 | 33.23 [28.22, 37.88] | 33.45 | 67.00 | 0 |
| Joint SVM | 39.37 | 38.83 [33.11, 44.50] | 39.16 | 69.49 | 0 |
| Joint random forest | 39.29 | 38.22 [34.39, 41.99] | 38.23 | 68.72 | 0 |
| Training majority | 43.72 | 20.28 [18.41, 22.22] | 33.33 | 66.67 | 15 |

Cross-modal DINO achieved 35.35% accuracy and 35.17% macro-F1. The EEG-only SVM had the highest macro-F1 in the main comparison at 40.90%. The majority baseline achieved 43.72% accuracy, illustrating that a larger accuracy number can accompany weak balanced discrimination and zero class coverage for two classes. Cross-modal DINO's selected models covered multiple classes, but their trial predictions remained only weakly informative.

The paired macro-F1 difference between cross-modal DINO and joint supervised training was −1.85 points [−4.11, 0.47]. Its difference from zero-cross-loss joint DINO was −1.01 [−3.50, 1.38]. Against EEG SVM, the paired difference was −5.72 [−10.11, −1.09]. These contrasts do not support a useful incremental advantage from this cross-modal distillation recipe. They also do not isolate its loss from the centering-policy change described in Section 4.5.

Figure 2 places the cross-modal model alongside the strongest local control and relevant neural ablations. Its intervals describe participant uncertainty for the fixed trained models.

![Figure 2](figures/figure_2.png)

**Figure 2.** Clean macro-F1 and participant-bootstrap intervals for selected controls. All points use the full-label budget. The figure shows paired evaluation on the same trials and participants, with no selection of the best seed.

### 8.2 Class-wise errors and confusion matrices

Cross-modal DINO recalled 41.23% of low, 36.97% of mid and 30.57% of high arousal trials. Mid-class recovery is better than an all-high prediction rule, while the weak high-class recall still limits usefulness. Class differences can reflect label variability, feature limitations, imbalance correction and participant shifts. The experiment does not identify a physiological cause for those errors.

**Table 7.** Class-wise full-label cross-modal DINO metrics. Support is per seed. All metrics are percentages averaged over seeds.

| True class | Support | Precision | Recall | F1 | Specificity |
| --- | --- | --- | --- | --- | --- |
| low | 114 | 32.09 | 41.23 | 35.93 | 66.78 |
| mid | 119 | 29.22 | 36.97 | 32.63 | 63.84 |
| high | 181 | 47.45 | 30.57 | 36.96 | 73.68 |

**Table 8.** Cross-modal DINO mean confusion counts across the three seeds. Fractional counts arise from averaging the same 414-trial evaluation, without adding fictitious independent trials.

| True / predicted | Low | Mid | High |
| --- | --- | --- | --- |
| low | 47.00 | 36.67 | 30.33 |
| mid | 44.00 | 44.00 | 31.00 |
| high | 55.67 | 70.00 | 55.33 |

Figure 3 shows the distributions behind the aggregate scores. Off-diagonal errors remain substantial in each neural model, while the EEG SVM has a more favorable mean diagonal.

![Figure 3](figures/figure_3.png)

**Figure 3.** Row-normalized confusion matrices for cross-modal DINO, joint supervised training and EEG SVM. Entries are class percentages. Rows correspond to reported arousal and columns to predictions. A strong diagonal would indicate good class recovery.

### 8.3 Label-budget behavior

The cross-modal DINO label-budget curve is not monotonic. Its macro-F1 at the nominal 10% budget was slightly higher than at the full budget, with broad overlapping intervals. This does not establish that fewer labels are intrinsically better. It can reflect training dynamics, checkpoint selection and the small trial population. The primary result remains the registered full-label comparison. Selecting the best budget after testing would turn it into a different exploratory model-selection exercise.

**Table 9.** Cross-modal DINO across the four nominal label budgets. All three seeds and all folds are retained.

| Budget | Accuracy | Macro-F1 [95% CI] | Sensitivity | ECE | Brier |
| --- | --- | --- | --- | --- | --- |
| 10% | 36.55 | 35.51 [32.88, 37.81] | 35.72 | 0.0396 | 0.6659 |
| 25% | 34.54 | 33.60 [30.82, 36.44] | 33.74 | 0.0279 | 0.6677 |
| 50% | 35.91 | 35.06 [31.46, 38.66] | 35.42 | 0.0302 | 0.6663 |
| 100% | 35.35 | 35.17 [31.02, 38.68] | 36.26 | 0.0554 | 0.6722 |

### 8.4 Calibration and severity response

At full labels, clean cross-modal DINO ECE decreased from 0.1408 raw to 0.0554 calibrated. Brier decreased from 0.7126 to 0.6722, and NLL from 1.2128 to 1.1073. Temperature scaling changed probability confidence while leaving predicted class unchanged. The training-majority Brier was 0.6573, below cross-modal DINO. This is consistent with a prior predictor making conservative probability assignments and does not indicate useful personalized discrimination.

Under EEG-only contamination, cross-modal DINO balanced accuracy averaged approximately 34.13% across artifacts and nonzero levels. Under ECG-only contamination it averaged 36.00%. Its already limited clean performance and the nonlinear feature response make changes small and sometimes nonmonotonic. Figure 4 reports severity curves for discrimination, ECE and Brier together. Aggregation across five artifacts can conceal individual artifact behavior, which is retained in the CSV outputs.

**Table 10.** Raw and calibrated clean reliability metrics at full labels. NLL uses natural logarithms and lower is better for all three measures.

| Model | Raw ECE | Cal. ECE | Raw Brier | Cal. Brier | Cal. NLL |
| --- | --- | --- | --- | --- | --- |
| EEG DINO | 0.1703 | 0.0593 | 0.7422 | 0.6779 | 1.1162 |
| ECG DINO | 0.1157 | 0.0263 | 0.6997 | 0.6676 | 1.0996 |
| Joint supervised | 0.1578 | 0.0227 | 0.7430 | 0.6664 | 1.0987 |
| Joint DINO | 0.1792 | 0.0368 | 0.7434 | 0.6672 | 1.1000 |
| Joint cross-modal DINO | 0.1408 | 0.0554 | 0.7126 | 0.6722 | 1.1073 |
| EEG SVM | 0.2948 | 0.0185 | 0.7981 | 0.6617 | 1.0923 |
| Training majority | 0.0007 | 0.0007 | 0.6573 | 0.6573 | 1.0859 |

![Figure 4](figures/figure_4.png)

**Figure 4.** Severity response averaged across five artifacts, three paired noise realizations and three seeds. Clean validation temperatures remain fixed. Higher balanced accuracy and lower ECE/Brier are preferable. The curves characterize residual synthetic contamination reaching the feature extractor.

![Figure 5](figures/figure_5.png)

**Figure 5.** Diagnostic reliability bins for clean full-label cross-modal DINO, pooled over the three seeds. Pooling gives 1,242 prediction records of 414 repeated trial identities. This plot is descriptive and does not treat those records as independent participants. Its pooled bin error need not equal the mean of seed-specific ECE values reported in Table 10.

### 8.5 Primary robustness hypothesis

CMRS was −0.28 percentage points [−2.97, 2.50]. Mean joint noisy balanced accuracy was 35.06%, compared with 34.79% for the affected unimodal DINO model. The paired absolute gain was 0.27 points [−2.76, 3.07]. Both intervals include zero and the registered primary criterion was not met. The result supplies no basis to claim that joint cross-modal DINO degrades more gracefully than its unimodal controls.

The EEG-only contamination CMRS was −0.13 [−2.85, 2.93], and the ECG-only component was −0.43 [−3.68, 2.65]. The gain against the other, clean unimodal DINO sensor was −0.62 [−2.36, 1.39]. This control is important because redundancy is useful only if fusion can retain or exceed the useful clean stream. Here that behavior was not established.

**Table 11.** Primary and related pooled single-sensor robustness comparisons. Units are percentage points. Clean-adjusted differences against joint controls are not defined as CMRS comparisons to an affected unimodal model.

| Joint method | Reference | Degradation advantage [CI] | Absolute noisy gain [CI] |
| --- | --- | --- | --- |
| Joint cross-modal DINO | dino | -0.28 [-2.97, 2.50] | 0.27 [-2.76, 3.07] |
| Joint DINO | dino | -0.40 [-3.39, 2.53] | 1.18 [-1.29, 3.39] |
| Joint supervised | scratch | 0.14 [-2.37, 2.84] | 1.86 [-0.39, 3.80] |
| Joint logistic regression | lr | 1.05 [-2.44, 4.62] | 0.68 [-1.39, 2.72] |
| Joint random forest | rf | 0.04 [-1.41, 1.60] | 1.71 [-0.06, 3.64] |
| Joint SVM | svm | 0.39 [-3.47, 4.09] | 1.96 [0.53, 3.44] |
| Joint cross-modal DINO | joint_dino | 0.13 [-1.64, 1.75] | -0.90 [-1.95, 0.21] |
| Joint cross-modal DINO | joint_scratch | 0.62 [-1.08, 2.40] | -0.98 [-2.12, 0.37] |
| Joint cross-modal DINO | opposite_clean_dino | -1.02 [-3.13, 0.96] | -0.62 [-2.36, 1.39] |

The main joint SVM had a positive absolute noisy gain of 1.96 points [0.53, 3.44] over its affected unimodal SVM controls. Its CMRS interval still included zero. This secondary finding illustrates why a positive absolute comparison and lower clean-adjusted degradation are different statements. The report preserves both outcomes rather than selecting whichever supports a preferred narrative.

### 8.6 Ablation interpretation

Table 12 summarizes paired full-label comparisons of cross-modal DINO against the principal neural controls. The joint supervised contrast evaluates the complete pretraining recipe, while the joint DINO contrast combines cross-modal loss and the centering-policy change described in Section 4.5. Unimodal comparisons additionally differ in fusion, parameter count and modality dropout. None establishes a pure loss-only causal benefit. All intervals below include zero.

**Table 12.** Cross-modal DINO minus the reference, in percentage points. These are saved paired contrasts, with no new experiment or resampling.

| Reference | Outcome | Difference | Paired 95% CI |
| --- | --- | --- | --- |
| EEG DINO | Macro-F1 | -0.31 | [-3.32, 2.42] |
| EEG DINO | Balanced accuracy | -0.56 | [-4.12, 2.64] |
| ECG DINO | Macro-F1 | 1.14 | [-1.71, 4.25] |
| ECG DINO | Balanced accuracy | 1.71 | [-1.45, 5.30] |
| Joint supervised | Macro-F1 | -1.85 | [-4.11, 0.47] |
| Joint supervised | Balanced accuracy | -1.69 | [-4.03, 0.79] |
| Joint DINO | Macro-F1 | -1.01 | [-3.50, 1.38] |
| Joint DINO | Balanced accuracy | -1.02 | [-3.48, 1.51] |

## 9. Interpretation and attention visualization

### 9.1 What the saved model attends to

Before attribution, all 1,242 clean cross-modal trial predictions were reproduced from the 15 saved full-label checkpoints. Cross-attention describes the distribution of pooled ECG-query attention over EEG windows and the corresponding EEG-query attention over ECG windows. Mean weights were close to 10% for each of ten windows. These nearly uniform averages can conceal variation across people, trials, seeds and attention heads.

An attention weight is an internal aggregation coefficient, not a class-specific causal importance score. It ignores other paths through feature projections, residual connections and the classifier. The same attention pattern can accompany different predictions. A time window with high attention is therefore a candidate for further analysis, not a demonstrated physiological driver [14].

### 9.2 Controlled input replacement

The removal probe holds the original predicted class fixed and replaces a window or whole modality with zero in normalized feature coordinates, corresponding to the training mean after reference subtraction. It measures the drop in calibrated probability for that same class. Fixing the class prevents a changed argmax from changing the target of comparison.

Replacing all EEG features reduced this probability by 4.89 percentage points on average, compared with 2.23 points for ECG. Mean absolute changes were 6.56 and 4.05 points respectively. The signed average and the average absolute change answer different questions. Negative signed changes in individual examples mean removal increased the original class probability.

Input replacement can create unusual inputs and does not identify a unique explanation. It is a model-sensitivity probe under a specified baseline. It cannot establish causal importance in the human body. The current report supplies joint cross-attention and replacement analyses. Earlier integrated-gradients images belong to their original EEG checkpoints and are not reused as if they explain this new joint model.

![Figure 6](figures/figure_6.png)

**Figure 6.** Left, paired CMRS intervals for the primary cross-modal DINO comparison. Every interval includes zero. Right, mean probability drop from replacing each six-second feature window while holding the target class fixed. Attention arrays and individual replacement scores are exported for further inspection.

## 10. Exploratory quality-aware fusion

### 10.1 Motivation and data use

After the primary result showed no robustness advantage, a follow-up estimated sensor quality from standardized trial features. A random forest distinguishes clean training-participant examples from corrupted examples using trial means, temporal standard deviations and absolute feature magnitudes. It has 96 trees, balanced class weighting and a minimum leaf size of two. The detector uses one noise repeat for each artifact and all nonzero severities. Training people and test people remain disjoint, but the artifact families overlap between training and testing.

The detector outputs quality probabilities q_E and q_C without receiving a test scenario identifier or arousal label. Calibrated EEG-only, ECG-only and joint expert probabilities are combined. Static fusion uses constant weights 1, 1 and 2. Adaptive fusion uses q_E, q_C and 2q_Eq_C. A clean-validation temperature is fitted to the fused prediction. This design can suppress a corrupted sensor's expert and the joint expert that also depends on it.

$$
p_F=\frac{q_Ep_E+q_Cp_C+2q_Eq_Cp_J}{q_E+q_C+2q_Eq_C}
$$

**Equation 18.** Exploratory quality-aware probability fusion before its final validation-fitted temperature. An all-zero quality denominator falls back to equal expert weights.

The quality detector is trained on synthetic disturbances of the same type as the benchmark. Its benefit therefore cannot establish robustness to unknown corruption mechanisms. It also introduces supervised clean/noisy quality labels even though arousal test labels remain unavailable. This is additional training information beyond the primary clean-input model.

### 10.2 Measured follow-up outcomes

**Table 13.** Exploratory fusion. Macro-F1 is clean. Noisy gain is against the corresponding affected unimodal expert. Intervals resample participants. These follow-up comparisons are unadjusted.

| Variant | Clean F1 | CMRS [95% CI] | Noisy BA gain [95% CI] | Gain vs static [CI] |
| --- | --- | --- | --- | --- |
| static_dino | 34.88 | 0.15 [-2.44, 2.64] | 0.38 [-2.37, 2.96] | 0.00 [0.00, 0.00] |
| gated_dino | 34.57 | 0.73 [-2.10, 3.61] | 0.77 [-2.15, 3.49] | 0.40 [-1.07, 1.74] |
| static_svm | 37.32 | 1.44 [-1.99, 4.87] | 1.58 [0.04, 3.18] | 0.00 [0.00, 0.00] |
| gated_svm | 38.26 | 2.49 [-2.09, 7.17] | 3.91 [1.11, 6.57] | 2.33 [-0.44, 5.09] |

Gated DINO's absolute noisy gain was 0.77 points [−2.15, 3.49], which remained inconclusive. Gated SVM's gain over affected unimodal SVMs was 3.92 [1.11, 6.57], while its CMRS was 2.49 [−2.09, 7.17]. Its direct gain over static SVM fusion was 2.33 [−0.44, 5.09]. Thus a positive absolute comparison is present for the SVM ensemble, without establishing a degradation advantage or a gating-specific improvement. The gated SVM uses no DINO representation and cannot validate the DINO novelty claim.

## 11. Comparison with published research

### 11.1 Matched local reference methods

Supplementary reference models used the same held-out people, three-class labels and trial reporting unit. Their macro-F1 values are useful local controls, while the architecture, feature and compute differences constrain interpretation. A weak limited-budget adaptation of a published architecture does not establish superiority over that architecture's optimized published results.

**Table 14.** Supplementary clean reference methods. Paired differences subtract the reference macro-F1 from cross-modal DINO macro-F1. The table was added after the primary study.

| Method | Accuracy | Macro-F1 [95% CI] | Sensitivity | Cross-DINO ΔF1 [CI] |
| --- | --- | --- | --- | --- |
| EEGNet-8,2 adaptation | 35.59 | 30.97 [27.37, 33.97] | 33.61 | 4.20 [0.43, 8.28] |
| Gaussian process EEG | 40.34 | 28.12 [23.62, 32.58] | 32.99 | 7.05 [0.87, 12.99] |
| Joint cross-DINO | 35.35 | 35.17 [31.02, 38.68] | 36.26 | 0.00 [0.00, 0.00] |

### 11.2 Why headline literature accuracy is not a common leaderboard

Piho's thesis reports 71.95% three-class DREAMER arousal accuracy for Gaussian-process classification [15]. Its described procedure uses random 80/20 partitions of pooled observations, repeated 500 times. That description does not establish held-out participant separation equivalent to the present folds. The local fixed-kernel GP is also a different feature and optimization recipe, so it does not reproduce that complete method.

EmoDLNet reports an average per-fold validation accuracy of 87.5% for binary arousal in its results section and a separate 89.4% binary headline result [16]. Its one-second EEG inputs, binary target and leave-one-person procedure differ from the present three-class trial-level study. The distinction between those reported numbers is preserved instead of collapsing them into a single comparable SOTA score.

Brant-X establishes directly relevant EEG–ECG alignment prior art with binary DREAMER tasks [9]. LaBraM and CBraMod establish broader EEG representation-learning context [7,8]. None was reproduced under the present matched folds. Their omission from a local numerical table is a coverage limitation and precludes a global SOTA declaration.

**Table 15.** Protocol-aware literature comparison. Published numbers are source-attributed contextual results and are not ranked against the local three-class study.

| Method / source | Task / result | Evaluation distinction |
| --- | --- | --- |
| RoboDINO-Bio, this study | 3-class arousal, 35.35% accuracy | Trial unit, 5 fixed subject folds, 3 seeds |
| EEG SVM, matched main control | 3-class arousal, 41.06% accuracy | Identical labels, participants and spectral features |
| Piho 2019, Table 4.12 [15] | 3-class arousal, 71.95% accuracy | Pooled random 80/20 procedure differs from participant holdout |
| EmoDLNet [16] | Binary arousal, 87.5% mean fold validation | 1-second windows, binary target, distinct headline 89.4% |
| Brant-X [9] | Binary EEG–ECG emotion tasks | Different labels and model/data recipe, no local reproduction |
| LaBraM / CBraMod [7,8] | EEG foundation-model context | No matched retraining in this experiment |

### 11.3 Contemporary scope of DINO research

The DINO family has progressed beyond the original 2021 work. DINOv2 and DINOv3 study large-scale visual self-supervision [5,17]. The latter was first released as an arXiv technical report in 2025. They are relevant to the state of representation learning, but their visual feature quality supplies no direct guarantee for these two small biosignal encoders. The current study uses neither their pretrained weights nor their full data and optimization recipes. Further work should compare appropriate EEG foundation-model adaptations rather than naming a compact local teacher–student model as a universal successor.

## 12. Discussion

### 12.1 What was demonstrated

The implementation learned and fine-tuned joint EEG–ECG representations, generated paired corruption conditions, fitted clean-validation calibration and measured all prespecified endpoints. Full-label cross-modal models avoided single-class collapse. The evidence establishes that those software and experimental steps ran and produced auditable outputs. The best main macro-F1 came from a classical EEG-only SVM. The principal scientific finding is that the selected compact cross-modal DINO recipe did not demonstrate a classification or robustness advantage.

This negative result is useful because it rules out a tempting shortcut in interpretation. Multiple sensors and a more elaborate loss do not ensure that the resulting representation will retain the useful clean modality under interference. More parameters and a common prototype space also do not guarantee complementary information. The observed outputs can motivate a better controlled next experiment, without supporting the original hoped-for conclusion.

### 12.2 Plausible explanations and untested alternatives

Training data are limited to at most a few hundred trials per fold. Distillation can learn agreement unrelated to arousal, particularly when two modalities reflect different processes or timescales. Baseline-referenced spectral features discard some waveform structure and may not express the dependencies needed for joint learning. The short local crops, small prototype head and bounded optimization budget may also constrain representation quality. These are hypotheses rather than findings established by the present experiment.

A distillation loss can decrease when the teacher and student become consistently uninformative. Logged teacher entropy, feature spread and marginal entropy help inspect collapse but do not provide a standalone guarantee of downstream usefulness. Likewise, improvements over one limited EEGNet adaptation cannot establish that the learned cross-modal embedding is the source of the improvement. Input representation, optimization, parameter count and fusion all differ across some controls.

### 12.3 Reliability and robustness are distinct outcomes

Clean-validation temperature scaling lowered cross-modal DINO's ECE and Brier, but discrimination remained weak. Some noisy conditions even reduced calibration error while degrading class recovery. This can occur when confidence and accuracy move together or when outputs become more conservative. Therefore the paper reports all endpoints instead of labeling a lower ECE as an overall performance improvement.

The proposed score also needs interpretation safeguards. A robust deployment model should preserve useful absolute performance, not merely exhibit a small drop from a weak clean baseline. Requiring both CMRS and noisy balanced-accuracy evidence is one way to expose that problem. It does not make CMRS a validated universal reliability metric. Its sensitivity to the reference model, severity scale, artifact mixture and integration grid remains to be studied.

### 12.4 Threats to validity

Participant holdout evaluates new people within one small dataset. Known film stimuli, the availability of resting references and earlier test exposure limit generalization claims. Trial ratings are coarse self-reports and do not resolve temporal emotion changes within a film. A three-class mapping retains the middle rating and creates a different prediction task from binary label thresholds in much of the literature.

Noise is synthetic, injected after filtering and scaled relative to clean signal RMS across a modality. It does not model every channel-specific artifact, clock offset, missing sensor, saturation, reference-electrode problem or preprocessing failure. The clean baseline reference remains intact. The quality detector sees the same artifact families during training, making its follow-up favorable to known synthetic noise patterns.

Validation macro-F1 selects among a fixed number of checkpoints, and extensive tuning was not performed. Supplementary models have different representations and budgets. The cross-loss ablation changes centering policy, and capacity differs across fusion and unimodal models. No subject/film crossed bootstrap, label-shuffle study, leave-film-out evaluation or external cohort has been completed. Pairwise secondary intervals are unadjusted. These limits should accompany every result summary.

## 13. Reproducibility and validation evidence

The empirical source remains DREAMER.mat. The frozen joint study records dataset and source checksums, participant splits, models, seeds, label budgets and completion markers. Cached features, per-run training artifacts, prediction tensors, exploratory fusion and matched-reference outputs have SHA-256 manifests. The later statistics and report sources are archived. The current report is generated in a separate directory and leaves the sealed experimental package unchanged.

Independent checks compared all raw trial ratings with the derived labels, verified test identities, recomputed normalizers, reproduced validation temperature fitting and confirmed the selected checkpoint epoch. Of 36,924 metric rows, 1,428 were independently recomputed with scikit-learn and direct probability calculations. A separate scalar CMRS implementation reproduced −0.2783224099 percentage points. These checks reduce implementation-error risk within their coverage. They do not establish statistical superiority or absence of every possible bug.

**Table 16.** Saved validation evidence from analysis/checks.json and the final software-test log.

| Check | Verified count / outcome |
| --- | --- |
| Raw MATLAB trial labels | 414 |
| Completed seed/fold runs | 15 |
| Selected neural encoder-update checks | 420 |
| Validation calibration fits | 960 |
| Main metric rows | 36924 |
| Independently recomputed metric rows | 1428 |
| Train/test subject overlap | 0 |
| Software regression/integration suite | 45 passed |
| Reproduced clean joint predictions | 1,242 records, 414 trials repeated across 3 seeds |
| External validation | Not completed |

The study ran on CPU with three worker processes and one PyTorch thread per worker. The saved environment uses Python 3.13.5 and CPU PyTorch 2.15.0. The final successful test suite used the noninteractive Matplotlib Agg backend after a Windows Tk shutdown issue in an earlier invocation. That rendering issue did not change trained model weights or the empirical predictions. Full environment details remain in the frozen study. Additional document-rendering libraries were installed only to create and inspect this report.

## 14. Future work and scientific decision points

First, isolate the loss from centering by fixing the centering policy across a crossed ablation and keeping capacity and training draws matched. Second, measure representation alignment directly with trial-matched retrieval, shuffled-sensor controls and linear probes, while fitting choices on inner validation data. Third, compare raw-signal, spectral and pretrained EEG representations under equalized optimization budgets. These steps would distinguish a feature limitation from a fusion or objective limitation.

For robustness, evaluate unseen artifact mechanisms, realistic missingness, baseline corruption, raw-before-filter injection and measured motion/electrode failure recordings. Consider sensor quality inference trained on held-out artifact families. A new evaluation cohort or predeclared external dataset is necessary to test the post-primary quality-gating idea independently. Gating success against affected single-sensor experts should also be compared with static fusion and the clean opposite modality.

For generalization, use a leave-film-out or crossed participant/film design and a label-permutation control. Establish a separate deployment protocol when resting references are unavailable. For statistical claims, retain a small prospective primary endpoint set, address multiple secondary comparisons and quantify uncertainty from training and model selection. A state-of-the-art claim would require optimized matched implementations, protocol-compatible literature coverage and independent confirmation.

## 15. Conclusion

RoboDINO-Bio supplies a completed internal benchmark for a compact cross-modal self-distillation recipe on synchronized DREAMER EEG and ECG. It reports class coverage, probability reliability, paired synthetic corruption response and a proposed clean-adjusted robustness score. Cross-modal DINO achieved 35.17% macro-F1 and had no full-label single-class collapses, while the EEG-only SVM achieved 40.90%. The primary CMRS interval and absolute noisy-gain interval included zero. The study therefore does not establish improved DINO robustness or state-of-the-art performance. The later quality-gated SVM comparison is exploratory and requires independent confirmation. These results support an auditable research record and a concrete basis for better controlled follow-up experiments.

## Declarations and submission status

This manuscript reports the available implementation and completed experimental results. It is not a peer-reviewed article. Author names, affiliations, contributions, funding, competing interests, ethics statements, dataset-license compliance and the intended journal format must be supplied or reviewed by the research team. No external clinical validation was performed. No claim of established CMRS novelty, SOTA or DINO robustness superiority should be added without new evidence.

## References

[1] Katsigiannis S, Ramzan N. DREAMER. A Database for Emotion Recognition Through EEG and ECG Signals From Wireless Low-cost Off-the-Shelf Devices. IEEE Journal of Biomedical and Health Informatics 22(1), 98–107, 2018. DOI 10.1109/JBHI.2017.2688239. [Primary source](https://pubmed.ncbi.nlm.nih.gov/28368836/).

[2] Vaswani A et al. Attention Is All You Need. NeurIPS, 2017. [Primary source](https://research.google/pubs/attention-is-all-you-need/).

[3] Dosovitskiy A et al. An Image Is Worth 16x16 Words. Transformers for Image Recognition at Scale. ICLR, 2021. [Primary source](https://arxiv.org/abs/2010.11929).

[4] Caron M et al. Emerging Properties in Self-Supervised Vision Transformers. ICCV, 2021. [Primary source](https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf).

[5] Oquab M et al. DINOv2. Learning Robust Visual Features without Supervision. arXiv 2304.07193, 2023. [Primary source](https://arxiv.org/abs/2304.07193).

[6] Lawhern VJ et al. EEGNet. A compact convolutional neural network for EEG-based brain–computer interfaces. Journal of Neural Engineering, 2018. [Primary source](https://pubmed.ncbi.nlm.nih.gov/29932424/).

[7] Jiang W-B, Zhao L-M, Lu B-L. Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI. ICLR, 2024. [Primary source](https://proceedings.iclr.cc/paper_files/paper/2024/hash/47393e8594c82ce8fd83adc672cf9872-Abstract-Conference.html).

[8] Wang J et al. CBraMod. A Criss-Cross Brain Foundation Model for EEG Decoding. ICLR, 2025. [Primary source](https://proceedings.iclr.cc/paper_files/paper/2025/file/bbbd6d915cb90be21c1254a82d45cedd-Paper-Conference.pdf).

[9] Zhang D, Yuan Z, Chen J, Chen K, Yang Y. Brant-X. A Unified Physiological Signal Alignment Framework. KDD, 2024. [Primary source](https://yangy.org/works/brainnet/KDD24_BrantX.pdf).

[10] Baltrušaitis T, Ahuja C, Morency L-P. Multimodal Machine Learning. A Survey and Taxonomy. IEEE TPAMI, 2019. [Primary source](https://pubmed.ncbi.nlm.nih.gov/29994351/).

[11] Hendrycks D, Dietterich T. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR, 2019. [Primary source](https://arxiv.org/abs/1903.12261).

[12] Guo C, Pleiss G, Sun Y, Weinberger KQ. On Calibration of Modern Neural Networks. ICML, 2017. [Primary source](https://proceedings.mlr.press/v70/guo17a.html).

[13] Brier GW. Verification of Forecasts Expressed in Terms of Probability. Monthly Weather Review, 1950. [Primary source](https://viterbi-web.usc.edu/~shaddin/teaching/cs699fa17/docs/Brier50.pdf).

[14] Jain S, Wallace BC. Attention is not Explanation. NAACL, 2019. [Primary source](https://aclanthology.org/N19-1357/).

[15] Piho L. Signal processing and machine learning methods with applications in EEG-based emotion recognition. PhD thesis, University of Warwick, 2019. Section 4.3 and Table 4.12. [Primary source](https://wrap.warwick.ac.uk/id/eprint/151076/1/WRAP_Theses_Piho_2019.pdf).

[16] EmoDLNet. End-to-End Multi-Scale Spatio-Temporal Deep Learning for EEG-Based Emotion Recognition in Affective Human-Computer Interaction. Cognitive Computation, 2026. DOI 10.1007/s12559-026-10585-8. [Primary source](https://link.springer.com/article/10.1007/s12559-026-10585-8).

[17] Simeoni O et al. DINOv3. arXiv 2508.10104, first posted 2025. [Primary source](https://arxiv.org/abs/2508.10104).

## Appendix A. Artifact map and reproduction

All paths below are relative to RoboDINO_Bio/results/joint_dreamer_v1/. The source MATLAB file remains in the workspace root. Full original recordings are not redistributed with the report.

**Table A1.** Evidence files used to construct this manuscript.

| File | Purpose |
| --- | --- |
| protocol.json / trained.json | Design, source identity and training completion |
| analysis/clean.csv | All main clean means and intervals |
| analysis/classwise.csv | Class-wise precision, recall, F1 and confusion counts |
| analysis/curves.csv / all_metrics.csv | Artifact/severity curves and per-seed metrics |
| analysis/robustness.csv / primary.json | Primary and secondary robustness estimates |
| analysis/paired_clean.csv | Paired clean model contrasts |
| analysis/reliability_bins.npz | Reliability counts and confidence sums |
| analysis/attention.npz / attention.csv | Joint attention and fixed-target removal |
| analysis/checks.json / training_checks.csv | Independent audits and selected checkpoint updates |
| analysis/label_budgets.csv | Realized label fractions |
| exploratory_fusion/summary.csv | Post-primary gating results |
| matched_references/summary.csv | Supplementary EEGNet and GP results |
| predictions/ | Sealed logits and trial identities |
| tests.log / environment.txt | Final prior test run and training environment |

The final document bundle is produced by finalize_research_paper.py from the workspace root. All four formats use one canonical manuscript and the same frozen numerical tables. Figure raster versions are regenerated from the saved plotted data at 350 DPI, and vector PDFs are also supplied. The LaTeX source contains native equations. The Word file contains editable body text and tables, with high-resolution equation images to preserve the mathematical appearance across formats.

The model training, architecture and saved predictions are unchanged. A separate document-quality check verifies citations, numbering, source hashes, repeated paragraphs and manuscript text/table consistency. It also inspects PDF page boundaries and exported figure resolution. The recorded 45 model tests refer to the completed study and were not rerun for this document-only task. The final bundle includes the prior evidence and a separate rendering-environment record.

## Appendix B. All model label-budget results

Tables B1–B4 retain every main method and nominal label budget. They support secondary inspection without replacing the full-label primary endpoint. Performance differences across budgets are conditional on the fixed selection and optimization procedure.

**Table B1.** Nominal 10% training labels. Metrics are percentages except ECE and Brier.

| Method | Accuracy | Macro-F1 | Sensitivity | ECE | Brier |
| --- | --- | --- | --- | --- | --- |
| EEG supervised | 35.59 | 35.24 | 35.73 | 0.0407 | 0.6704 |
| EEG DINO | 33.98 | 33.51 | 33.91 | 0.0516 | 0.6707 |
| ECG supervised | 35.75 | 34.96 | 35.28 | 0.0468 | 0.6699 |
| ECG DINO | 35.27 | 34.48 | 34.98 | 0.0374 | 0.6665 |
| Joint supervised | 37.36 | 35.84 | 35.94 | 0.0275 | 0.6673 |
| Joint DINO | 35.67 | 34.16 | 34.52 | 0.0386 | 0.6675 |
| Joint cross-modal DINO | 36.55 | 35.51 | 35.72 | 0.0396 | 0.6659 |
| EEG logistic regression | 33.33 | 32.84 | 33.07 | 0.0465 | 0.6697 |
| EEG SVM | 37.28 | 34.44 | 35.01 | 0.0209 | 0.6662 |
| EEG random forest | 36.47 | 35.42 | 35.53 | 0.0378 | 0.6649 |
| ECG logistic regression | 36.15 | 34.94 | 35.05 | 0.0450 | 0.6692 |
| ECG SVM | 35.10 | 32.76 | 33.42 | 0.0289 | 0.6669 |
| ECG random forest | 35.67 | 33.92 | 34.09 | 0.0230 | 0.6669 |
| Joint logistic regression | 33.09 | 32.31 | 32.53 | 0.0447 | 0.6684 |
| Joint SVM | 35.67 | 31.62 | 32.95 | 0.0304 | 0.6663 |
| Joint random forest | 37.28 | 36.10 | 36.39 | 0.0234 | 0.6657 |
| Training majority | 43.72 | 20.28 | 33.33 | 0.0443 | 0.6559 |

**Table B2.** Nominal 25% training labels. Metrics are percentages except ECE and Brier.

| Method | Accuracy | Macro-F1 | Sensitivity | ECE | Brier |
| --- | --- | --- | --- | --- | --- |
| EEG supervised | 35.35 | 34.62 | 35.02 | 0.0219 | 0.6677 |
| EEG DINO | 33.17 | 32.33 | 32.67 | 0.0440 | 0.6699 |
| ECG supervised | 33.49 | 33.15 | 33.55 | 0.0367 | 0.6746 |
| ECG DINO | 34.06 | 33.46 | 33.89 | 0.0342 | 0.6727 |
| Joint supervised | 35.43 | 34.41 | 34.69 | 0.0328 | 0.6705 |
| Joint DINO | 35.59 | 34.91 | 35.38 | 0.0216 | 0.6689 |
| Joint cross-modal DINO | 34.54 | 33.60 | 33.74 | 0.0279 | 0.6677 |
| EEG logistic regression | 33.74 | 32.30 | 32.52 | 0.0478 | 0.6704 |
| EEG SVM | 35.75 | 34.48 | 34.90 | 0.0421 | 0.6706 |
| EEG random forest | 38.57 | 36.68 | 36.88 | 0.0553 | 0.6657 |
| ECG logistic regression | 33.98 | 32.68 | 32.79 | 0.0263 | 0.6704 |
| ECG SVM | 37.04 | 34.34 | 34.51 | 0.0275 | 0.6669 |
| ECG random forest | 35.10 | 32.93 | 33.05 | 0.0282 | 0.6703 |
| Joint logistic regression | 33.90 | 32.56 | 32.77 | 0.0451 | 0.6711 |
| Joint SVM | 35.43 | 33.96 | 34.32 | 0.0426 | 0.6698 |
| Joint random forest | 35.91 | 34.03 | 34.15 | 0.0303 | 0.6673 |
| Training majority | 43.72 | 20.28 | 33.33 | 0.0274 | 0.6573 |

**Table B3.** Nominal 50% training labels. Metrics are percentages except ECE and Brier.

| Method | Accuracy | Macro-F1 | Sensitivity | ECE | Brier |
| --- | --- | --- | --- | --- | --- |
| EEG supervised | 34.62 | 33.86 | 34.53 | 0.0432 | 0.6674 |
| EEG DINO | 36.15 | 35.10 | 35.65 | 0.0203 | 0.6645 |
| ECG supervised | 32.61 | 32.37 | 33.09 | 0.0473 | 0.6743 |
| ECG DINO | 33.57 | 33.17 | 34.06 | 0.0366 | 0.6711 |
| Joint supervised | 34.54 | 33.75 | 34.05 | 0.0359 | 0.6686 |
| Joint DINO | 35.27 | 34.22 | 34.51 | 0.0303 | 0.6677 |
| Joint cross-modal DINO | 35.91 | 35.06 | 35.42 | 0.0302 | 0.6663 |
| EEG logistic regression | 35.10 | 33.89 | 34.09 | 0.0313 | 0.6691 |
| EEG SVM | 37.84 | 36.83 | 37.27 | 0.0502 | 0.6678 |
| EEG random forest | 37.68 | 36.00 | 36.10 | 0.0329 | 0.6646 |
| ECG logistic regression | 32.61 | 31.69 | 31.91 | 0.0295 | 0.6688 |
| ECG SVM | 37.04 | 34.80 | 34.91 | 0.0107 | 0.6655 |
| ECG random forest | 35.59 | 32.61 | 32.82 | 0.0220 | 0.6709 |
| Joint logistic regression | 33.49 | 32.14 | 32.35 | 0.0474 | 0.6679 |
| Joint SVM | 37.36 | 35.62 | 35.92 | 0.0142 | 0.6672 |
| Joint random forest | 38.49 | 36.72 | 36.77 | 0.0324 | 0.6638 |
| Training majority | 43.72 | 20.28 | 33.33 | 0.0504 | 0.6573 |

**Table B4.** Nominal 100% training labels. Metrics are percentages except ECE and Brier.

| Method | Accuracy | Macro-F1 | Sensitivity | ECE | Brier |
| --- | --- | --- | --- | --- | --- |
| EEG supervised | 36.55 | 36.20 | 37.35 | 0.0403 | 0.6769 |
| EEG DINO | 35.99 | 35.48 | 36.82 | 0.0593 | 0.6779 |
| ECG supervised | 35.59 | 34.57 | 35.14 | 0.0312 | 0.6694 |
| ECG DINO | 34.70 | 34.03 | 34.55 | 0.0263 | 0.6676 |
| Joint supervised | 37.20 | 37.02 | 37.95 | 0.0227 | 0.6664 |
| Joint DINO | 36.47 | 36.19 | 37.28 | 0.0368 | 0.6672 |
| Joint cross-modal DINO | 35.35 | 35.17 | 36.26 | 0.0554 | 0.6722 |
| EEG logistic regression | 38.16 | 37.26 | 37.42 | 0.0410 | 0.6711 |
| EEG SVM | 41.06 | 40.90 | 41.53 | 0.0185 | 0.6617 |
| EEG random forest | 39.94 | 38.54 | 38.54 | 0.0462 | 0.6610 |
| ECG logistic regression | 31.16 | 30.06 | 30.56 | 0.0401 | 0.6688 |
| ECG SVM | 35.02 | 33.72 | 33.79 | 0.0256 | 0.6687 |
| ECG random forest | 36.80 | 34.43 | 34.52 | 0.0191 | 0.6661 |
| Joint logistic regression | 34.06 | 33.23 | 33.45 | 0.0434 | 0.6690 |
| Joint SVM | 39.37 | 38.83 | 39.16 | 0.0583 | 0.6705 |
| Joint random forest | 39.29 | 38.22 | 38.23 | 0.0249 | 0.6615 |
| Training majority | 43.72 | 20.28 | 33.33 | 0.0007 | 0.6573 |
