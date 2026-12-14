# Understand the transformer, DINO, and the EEG explanations

**Implementation audit:** a frozen-teacher flag prevented encoder updates in the old compact pilot. Its maps still describe that saved classifier, but its label as encoder fine-tuning was incorrect. The corrected method and evaluation are documented in [RESEARCH_REPAIR_REPORT.md](RESEARCH_REPAIR_REPORT.md).

**DINO is not inherently self-explanatory.** We can inspect its attention and probe how inputs influence a trained classifier, but neither a bright attention patch nor an attribution map proves why a physiological process causes arousal. The new pilot has actual trained weights, predictions, attention maps, and input-removal results; these must be interpreted alongside its classification failures.

## 1. Start with the transformer

A transformer processes a sequence of vectors called tokens. Self-attention lets each token combine information from other tokens. Several attention heads compute different learned combinations in parallel; an MLP then transforms each token's features. Position information is added because attention alone does not specify sequence order. This is the central mechanism introduced in [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

For token features `X`, one head computes

\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\qquad
A=\operatorname{softmax}(QK^T/\sqrt{d_h}),\qquad H=AV.
\]

An entry `A[i,j]` is the attention weight used by query token `i` when combining the value of token `j`. It is an intermediate mixing coefficient. The final prediction also depends on value vectors, projections, residual paths, MLPs, later layers, and the classifier.

The original Vision Transformer divides images into patches, embeds them, and sends the sequence through transformer encoder blocks. We adapt that idea to **one-dimensional EEG patches**, rather than assuming EEG is an RGB image. See [An Image is Worth 16×16 Words](https://arxiv.org/abs/2010.11929).

![Real EEG and its token layout](RoboDINO_Bio/results/eeg_explainability_pilot/study_diagrams/01_eeg_tokenization.png)

## 2. The layers in this project's EEG transformer

For one four-second window, EEG has shape **14 channels × 512 samples**, sampled at 128 Hz. Each channel is divided into eight half-second patches of 64 samples. The channel/time layout therefore produces **112 signal tokens**. A learned CLS token gives 113 tokens in total. Flattening is channel-major: all eight patches of channel 0, then channel 1, and so on.

| Stage | Earlier notebook model | Newly trained CPU pilot | Purpose |
|---|---|---|---|
| Patch projection | 64 → 192 | 64 → 32 | Convert raw patch samples into learned features |
| Learned embeddings | Channel, patch position, modality | Same kinds | Identify where and when a token originated |
| CLS token | 192 features | 32 features | Produce a window-level summary |
| Encoder blocks | 6 | 2 | Repeated attention and nonlinear feature transformation |
| Heads per block | 6 | 2 | Parallel attention operations; no predefined physiological meaning |
| Features per head | 32 | 16 | Query/key/value dimension within a head |
| MLP within each block | 192 → 768 → 192 | 32 → 64 → 32 | Nonlinear transformation of token features |
| Final LayerNorm | Yes | Yes | Normalize the final token features |
| Supervised readout | Three-class head | Projection plus three-class head | Predict low, mid, or high arousal |

The notebook's blocks use pre-normalization:

```text
x → LayerNorm → multi-head self-attention → add x
  → LayerNorm → Linear → GELU → Linear → add residual
```

The CPU pilot has **21,219 classifier parameters**. It deliberately uses a smaller encoder than the historical Kaggle model and is a separate experiment. DINO itself does not prescribe a fixed number of layers: the chosen backbone determines the depth.

## 3. DINO trains this architecture without class labels

DINO uses a student and a teacher to learn consistent representations from different augmented views of the same example. The teacher receives no gradient; its weights follow an exponential moving average of the student. A self-supervised projection head produces a distribution over learned output dimensions. After pretraining, a labeled downstream task uses the learned encoder. The original paper also observed image-related structure in self-supervised ViT attention; this observation does not establish an equivalent physiological interpretation for EEG. [DINO paper](https://arxiv.org/abs/2104.14294)

In this EEG implementation:

1. Produce two views by small amplitude changes and additive noise, preserving temporal alignment.
2. Pass each view through the student and teacher EEG encoder.
3. Apply the prototype head. Its **1,024 outputs are not 1,024 emotion classes**.
4. Subtract a running center from teacher logits and apply a temperature; apply a separate temperature to student logits.
5. Match teacher and student distributions across different views with cross-entropy.
6. Update student parameters by gradients and teacher parameters by EMA.

\[
p_t=\operatorname{softmax}((z_t-c)/\tau_t),\quad
p_s=\operatorname{softmax}(z_s/\tau_s),\quad
L=-\sum_k p_{t,k}\log p_{s,k},
\]

\[
\theta_t\leftarrow m\theta_t+(1-m)\theta_s.
\]

The teacher center adjusts its output distribution, sharpening changes its concentration, and EMA smooths its evolution. These mechanisms address different stability concerns; none guarantees useful downstream EEG features. Log teacher entropy and feature variation as well as downstream performance. The [official DINO training implementation](https://raw.githubusercontent.com/facebookresearch/dino/main/main_dino.py) provides the reference training mechanics and schedules.

The historical notebook uses a three-linear-layer projection MLP. The new research/pilot implementation uses a smaller two-linear-layer MLP followed by a cosine prototype layer. Both are DINO-style adaptations; the CPU pilot uses two full-window views and is not an exact reproduction of the original image multi-crop recipe. The [official backbone implementation](https://raw.githubusercontent.com/facebookresearch/dino/main/vision_transformer.py) is useful for comparing its encoder and projection-head choices with ours.

![DINO training and transformer layers](RoboDINO_Bio/results/eeg_explainability_pilot/study_diagrams/02_dino_and_transformer_layers.png)

**The comparison is ViT trained from scratch versus the same ViT initialized from DINO.** DINO is not another architectural layer to apply after ViT. For arousal prediction, the SSL prototype head is discarded and a three-class classifier is trained with labels.

These weights are learned from EEG. Image-pretrained DINO weights are not used as if their RGB image patch embedding were already compatible with a 14-channel one-dimensional EEG input.

## 4. What each visualization explains

| Visualization or probe | What it measures | What it does not establish |
|---|---|---|
| CLS attention by head | How that head mixes signal-token information into the CLS token | Class-specific contribution or physiological importance |
| Attention by encoder block | How attention patterns vary across depth | That a particular layer has a predefined biological function |
| Attention rollout | Approximate token mixing through residual attention paths | Exact network attribution; it omits other transformations |
| Signed integrated gradients | Contribution to a fixed predicted-class logit relative to a zero baseline | Baseline-independent importance or biological causality |
| Channel replacement | Change in the fixed target's probability when a channel becomes its normalized training mean | A channel's universal necessity; other channels may be redundant |
| Frequency-band removal | Change after removing a frequency band from the input | That this band physiologically causes the emotional state |
| Randomized classifier-head probe | Whether attribution changes after replacing the trained final linear layer | A complete explanation-validation protocol |

Attention alone can be misleading as an explanation; the classic [Attention is not Explanation](https://aclanthology.org/N19-1357/) study demonstrates this concern in NLP models. It motivates validation here, rather than serving as a theorem about every EEG transformer.

Our rollout averages heads, adds identity residual connections, row-normalizes, and multiplies successive matrices. It is based on the approach studied in [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928). Displayed signal-token weights are conditioned on signal tokens after removing CLS self-attention; unnormalized arrays are also saved.

Integrated gradients follows a path from zero to the actual normalized input, keeping the explained class fixed throughout. A zero input corresponds to the training normalization mean, not necessarily zero physical voltage. The implementation uses Gauss–Legendre integration and refines it until the completeness residual meets a tolerance or the maximum number of steps is reached. The residual is saved with each example. [Integrated Gradients paper](https://arxiv.org/abs/1703.01365)

The figures explain the final fine-tuned classifier. Separate teacher attention figures describe the encoder before supervised fine-tuning and therefore carry no class-specific interpretation.

## 5. “Why is this factor important, and why is another not?”

First specify the factor and the claim. A channel, time patch, frequency band, architecture setting, and pretraining component require different tests.

For a **particular input channel or time interval**, look for agreement between attention, signed attribution, and controlled removal. A positive removal score means removing that input lowered the original target's probability. A negative score means removing it increased the probability. A small score means little effect under that particular intervention; it does not prove the input is globally irrelevant.

For a **frequency band**, inspect the band-removal result across held-out subjects, not just one chosen window. Redundancy, correlated channels, artificial replacement inputs, and preprocessing can change the conclusion. The pilot's channel and band removal scores use raw, uncalibrated classifier probabilities and retain a fixed target class.

For a **model component**, use a retraining ablation. Examples include removing channel embeddings, changing patch size, disabling DINO centering, replacing DINO with scratch initialization, or setting the cross-modal loss weight to zero. Compare downstream discrimination, calibration, and feature-collapse diagnostics using the same subject splits and budgets. An attention image cannot answer whether six layers are better than two.

An attractive heatmap is especially weak evidence when a classifier fails. The pilot DINO classifier predicts only the high-arousal class; its attention cannot substantiate a claim that it has learned distinct low/mid/high physiological mechanisms.

## 6. Metrics and their interpretation

For class `k`, treat that class as positive and all other classes as negative:

\[
\mathrm{Sensitivity}_k=\frac{TP_k}{TP_k+FN_k},\qquad
\mathrm{Specificity}_k=\frac{TN_k}{TN_k+FP_k}.
\]

Sensitivity is recall. Macro sensitivity averages class recalls and equals balanced accuracy here. Macro specificity averages the three one-versus-rest specificities. Macro-F1 averages the three class F1 values; accuracy measures the overall fraction correct. Undefined class recall is not evidence of zero biological relevance.

Under balanced random three-class guessing, expected sensitivity is about 33.33% and specificity about 66.67%. Thus a specificity near 67% is not evidence of strong classification. Class-wise reports and confusion matrices are essential.

The actual pilot results and figures are in [EEG_PILOT_RESULTS.md](EEG_PILOT_RESULTS.md). They are from one seed and one subject-disjoint fold, not a publication-ready comparison or evidence of a statistically established pretraining benefit.

## 7. Reading and reproduction

Read the papers in this order: transformer → ViT → DINO → attention limitations → rollout → integrated gradients. Then inspect the project's `SignalEncoder`, `CrossModalDINO`, and `ResearchClassifier` definitions alongside the diagrams.

To run a new corrected compact exploratory experiment (saved separately from the historical faulty pilot):

```powershell
.\.venv\Scripts\python.exe run_eeg_study.py
```

To regenerate its explanations from saved weights without retraining:

```powershell
.\.venv\Scripts\python.exe explain_saved_eeg_study.py
```

Outputs remain inside `RoboDINO_Bio/results/eeg_explainability_pilot/`. Metadata saves the exact subject IDs, normalization, dataset and encoder checksums, architecture, epoch counts, calibration, and numerical attribution diagnostics. The two workflows use the same data, label budget, classifier capacity, and batch order, but the configured backbone learning rate is lower for pretrained fine-tuning (0.0002 versus 0.001 from scratch); the classifier-head learning rate is 0.001 for both. Consequently this is a comparison of two training recipes, not an isolation of initialization as the only changed factor.

The paragraph above describes the historical pilot. Corrected exploratory runs now default to `RoboDINO_Bio/results/eeg_corrected_study/`, unfreeze the DINO encoder, and use matched backbone learning rates. The completed five-fold/three-seed trial-level evaluation and its limitations are in [RESEARCH_REPAIR_REPORT.md](RESEARCH_REPAIR_REPORT.md); those results must not be pooled with the historical window-level pilot.
