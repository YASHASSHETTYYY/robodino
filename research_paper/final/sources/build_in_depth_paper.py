"""Build a source-grounded manuscript and typeset PDF from frozen study outputs."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import html
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path.cwd()/'.cache'/'matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path('RoboDINO_Bio/results/joint_dreamer_v1')
OUT=Path('RoboDINO_Bio/research_reports/in_depth_paper')
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'figures').mkdir(exist_ok=True)
M=ROOT/'analysis'
CROSS='joint_cross_dino'
C=pd.read_csv(M/'clean.csv')
FULL=C[C.budget==100].set_index('model')
R=pd.read_csv(M/'robustness.csv')
K=pd.read_csv(M/'classwise.csv')
P=pd.read_csv(M/'paired_clean.csv')
F=pd.read_csv(ROOT/'exploratory_fusion/summary.csv')
REF=pd.read_csv(ROOT/'matched_references/summary.csv')
protocol=json.loads((ROOT/'protocol.json').read_text())
names={'eeg':'EEG','ecg':'ECG','joint':'Joint','scratch':'supervised','dino':'DINO',
       'cross':'cross-modal','lr':'logistic regression','svm':'SVM','rf':'random forest'}
def name(k):return 'Training majority' if k=='majority' else ' '.join(names.get(v,v) for v in k.split('_'))
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(map(str,row))+' |' for row in rows])+'\n'
def ci(row,key,digits=2):
    return f'{row[key]:.{digits}f} [{row[key+"_lo"]:.{digits}f}, {row[key+"_hi"]:.{digits}f}]'
parts=[]
def add(text):parts.append(text.strip()+'\n')
def eq(n,latex,meaning):
    add('$$\n'+latex+'\n$$\n\n**Equation '+str(n)+'.** '+meaning)
def fig(n,filename,caption):
    add(f'![Figure {n}]({filename})\n\n**Figure {n}.** {caption}')

def plot_figures():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    palette=['#087f8c','#3856a6','#b45c24','#666666']
    def save(fig,n):
        fig.savefig(OUT/f'figures/figure_{n}.png',dpi=220,bbox_inches='tight')
        fig.savefig(OUT/f'figures/figure_{n}.pdf',bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.1))
    ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
    def box(x,y,w,h,s,color='#eaf3f7'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',facecolor=color,edgecolor='#38617a'))
        ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=9)
    box(.1,3.2,1.7,1,'DREAMER\nEEG + ECG')
    box(2.2,3.2,2,1,'Filter, final 60 s\n10 aligned windows')
    box(4.6,3.2,2.1,1,'Log spectral features\nresting-reference subtraction')
    box(7.1,3.2,2.5,1,'Training-only normalization\nEEG tokens 10 × 112\nECG tokens 10 × 18')
    for x in (1.85,4.25,6.75):ax.annotate('',xy=(x+.3,3.7),xytext=(x,3.7),arrowprops={'arrowstyle':'->'})
    box(1,1.3,2.3,1.1,'Student + EMA teacher\n24-dimensional encoders\nshared 128 prototypes')
    box(3.9,1.3,2.3,1.1,'Cross-modal distillation\n+ joint cross-attention\ntraining participants only')
    box(6.8,1.3,2.6,1.1,'Fine-tune / select / calibrate\nheld-out participant tests\npaired corruption benchmark')
    ax.annotate('',xy=(2.1,2.5),xytext=(8.3,3.1),arrowprops={'arrowstyle':'->','connectionstyle':'arc3,rad=.08'})
    for x in (3.35,6.25):ax.annotate('',xy=(x+.45,1.85),xytext=(x,1.85),arrowprops={'arrowstyle':'->'})
    ax.text(5,.35,'All examples in a film trial share one arousal label. Test people have an unlabeled resting reference.',ha='center',fontsize=9)
    save(fig,1)
    selected=['eeg_svm','joint_svm','joint_rf','joint_scratch','joint_dino','eeg_dino',CROSS,'ecg_dino','majority']
    fig,ax=plt.subplots(figsize=(8,4.2))
    for i,m in enumerate(selected):
        r=FULL.loc[m];col=palette[0] if m==CROSS else palette[1]
        ax.plot([r.macro_f1_lo,r.macro_f1_hi],[i,i],color=col,lw=2)
        ax.plot(r.macro_f1,i,'o',color=col)
    ax.set(yticks=range(len(selected)),yticklabels=list(map(name,selected)),xlabel='Macro-F1 (%)',ylim=(8.6,-.6))
    ax.grid(axis='x',alpha=.2);fig.tight_layout();save(fig,2)
    from joint_predict import MODELS
    cms=np.load(M/'clean_confusions_100.npy')
    fig,axes=plt.subplots(1,3,figsize=(9,3.2))
    for ax,m in zip(axes,[CROSS,'joint_scratch','eeg_svm']):
        cm=cms[:,MODELS.index(m)].mean(0);v=100*cm/cm.sum(1,keepdims=True)
        ax.imshow(v,vmin=0,vmax=70,cmap='Blues')
        for i,j in np.ndindex(3,3):ax.text(j,i,f'{v[i,j]:.1f}',ha='center',va='center',color='white' if v[i,j]>40 else 'black')
        ax.set(xticks=range(3),yticks=range(3),xticklabels=['Low','Mid','High'],yticklabels=['Low','Mid','High'],
               xlabel='Predicted',title=name(m).replace('cross-modal','cross'))
    axes[0].set_ylabel('Reported arousal');fig.tight_layout();save(fig,3)
    curves=pd.read_csv(M/'curves.csv').query('budget==100')
    models=[CROSS,'joint_scratch','eeg_dino','ecg_dino']
    fig,axes=plt.subplots(3,3,figsize=(9,7))
    for i,(field,factor) in enumerate([('balanced_accuracy',100),('ece',1),('brier',1)]):
        for j,scenario in enumerate(['eeg','ecg','both']):
            ax=axes[i,j]
            for k,m in enumerate(models):
                d=curves[(curves.model==m)&curves.scenario.isin(['clean',scenario])].groupby('severity')[field].mean()
                ax.plot(d.index,d*factor,'o-',ms=3,color=palette[k],label=name(m))
            ax.grid(alpha=.2)
            if not j:ax.set_ylabel(['Balanced accuracy (%)','ECE','Brier score'][i])
            if not i:ax.set_title(scenario.upper()+' contamination')
            if i==2:ax.set_xlabel('Severity')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=2,fontsize=9)
    fig.tight_layout(rect=(0,0,1,.92));save(fig,4)
    bins=np.load(M/'reliability_bins.npz')['values'][:,3,:,MODELS.index(CROSS),0]
    cnt=bins[:,0].sum(0);hit=bins[:,1].sum(0);conf=bins[:,2].sum(0);valid=cnt>0
    fig,axes=plt.subplots(1,2,figsize=(8,3.1))
    axes[0].plot([0,1],[0,1],'--',color='gray')
    axes[0].plot(conf[valid]/cnt[valid],hit[valid]/cnt[valid],'o-',color=palette[0])
    axes[0].set(xlim=(0,1),ylim=(0,1),xlabel='Mean calibrated confidence',ylabel='Observed accuracy',title='Pooled diagnostic reliability')
    axes[1].bar(np.arange(15)/15+1/30,cnt,width=.055,color=palette[1])
    axes[1].set(xlabel='Confidence bin',ylabel='Prediction count across seeds',title='Confidence-bin exposure')
    fig.tight_layout();save(fig,5)
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),gridspec_kw={'width_ratios':[1,1.2]})
    d=R.query('budget==100 and model==@CROSS and reference=="dino" and artifact=="all"')
    for i,r in enumerate(d.itertuples()):
        axes[0].plot([r.degradation_advantage_lo,r.degradation_advantage_hi],[i,i],color=palette[0])
        axes[0].plot(r.degradation_advantage,i,'o',color=palette[0])
    axes[0].axvline(0,color='gray',ls='--');axes[0].set(yticks=range(3),yticklabels=['EEG noise','ECG noise','Pooled'],xlabel='CMRS (percentage points)',title='Primary paired intervals')
    att=pd.read_csv(M/'attention.csv').removal_drop_pp.to_numpy().reshape(2,10)
    im=axes[1].imshow(att,aspect='auto',cmap='Blues',vmin=0,vmax=.3)
    axes[1].set(yticks=[0,1],yticklabels=['EEG','ECG'],xticks=range(10),xticklabels=list(range(60,0,-6)),xlabel='Window start before film end (s)',title='Fixed-class probability drop (pp)')
    fig.colorbar(im,ax=axes[1],fraction=.04);fig.tight_layout();save(fig,6)

add('''# RoboDINO-Bio
## Cross-modal self-distillation for joint EEG–ECG arousal representation learning and an internal robustness–reliability benchmark

Research-paper-style technical manuscript • 12 December 2026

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

This is a targeted, source-verified review, not a systematic review or an exhaustive leaderboard. Foundational papers, physiological alignment work and selected DREAMER comparisons were consulted on 12 December 2026. Sources were chosen for architectural relevance and protocol clarity. Numeric comparisons across tasks are excluded from direct ranking when class definitions, participant separation or reporting units differ. Table 14 later documents those distinctions.
''')
add('''## 3. Dataset, task and preprocessing

### 3.1 Dataset identity and annotation unit

The sole empirical dataset is the local DREAMER.mat recording [1]. A SHA-256 checksum identifies the input in the data manifest. It contains 23 participants and 18 film trials per participant. EEG has 14 channels sampled at 128 Hz, and ECG has two channels at 256 Hz. Raw stimulus lengths were checked for a 2:1 sample ratio in all subject/trial pairs. Labels belong to the complete film trial, and the ten retained windows inherit the same label.

Treating those windows as ten independent emotion annotations would inflate the apparent sample size. The independent reporting unit in this study is therefore the subject/trial pair. Repeated seeds yield repeated predictions for those same pairs, not additional participants.

**Table 1.** Three-class arousal mapping and trial support per seed.
''')
add(table(['Reported rating','Class index','Class','Trials'],[['1–2',0,'Low',114],['3',1,'Mid',119],['4–5',2,'High',181],['All','—','Total',414]]))
eq(1,r'y(r)=\left\{0\ (r\leq2),\quad 1\ (r=3),\quad 2\ (r\geq4)\right\}',
   'Arousal-label mapping for valid integer DREAMER ratings r in {1, 2, 3, 4, 5}.')
add('''### 3.2 Filtering and equal trial duration

Each entire recording is filtered with a fourth-order 0.5–45 Hz Butterworth bandpass using forward/backward filtering. The final 60 seconds are retained and divided into ten nonoverlapping six-second windows. At 128 Hz an EEG window has 768 samples per channel. At 256 Hz an ECG window has 1,536 samples per channel. The resting-reference recording undergoes the same preprocessing.

Equal duration removes direct recording-length information from model input. It does not remove film-specific stimulus signatures, since the same film set occurs across people. Forward/backward filtering also uses future samples and is suitable for this offline experiment. Real-time deployment would require a causal preprocessing implementation and a fresh evaluation.

### 3.3 Spectral and periodicity features

A Hann window precedes the real FFT used for band powers. For EEG, seven bands cover 0.5–4, 4–8, 8–13, 13–20, 20–30, 30–45 and 45–63 Hz. Each channel also contributes log variance, giving 14 × 8 = 112 features. For ECG, six bands cover 0.5–2, 2–5, 5–10, 10–20, 20–40 and 40–63 Hz. Log variance and two periodicity summaries give 2 × 9 = 18 features.

The periodicity summaries derive from inverse-FFT autocorrelation after retaining 5–32 Hz spectral energy. The maximum normalized autocorrelation and its lag over approximately 0.38–1.45 seconds supply a peak-strength proxy and a rate proxy. These are not validated R-peak detections, beat-to-beat intervals or long-term HRV estimates. The implementation uses circular FFT autocorrelation. Its limitations should accompany any physiological interpretation.

The clean 45–63 Hz feature has little signal after low-pass filtering. It can nevertheless respond to the simulated 50/60 Hz residual interference injected after filtering. Thus the noise experiment measures sensitivity to contamination that reaches feature extraction, rather than the ability of the original filter to suppress raw sensor interference.
''')
eq(2,r'\phi_b(x)=\log\left(10^{-8}+|I_b|^{-1}\sum_{k\in I_b}|\mathcal{F}(w x)_k|^2\right)',
   'Log band feature. I_b contains FFT bins in a band and w is the Hann window. The expression describes the implemented mean FFT power and is not a claim of an absolute calibrated PSD.')
add('''### 3.4 Resting reference and training-only standardization

For each trial and modality, the mean feature vector from the associated resting recording is subtracted from every stimulus window. Training-participant stimulus features then determine the feature-wise mean and standard deviation. Standard deviations are floored at 10⁻⁵ and the standardized values are clipped to [−5, 5]. No test labels enter these transformations.

The test participant's own unlabeled resting recording is used. Availability of this reference is an explicit deployment assumption. The experiment therefore cannot establish performance in a setting without a resting reference. Contamination is applied to stimulus windows while the reference remains clean, which is an additional robustness assumption.
''')
eq(3,r'\widetilde{f}_{i,t}^{m}=\mathrm{clip}\left((\phi(x_{i,t}^{m})-\overline{\phi(b_i^m)}-\mu_{\rm train}^{m})/\sigma_{\rm train}^{m},-5,5\right)',
   'Baseline-referenced standardized features for trial i, window t and modality m. Training statistics are computed separately inside each fold.')
fig(1,'figures/figure_1.png','Implemented data and model workflow. The resting reference and spectral feature extraction are part of the evaluated recipe. All SSL training uses training participants only, followed by clean validation selection and outer-test evaluation.')
add('''## 4. Architecture and cross-modal learning

### 4.1 Encoders and token geometry

EEG and ECG use distinct input projections because their feature dimensions differ. Each maps a window to 24 dimensions, adds a learned temporal position and applies one pre-normalized transformer encoder block with two attention heads, a 48-unit feed-forward expansion, GELU activation and zero encoder dropout. A final layer normalization precedes mean pooling. A modality projection applies another layer normalization and a 24-to-24 linear layer.

The encoder has no class token. Its summary is a mean over available temporal tokens. Local crops retain aligned EEG and ECG window positions, and positional offsets preserve their original location in the ten-window sequence. This prevents the local view from losing its temporal identity while keeping both sensors synchronized.

**Table 2.** Dimensions and downstream classifier parameter counts. Prototype heads used only during pretraining are excluded from downstream counts.
''')
add(table(['Component','EEG','ECG','Joint'],[['Input sequence','10 × 112','10 × 18','Both streams'],['Embedding width',24,24,24],['Encoder blocks / heads','1 / 2','1 / 2','1 per stream / 2'],['Feed-forward width',48,48,'48 per stream'],['Classifier parameters','8,595','6,339','20,931'],['Prototype outputs','128','128','128 shared']]))
eq(4,r'\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\left(QK^{\mathsf{T}}/\sqrt{d_k}\right)V',
   'Scaled dot-product attention within each two-head encoder and cross-attention module. The total 24-dimensional width is divided across two heads.')
add('''### 4.2 Bidirectional fusion

The pooled EEG query attends to ECG tokens, and the pooled ECG query attends to EEG tokens. Each cross-attention result is added to the projected summary for its query modality. The two resulting 24-dimensional vectors are concatenated, layer-normalized and linearly mapped to a 24-dimensional joint representation. A dropout layer with probability 0.1 and a linear three-class head form the downstream classifier.

The EEG-only and ECG-only controls expose their own projected representation. Joint variants share the same architecture. Joint and unimodal models differ in parameter count, so performance differences between them cannot isolate fusion from model capacity. A capacity-matched control was not evaluated.
''')
eq(5,r'h_J=W_F\mathrm{LN}\left([h_E+\mathrm{MHA}(\bar{e},C,C)\ ;\ h_C+\mathrm{MHA}(\bar{c},E,E)]\right)+b_F',
   'Fusion uses raw pooled encoder queries, encoded token matrices E and C, projected summaries h_E and h_C, and a learned fusion projection.')
add('''### 4.3 Shared prototypes and teacher distributions

The shared head maps a 24-dimensional feature through a 24→48→128 MLP with GELU. The 128-dimensional bottleneck and each of 128 learned prototype rows are L2-normalized before their dot product. The teacher head initially copies the student head. A teacher output is centered and divided by temperature 0.04 before softmax. The student uses temperature 0.1.

Only student parameters receive gradients. Teacher encoder and prototype parameters follow an exponential moving average. Over 16 epochs the implemented teacher momentum is 0.94 + 0.059e/16 for zero-based epoch e. Its last value is approximately 0.99531, so the implementation approaches but does not reach 0.999 during this schedule. The center momentum is 0.9. Prototype gradients are disabled for the first pretraining epoch.
''')
eq(6,r'p_{T,k}^{m}=\mathrm{softmax}_k((g_T(h_T^m)-c)/0.04),\qquad p_{S,k}^{m}=\mathrm{softmax}_k(g_S(h_S^m)/0.1)',
   'Teacher and student prototype probabilities. Teacher probabilities are detached from backpropagation.')
eq(7,r'\theta_T\leftarrow a_e\theta_T+(1-a_e)\theta_S,\quad a_e=0.94+0.059e/16,\quad c\leftarrow0.9c+0.1\overline{g_T}',
   'Actual epoch-wise EMA and center updates. The center receives unsharpened teacher logits selected according to the experimental arm.')
add('''### 4.4 Global views, aligned local crops and objective

Each training trial generates two global views and one five-window local view. A per-example amplitude multiplier sampled uniformly from [0.8, 1.2] and additive Gaussian noise with standard deviation 0.05 act on standardized features. These augmentations are feature-space perturbations. They are distinct from the waveform-level evaluation artifacts. The local offset is shared across modalities.

For each global teacher view, the student predicts that distribution from all other views. There are four valid teacher–student view pairs because each teacher excludes its identically indexed student global view and also supervises the local view. The joint loss averages cross-entropies for the joint representation. The cross-modal term averages EEG-teacher to ECG-student and ECG-teacher to EEG-student terms over those same four pairs. No contrastive negative pairs are used.
''')
eq(8,r'\mathcal{L}_{D}=|\mathcal{P}|^{-1}\sum_{(v,u)\in\mathcal{P}}H(p_T^{J,v},p_S^{J,u}),\quad H(p,q)=-\sum_{k=1}^{128}p_k\log q_k',
   'Joint same-output distillation over the valid teacher-global/student-global-or-local view pairs P.')
eq(9,r'\mathcal{L}_{X}=\frac{1}{2|\mathcal{P}|}\sum_{(v,u)\in\mathcal{P}}[H(p_T^{E,v},p_S^{C,u})+H(p_T^{C,v},p_S^{E,u})],\quad\mathcal{L}=\mathcal{L}_{D}+\lambda\mathcal{L}_{X}',
   'Cross-modal supervision with lambda = 1 in joint cross-modal DINO and lambda = 0 in the joint DINO control.')
add('''### 4.5 An important ablation qualification

The saved implementation changes centering inputs along with the cross-loss weight. For the zero-weight joint model, the center uses joint teacher logits. With a positive weight, it uses EEG, ECG and joint teacher logits. Thus the difference between these two arms combines the explicit loss and this centering-policy change. It should not be described as a pure one-factor causal estimate of the cross-loss term. This does not alter the measured scores, but it limits interpretation of the ablation.

The common prototype head provides common output coordinates. This encourages predictive alignment across modalities, without proving a physiologically meaningful embedding geometry. Retrieval, representation similarity and alignment against temporally shuffled sensor pairs were not evaluated.
''')
add('''## 5. Experimental design and optimization

### 5.1 Participants, folds and nested label budgets

Each seed evaluates five archived subject-disjoint folds. Each participant occurs in exactly one outer test fold per seed. The seeds are 42, 43 and 44. The fold assignment is identical across seeds, so the seed variation reflects training randomness rather than different participant partitions. The fixed split file supplies subject identifiers and is checked against the protocol.

**Table 3.** Participant counts and held-out participant identifiers. Identifiers are zero-based indices in the local MATLAB extraction.
''')
add(table(['Fold','Train people','Validation people','Test people','Test identifiers'],
    [[f,len(s['train']),len(s['val']),len(s['test']),', '.join(map(str,s['test']))] for f,s in protocol['splits'].items()]))
add('''For each training class, a deterministic permutation orders trials. Taking the first ceil(bn_c) trials yields nested label budgets b of 0.10, 0.25, 0.50 and 1.00. Ceiling gives every class labeled examples at low budgets. It also makes the actual fractions slightly higher than requested. All neural and classical models share the same selected trials. SSL still uses all training trials without arousal labels, and validation-label cost is additional.

### 5.2 Optimization and model selection

Pretraining uses AdamW with learning rate 0.001 and weight decay 0.01. Each epoch splits a random trial permutation into four chunks, so batch size depends on the fold. The local joint runner uses an epoch-dependent EMA schedule and a constant learning rate. It does not invoke the different cosine schedule defined in the older generic helper.

Fine-tuning uses 24 epochs of AdamW with learning rate 0.002 and weight decay 0.03. Two chunks of a training-trial permutation are processed per epoch. Inverse class-frequency weights and label smoothing 0.05 are applied in cross-entropy. Joint variants use the same sampled modality masks, setting EEG to its normalized mean with probability 0.1 or ECG to its normalized mean with probability 0.1. Every matched family is reseeded immediately before constructing its classifier and beginning its supervised sequence.

The checkpoint with the highest clean validation trial macro-F1 is selected. Equal-score ties retain the earlier checkpoint. Each selected encoder is compared with its starting weights. A nonzero L2 difference establishes that fine-tuning updated parameters, without establishing that the update improved generalization. Fine-tuning budgets are equal across neural arms, but the joint models receive different augmentation operations from unimodal controls because only joint models have modality dropout.

**Table 4.** Fixed main-study training settings.
''')
add(table(['Stage','Setting','Value'],[['SSL','Epochs / trial chunks','16 / 4 per epoch'],['SSL','AdamW LR / decay','0.001 / 0.01'],['SSL','Teacher / student temperature','0.04 / 0.1'],['SSL','Global / local views','2 / 1, local length 5'],['SSL','Prototype freeze','First epoch'],['Supervised','Epochs / trial chunks','24 / 2 per epoch'],['Supervised','AdamW LR / decay','0.002 / 0.03'],['Supervised','Class weighting / smoothing','Inverse training frequency / 0.05'],['Supervised','Selection','Clean validation macro-F1'],['Calibration','Selection set','Clean validation, never noisy test']]))
add('''### 5.3 Main and supplementary controls

EEG and ECG each have a supervised-from-scratch and a unimodal-DINO classifier. The joint architecture has supervised, zero-cross-loss DINO and cross-modal DINO arms. Classical controls comprise balanced logistic regression, balanced RBF SVM and balanced random forest for EEG, ECG and combined inputs. Their trial features concatenate temporal means and standard deviations. Classical standardization is fitted only to labeled training trials. The random forest has 64 trees and a minimum leaf size of two. The training-majority model uses the most prevalent labeled-training class and its training class prior for probabilities.

Supplementary EEGNet and Gaussian-process controls were added after primary test inspection. EEGNet follows the public EEGNet-8,2 design using temporal, depthwise spatial and separable convolutions [6]. It uses filtered raw EEG, ten epochs, one window per trial per epoch and validation selection every two epochs. Trial predictions average window probabilities. A fixed-RBF Gaussian-process classifier uses standardized EEG summary features without kernel optimization. Their compute budgets and representations differ from the transformer. No claim of faithful optimized-paper reproduction is made.

### 5.4 Registration and analysis chronology

The protocol and training-source hashes precede this study's outer-test prediction stage. All 15 runs completed before the prediction script evaluated the held-out people. Earlier DREAMER pilots had already exposed portions of the dataset, so the completed study remains internal validation. The full-label cross-modal robustness comparison is primary. Lower label budgets, many pairwise contrasts and artifact-specific components are secondary. The later quality-gated ensemble and supplementary reference controls are explicitly post-primary analyses.

## 6. Paired corruption benchmark

### 6.1 Disturbance construction

Five artifact settings are generated in waveform space after fixed filtering and before feature extraction. For every modality, trial, window, artifact and repeat, a digest-derived seed defines one realization shared across all methods. Severity scales that realization. Noise draws do not depend on model name or batch boundaries. The baseline reference remains clean. Every model therefore encounters the same disturbed sensor input for a given condition.

**Table 5.** Synthetic artifact settings. These approximate disturbance morphology without validating real-device failure distributions.
''')
add(table(['Artifact','Construction','Interpretive boundary'],[['Motion','Three smooth oscillatory bursts plus a contact-like step','Approximate transient disturbance'],['Electrode','Gaussian noise plus impulses on ceil(0.3C) channels','RMS normalized across all channels'],['Powerline 50 Hz','50 Hz sinusoid with random channel phase','Injected after the low-pass filter'],['Powerline 60 Hz','60 Hz sinusoid with random channel phase','Separate condition below Nyquist'],['Baseline wander','Random-phase sinusoid at 0.1–0.5 Hz','Short-window synthetic drift']]))
eq(10,r'x_s=x+s\,\mathrm{RMS}(x)\,\delta,\qquad\mathrm{RMS}(\delta)=2,\qquad s\in\{0,0.25,0.5,0.75,1\}',
   'Waveform perturbation scaling. RMS is over all channels and samples within the modality window, not per channel. Baseline recordings remain clean.')
eq(11,r'\mathrm{SNR}_{\rm dB}(s)=20\log_{10}(1/(2s)),\quad s>0',
   'Nominal energy ratio implied by the perturbation scaling. Severities 0.25, 0.5, 0.75 and 1 correspond to approximately +6.02, 0, −3.52 and −6.02 dB.')
add('''### 6.2 Conditions and benchmark scope

The three scenarios contaminate EEG alone, ECG alone or both sensors. Five artifacts, three repeats and four nonzero severities yield 180 nonzero conditions, plus one clean condition. At every condition, 17 methods are evaluated for each seed and label budget. The main metric table therefore has 3 × 4 × 17 × 181 = 36,924 rows. Each row evaluates the same 414 unique trial identities within a seed after combining outer test folds.

The intervention preserves alignment, arousal labels and trial identity. For a unimodal model whose sensor remains clean, logits are verified as unchanged. Simultaneous contamination tests loss of redundancy, while the primary CMRS uses only single-sensor conditions. Artifacts are applied before spectral extraction, and the spectral feature can react nonlinearly to increasing waveform noise. A monotonic decline in accuracy is not guaranteed. Clipping and an already weak predictor can also flatten apparent degradation.

## 7. Metrics, calibration and statistical analysis

### 7.1 Class-wise and aggregate discrimination

Confusion-matrix rows are true classes and columns predicted classes. For class k, TP, FP, FN and TN are one-vs-rest counts. Class-wise accuracy in this report means recall, which answers how many trials of a true class were identified correctly. Macro specificity averages one-vs-rest specificity and can remain high when discrimination is weak in a three-class task. Accuracy alone is especially vulnerable to class imbalance.
''')
eq(12,r'\mathrm{Recall}_k=\frac{TP_k}{TP_k+FN_k},\quad \mathrm{Precision}_k=\frac{TP_k}{TP_k+FP_k},\quad \mathrm{Specificity}_k=\frac{TN_k}{TN_k+FP_k}',
   'One-vs-rest class metrics. Precision/F1 with no predictions use zero in the saved implementation. All three true classes occur in the pooled evaluation.')
eq(13,r'\mathrm{BA}=\frac{1}{3}\sum_k\mathrm{Recall}_k,\quad F1_{\rm macro}=\frac{1}{3}\sum_k\frac{2TP_k}{2TP_k+FP_k+FN_k},\quad\mathrm{Accuracy}=\frac{\sum_kTP_k}{N}',
   'Balanced accuracy equals the macro sensitivity reported in the result tables. Percentage tables multiply these proportions by 100.')
add('''### 7.2 Probability calibration and loss

A positive temperature rescales logits without changing their argmax class. It is optimized on clean validation negative log likelihood and applied to clean and contaminated tests. ECE uses 15 equal-width confidence bins. Bin means compare maximum probability with classification correctness. Brier compares the entire three-class probability vector with the one-hot outcome. Raw and calibrated metrics are saved separately. ECE depends on binning and sample size, and a constant prior can have low ECE while making uninformative individual predictions [12,13].
''')
eq(14,r'p_{ik}(T)=\mathrm{softmax}_k(z_i/T),\quad T^*=\arg\min_{T>0}-\frac{1}{N_v}\sum_{i\in v}\log p_{i,y_i}(T)',
   'Clean-validation temperature scaling. The fitted scalar is fixed for every corruption condition of the corresponding model and budget.')
eq(15,r'\mathrm{ECE}=\sum_{b=1}^{15}\frac{|B_b|}{N}|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|,\quad\mathrm{Brier}=\frac{1}{N}\sum_i\sum_{k=1}^3(p_{ik}-\mathbf{1}[y_i=k])^2',
   'Confidence-bin calibration error and sum-over-classes multiclass Brier score. Brier lies in [0,2] under this convention. Empty ECE bins contribute zero.')
add('''### 7.3 Proposed Cross-Modal Robustness Score

Let J(s) be joint balanced accuracy and U(s) the affected unimodal balanced accuracy, expressed as proportions. The score compares their losses from clean performance across severity. It retains improvements under noise rather than clipping them. It is a signed percentage-point quantity, not a bounded retention percentage. The primary score averages five artifacts, two single-modality scenarios and paired repeats with equal condition weighting.
''')
eq(16,r'\mathrm{CMRS}_{a,m}=100\int_0^1\left([U_{a,m}(0)-U_{a,m}(s)]-[J_{a,m}(0)-J_{a,m}(s)]\right)\,ds',
   'CMRS v1 for artifact a and affected modality m. Trapezoidal integration uses the registered five-point grid. A positive score means the joint model loses less balanced accuracy.')
eq(17,r'\Delta_{\rm noisy}=\frac{100}{4}\sum_{s\in\{0.25,0.5,0.75,1\}}[J(s)-U(s)]',
   'Absolute noisy balanced-accuracy gain, subsequently averaged across artifacts, repeats and affected modalities. This helps expose weak models with little performance left to lose.')
add('''For a constant predictor, both clean and noisy balanced accuracy may stay at one-third, producing negligible degradation. A positive CMRS can still be misleading if clean accuracy is poor or the affected unimodal model is a weak reference. We therefore include absolute noisy balanced accuracy, training-majority performance and the opposite clean unimodal sensor as additional controls. Calibration remains a separate outcome rather than an arbitrarily weighted part of CMRS.

### 7.4 Participant-paired uncertainty

Point estimates average seed-specific metrics. For 5,000 bootstrap draws, the 23 participant identities are sampled with replacement. All trials and paired predictions belonging to a sampled person are retained together. For balanced accuracy, bootstrap trial weights are normalized within each true class before averaging correctness. Repeated seeds, conditions and trial windows do not create new independent participants.

The same participant draws are used for paired model contrasts. The 2.5th and 97.5th percentiles form the reported intervals. Models are not retrained in every draw, so these are conditional uncertainty intervals for the trained models and fixed split procedure. They do not capture the full uncertainty of model selection, architecture exploration or external deployment. Multiple secondary comparisons are unadjusted and should be interpreted descriptively. The primary decision requires both lower bounds to exceed zero, which was not observed.

## 8. Results

### 8.1 Clean discrimination

Table 6 reports every main method at full training labels. Each seed contributes one prediction for every subject/trial pair. None of the seven neural arms collapsed to a single predicted class in any full-label run. This differs from the earlier faulty frozen-encoder pilot and the separate raw-waveform v2 recipe. Those older results do not supply additional independent evidence for this study.

**Table 6.** Full-label clean results. Accuracy, macro-F1, sensitivity and specificity are percentages. Brackets give participant-bootstrap 95% intervals for macro-F1. Counts show single-class runs out of 15.
''')
add(table(['Method','Accuracy','Macro-F1 [95% CI]','Sensitivity','Specificity','Collapsed'],
    [[name(m),f'{r.accuracy:.2f}',ci(r,'macro_f1'),f'{r.balanced_accuracy:.2f}',f'{r.specificity:.2f}',int(r.collapsed_runs)] for m,r in FULL.iterrows()]))
add('''Cross-modal DINO achieved 35.35% accuracy and 35.17% macro-F1. The EEG-only SVM had the highest macro-F1 in the main comparison at 40.90%. The majority baseline achieved 43.72% accuracy, illustrating that a larger accuracy number can accompany weak balanced discrimination and zero class coverage for two classes. Cross-modal DINO's selected models covered multiple classes, but their trial predictions remained only weakly informative.

The paired macro-F1 difference between cross-modal DINO and joint supervised training was −1.85 points [−4.11, 0.47]. Its difference from zero-cross-loss joint DINO was −1.01 [−3.50, 1.38]. Against EEG SVM, the paired difference was −5.72 [−10.11, −1.09]. These contrasts do not support a useful incremental advantage from this cross-modal distillation recipe. They also do not isolate its loss from the centering-policy change described in Section 4.5.
''')
fig(2,'figures/figure_2.png','Clean macro-F1 and participant-bootstrap intervals for selected controls. All points use the full-label budget. The figure shows paired evaluation on the same trials and participants, with no selection of the best seed.')
add('''### 8.2 Class-wise errors and confusion matrices

Cross-modal DINO recalled 41.23% of low, 36.97% of mid and 30.57% of high arousal trials. Mid-class recovery is better than an all-high prediction rule, while the weak high-class recall still limits usefulness. Class differences can reflect label variability, feature limitations, imbalance correction and participant shifts. The experiment does not identify a physiological cause for those errors.

**Table 7.** Class-wise full-label cross-modal DINO metrics. Support is per seed. All metrics are percentages averaged over seeds.
''')
cl=K[(K.budget==100)&(K.model==CROSS)]
add(table(['True class','Support','Precision','Recall','F1','Specificity'],[[r.label,int(r.support),f'{r.precision:.2f}',f'{r.recall:.2f}',f'{r.f1:.2f}',f'{r.specificity:.2f}'] for r in cl.itertuples()]))
add('''**Table 8.** Cross-modal DINO mean confusion counts across the three seeds. Fractional counts arise from averaging the same 414-trial evaluation, without adding fictitious independent trials.
''')
add(table(['True / predicted','Low','Mid','High'],[[r.label,f'{r.pred_low:.2f}',f'{r.pred_mid:.2f}',f'{r.pred_high:.2f}'] for r in cl.itertuples()]))
fig(3,'figures/figure_3.png','Row-normalized confusion matrices for cross-modal DINO, joint supervised training and EEG SVM. Entries are class percentages. Rows correspond to reported arousal and columns to predictions. A strong diagonal would indicate good class recovery.')
add('''### 8.3 Label-budget behavior

The cross-modal DINO label-budget curve is not monotonic. Its macro-F1 at the nominal 10% budget was slightly higher than at the full budget, with broad overlapping intervals. This does not establish that fewer labels are intrinsically better. It can reflect training dynamics, checkpoint selection and the small trial population. The primary result remains the registered full-label comparison. Selecting the best budget after testing would turn it into a different exploratory model-selection exercise.

**Table 9.** Cross-modal DINO across the four nominal label budgets. All three seeds and all folds are retained.
''')
add(table(['Budget','Accuracy','Macro-F1 [95% CI]','Sensitivity','ECE','Brier'],
    [[f'{int(r.budget)}%',f'{r.accuracy:.2f}',ci(r,'macro_f1'),f'{r.balanced_accuracy:.2f}',f'{r.ece:.4f}',f'{r.brier:.4f}'] for _,r in C[C.model==CROSS].iterrows()]))
add('''### 8.4 Calibration and severity response

At full labels, clean cross-modal DINO ECE decreased from 0.1408 raw to 0.0554 calibrated. Brier decreased from 0.7126 to 0.6722, and NLL from 1.2128 to 1.1073. Temperature scaling changed probability confidence while leaving predicted class unchanged. The training-majority Brier was 0.6573, below cross-modal DINO. This is consistent with a prior predictor making conservative probability assignments and does not indicate useful personalized discrimination.

Under EEG-only contamination, cross-modal DINO balanced accuracy averaged approximately 34.13% across artifacts and nonzero levels. Under ECG-only contamination it averaged 36.00%. Its already limited clean performance and the nonlinear feature response make changes small and sometimes nonmonotonic. Figure 4 reports severity curves for discrimination, ECE and Brier together. Aggregation across five artifacts can conceal individual artifact behavior, which is retained in the CSV outputs.

**Table 10.** Raw and calibrated clean reliability metrics at full labels. NLL uses natural logarithms and lower is better for all three measures.
''')
add(table(['Model','Raw ECE','Cal. ECE','Raw Brier','Cal. Brier','Cal. NLL'],
    [[name(m),f'{FULL.loc[m].raw_ece:.4f}',f'{FULL.loc[m].ece:.4f}',f'{FULL.loc[m].raw_brier:.4f}',f'{FULL.loc[m].brier:.4f}',f'{FULL.loc[m].nll:.4f}'] for m in ['eeg_dino','ecg_dino','joint_scratch','joint_dino',CROSS,'eeg_svm','majority']]))
fig(4,'figures/figure_4.png','Severity response averaged across five artifacts, three paired noise realizations and three seeds. Clean validation temperatures remain fixed. Higher balanced accuracy and lower ECE/Brier are preferable. The curves characterize residual synthetic contamination reaching the feature extractor.')
fig(5,'figures/figure_5.png','Diagnostic reliability bins for clean full-label cross-modal DINO, pooled over the three seeds. Pooling gives 1,242 prediction records of 414 repeated trial identities. This plot is descriptive and does not treat those records as independent participants. Its pooled bin error need not equal the mean of seed-specific ECE values reported in Table 10.')
add('''### 8.5 Primary robustness hypothesis

CMRS was −0.28 percentage points [−2.97, 2.50]. Mean joint noisy balanced accuracy was 35.06%, compared with 34.79% for the affected unimodal DINO model. The paired absolute gain was 0.27 points [−2.76, 3.07]. Both intervals include zero and the registered primary criterion was not met. The result supplies no basis to claim that joint cross-modal DINO degrades more gracefully than its unimodal controls.

The EEG-only contamination CMRS was −0.13 [−2.85, 2.93], and the ECG-only component was −0.43 [−3.68, 2.65]. The gain against the other, clean unimodal DINO sensor was −0.62 [−2.36, 1.39]. This control is important because redundancy is useful only if fusion can retain or exceed the useful clean stream. Here that behavior was not established.

**Table 11.** Primary and related pooled single-sensor robustness comparisons. Units are percentage points. Clean-adjusted differences against joint controls are not defined as CMRS comparisons to an affected unimodal model.
''')
rr=R[(R.budget==100)&(R.scenario=='pooled')&(R.artifact=='all')]
add(table(['Joint method','Reference','Degradation advantage [CI]','Absolute noisy gain [CI]'],
    [[name(r.model),r.reference,ci(r,'degradation_advantage'),ci(r,'noisy_ba_gain')] for _,r in rr.iterrows()]))
add('''The main joint SVM had a positive absolute noisy gain of 1.96 points [0.53, 3.44] over its affected unimodal SVM controls. Its CMRS interval still included zero. This secondary finding illustrates why a positive absolute comparison and lower clean-adjusted degradation are different statements. The report preserves both outcomes rather than selecting whichever supports a preferred narrative.

## 9. Interpretation and attention visualization

### 9.1 What the saved model attends to

Before attribution, all 1,242 clean cross-modal trial predictions were reproduced from the 15 saved full-label checkpoints. Cross-attention describes the distribution of pooled ECG-query attention over EEG windows and the corresponding EEG-query attention over ECG windows. Mean weights were close to 10% for each of ten windows. These nearly uniform averages can conceal variation across people, trials, seeds and attention heads.

An attention weight is an internal aggregation coefficient, not a class-specific causal importance score. It ignores other paths through feature projections, residual connections and the classifier. The same attention pattern can accompany different predictions. A time window with high attention is therefore a candidate for further analysis, not a demonstrated physiological driver [14].

### 9.2 Controlled input replacement

The removal probe holds the original predicted class fixed and replaces a window or whole modality with zero in normalized feature coordinates, corresponding to the training mean after reference subtraction. It measures the drop in calibrated probability for that same class. Fixing the class prevents a changed argmax from changing the target of comparison.

Replacing all EEG features reduced this probability by 4.89 percentage points on average, compared with 2.23 points for ECG. Mean absolute changes were 6.56 and 4.05 points respectively. The signed average and the average absolute change answer different questions. Negative signed changes in individual examples mean removal increased the original class probability.

Input replacement can create unusual inputs and does not identify a unique explanation. It is a model-sensitivity probe under a specified baseline. It cannot establish causal importance in the human body. The current report supplies joint cross-attention and replacement analyses. Earlier integrated-gradients images belong to their original EEG checkpoints and are not reused as if they explain this new joint model.
''')
fig(6,'figures/figure_6.png','Left, paired CMRS intervals for the primary cross-modal DINO comparison. Every interval includes zero. Right, mean probability drop from replacing each six-second feature window while holding the target class fixed. Attention arrays and individual replacement scores are exported for further inspection.')
add('''## 10. Exploratory quality-aware fusion

### 10.1 Motivation and data use

After the primary result showed no robustness advantage, a follow-up estimated sensor quality from standardized trial features. A random forest distinguishes clean training-participant examples from corrupted examples using trial means, temporal standard deviations and absolute feature magnitudes. It has 96 trees, balanced class weighting and a minimum leaf size of two. The detector uses one noise repeat for each artifact and all nonzero severities. Training people and test people remain disjoint, but the artifact families overlap between training and testing.

The detector outputs quality probabilities q_E and q_C without receiving a test scenario identifier or arousal label. Calibrated EEG-only, ECG-only and joint expert probabilities are combined. Static fusion uses constant weights 1, 1 and 2. Adaptive fusion uses q_E, q_C and 2q_Eq_C. A clean-validation temperature is fitted to the fused prediction. This design can suppress a corrupted sensor's expert and the joint expert that also depends on it.
''')
eq(18,r'p_F=\frac{q_Ep_E+q_Cp_C+2q_Eq_Cp_J}{q_E+q_C+2q_Eq_C}',
   'Exploratory quality-aware probability fusion before its final validation-fitted temperature. An all-zero quality denominator falls back to equal expert weights.')
add('''The quality detector is trained on synthetic disturbances of the same type as the benchmark. Its benefit therefore cannot establish robustness to unknown corruption mechanisms. It also introduces supervised clean/noisy quality labels even though arousal test labels remain unavailable. This is additional training information beyond the primary clean-input model.

### 10.2 Measured follow-up outcomes

**Table 12.** Exploratory fusion. Macro-F1 is clean. Noisy gain is against the corresponding affected unimodal expert. Intervals resample participants. These follow-up comparisons are unadjusted.
''')
add(table(['Variant','Clean F1','CMRS [95% CI]','Noisy BA gain [95% CI]','Gain vs static [CI]'],
    [[r.model,f'{r.macro_f1:.2f}',ci(r,'cmrs'),ci(r,'noisy_gain'),ci(r,'gain_vs_static')] for _,r in F.iterrows()]))
add('''Gated DINO's absolute noisy gain was 0.77 points [−2.15, 3.49], which remained inconclusive. Gated SVM's gain over affected unimodal SVMs was 3.92 [1.11, 6.57], while its CMRS was 2.49 [−2.09, 7.17]. Its direct gain over static SVM fusion was 2.33 [−0.44, 5.09]. Thus a positive absolute comparison is present for the SVM ensemble, without establishing a degradation advantage or a gating-specific improvement. The gated SVM uses no DINO representation and cannot validate the DINO novelty claim.

## 11. Comparison with published research

### 11.1 Matched local reference methods

Supplementary reference models used the same held-out people, three-class labels and trial reporting unit. Their macro-F1 values are useful local controls, while the architecture, feature and compute differences constrain interpretation. A weak limited-budget adaptation of a published architecture does not establish superiority over that architecture's optimized published results.

**Table 13.** Supplementary clean reference methods. Paired differences subtract the reference macro-F1 from cross-modal DINO macro-F1. The table was added after the primary study.
''')
add(table(['Method','Accuracy','Macro-F1 [95% CI]','Sensitivity','Cross-DINO ΔF1 [CI]'],
    [[r.model,f'{r.accuracy:.2f}',ci(r,'macro_f1'),f'{r.balanced_accuracy:.2f}',f'{r.delta_f1:.2f} [{r.delta_lo:.2f}, {r.delta_hi:.2f}]'] for _,r in REF.iterrows()]))
add('''### 11.2 Why headline literature accuracy is not a common leaderboard

Piho's thesis reports 71.95% three-class DREAMER arousal accuracy for Gaussian-process classification [15]. Its described procedure uses random 80/20 partitions of pooled observations, repeated 500 times. That description does not establish held-out participant separation equivalent to the present folds. The local fixed-kernel GP is also a different feature and optimization recipe, so it does not reproduce that complete method.

EmoDLNet reports an average per-fold validation accuracy of 87.5% for binary arousal in its results section and a separate 89.4% binary headline result [16]. Its one-second EEG inputs, binary target and leave-one-person procedure differ from the present three-class trial-level study. The distinction between those reported numbers is preserved instead of collapsing them into a single comparable SOTA score.

Brant-X establishes directly relevant EEG–ECG alignment prior art with binary DREAMER tasks [9]. LaBraM and CBraMod establish broader EEG representation-learning context [7,8]. None was reproduced under the present matched folds. Their omission from a local numerical table is a coverage limitation and precludes a global SOTA declaration.

**Table 14.** Protocol-aware literature comparison. Published numbers are source-attributed contextual results and are not ranked against the local three-class study.
''')
add(table(['Method / source','Task / result','Evaluation distinction'],[
    ['RoboDINO-Bio, this study','3-class arousal, 35.35% accuracy','Trial unit, 5 fixed subject folds, 3 seeds'],
    ['EEG SVM, matched main control','3-class arousal, 41.06% accuracy','Identical labels, participants and spectral features'],
    ['Piho 2019, Table 4.12 [15]','3-class arousal, 71.95% accuracy','Pooled random 80/20 procedure differs from participant holdout'],
    ['EmoDLNet [16]','Binary arousal, 87.5% mean fold validation','1-second windows, binary target, distinct headline 89.4%'],
    ['Brant-X [9]','Binary EEG–ECG emotion tasks','Different labels and model/data recipe, no local reproduction'],
    ['LaBraM / CBraMod [7,8]','EEG foundation-model context','No matched retraining in this experiment']]))
add('''### 11.3 Contemporary scope of DINO research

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

**Table 15.** Saved validation evidence from analysis/checks.json and the final software-test log.
''')
checks=json.loads((M/'checks.json').read_text())
add(table(['Check','Verified count / outcome'],[
    ['Raw MATLAB trial labels',checks['raw_labels_verified']],['Completed seed/fold runs',checks['fold_seed_runs']],
    ['Selected neural encoder-update checks',checks['neural_update_checks']],['Validation calibration fits',checks['temperatures_verified']],
    ['Main metric rows',checks['metric_rows']],['Independently recomputed metric rows',checks['independently_recomputed_rows']],
    ['Train/test subject overlap',checks['subject_overlap']],['Software regression/integration suite','45 passed'],
    ['Reproduced clean joint predictions','1,242 records, 414 trials repeated across 3 seeds'],['External validation','Not completed']]))
add('''The study ran on CPU with three worker processes and one PyTorch thread per worker. The saved environment uses Python 3.13.5 and CPU PyTorch 2.15.0. The final successful test suite used the noninteractive Matplotlib Agg backend after a Windows Tk shutdown issue in an earlier invocation. That rendering issue did not change trained model weights or the empirical predictions. Full environment details remain in the frozen study. Additional document-rendering libraries were installed only to create and inspect this report.

## 14. Future work and scientific decision points

First, isolate the loss from centering by fixing the centering policy across a crossed ablation and keeping capacity and training draws matched. Second, measure representation alignment directly with trial-matched retrieval, shuffled-sensor controls and linear probes, while fitting choices on inner validation data. Third, compare raw-signal, spectral and pretrained EEG representations under equalized optimization budgets. These steps would distinguish a feature limitation from a fusion or objective limitation.

For robustness, evaluate unseen artifact mechanisms, realistic missingness, baseline corruption, raw-before-filter injection and measured motion/electrode failure recordings. Consider sensor quality inference trained on held-out artifact families. A new evaluation cohort or predeclared external dataset is necessary to test the post-primary quality-gating idea independently. Gating success against affected single-sensor experts should also be compared with static fusion and the clean opposite modality.

For generalization, use a leave-film-out or crossed participant/film design and a label-permutation control. Establish a separate deployment protocol when resting references are unavailable. For statistical claims, retain a small prospective primary endpoint set, address multiple secondary comparisons and quantify uncertainty from training and model selection. A state-of-the-art claim would require optimized matched implementations, protocol-compatible literature coverage and independent confirmation.

## 15. Conclusion

RoboDINO-Bio supplies a completed internal benchmark for a compact cross-modal self-distillation recipe on synchronized DREAMER EEG and ECG. It reports class coverage, probability reliability, paired synthetic corruption response and a proposed clean-adjusted robustness score. Cross-modal DINO achieved 35.17% macro-F1 and had no full-label single-class collapses, while the EEG-only SVM achieved 40.90%. The primary CMRS interval and absolute noisy-gain interval included zero. The study therefore does not establish improved DINO robustness or state-of-the-art performance. The later quality-gated SVM comparison is exploratory and requires independent confirmation. These results support an auditable research record and a concrete basis for better controlled follow-up experiments.

## Declarations and submission status

This is a technical manuscript draft generated from the available implementation and saved results. It is not a peer-reviewed article. Author names, affiliations, contributions, funding, competing interests, ethics statements, dataset-license compliance and the intended journal format must be supplied or reviewed by the research team. No external clinical validation was performed. No claim of established CMRS novelty, SOTA or DINO robustness superiority should be added without new evidence.

## References
''')
refs=[
('Katsigiannis S, Ramzan N. DREAMER. A Database for Emotion Recognition Through EEG and ECG Signals From Wireless Low-cost Off-the-Shelf Devices. IEEE Journal of Biomedical and Health Informatics 22(1), 98–107, 2018. DOI 10.1109/JBHI.2017.2688239.','https://pubmed.ncbi.nlm.nih.gov/28368836/'),
('Vaswani A et al. Attention Is All You Need. NeurIPS, 2017.','https://research.google/pubs/attention-is-all-you-need/'),
('Dosovitskiy A et al. An Image Is Worth 16x16 Words. Transformers for Image Recognition at Scale. ICLR, 2021.','https://arxiv.org/abs/2010.11929'),
('Caron M et al. Emerging Properties in Self-Supervised Vision Transformers. ICCV, 2021.','https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf'),
('Oquab M et al. DINOv2. Learning Robust Visual Features without Supervision. arXiv 2304.07193, 2023.','https://arxiv.org/abs/2304.07193'),
('Lawhern VJ et al. EEGNet. A compact convolutional neural network for EEG-based brain–computer interfaces. Journal of Neural Engineering, 2018.','https://pubmed.ncbi.nlm.nih.gov/29932424/'),
('Jiang W-B, Zhao L-M, Lu B-L. Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI. ICLR, 2024.','https://proceedings.iclr.cc/paper_files/paper/2024/hash/47393e8594c82ce8fd83adc672cf9872-Abstract-Conference.html'),
('Wang J et al. CBraMod. A Criss-Cross Brain Foundation Model for EEG Decoding. ICLR, 2025.','https://proceedings.iclr.cc/paper_files/paper/2025/file/bbbd6d915cb90be21c1254a82d45cedd-Paper-Conference.pdf'),
('Zhang D, Yuan Z, Chen J, Chen K, Yang Y. Brant-X. A Unified Physiological Signal Alignment Framework. KDD, 2024.','https://yangy.org/works/brainnet/KDD24_BrantX.pdf'),
('Baltrušaitis T, Ahuja C, Morency L-P. Multimodal Machine Learning. A Survey and Taxonomy. IEEE TPAMI, 2019.','https://pubmed.ncbi.nlm.nih.gov/29994351/'),
('Hendrycks D, Dietterich T. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR, 2019.','https://arxiv.org/abs/1903.12261'),
('Guo C, Pleiss G, Sun Y, Weinberger KQ. On Calibration of Modern Neural Networks. ICML, 2017.','https://proceedings.mlr.press/v70/guo17a.html'),
('Brier GW. Verification of Forecasts Expressed in Terms of Probability. Monthly Weather Review, 1950.','https://viterbi-web.usc.edu/~shaddin/teaching/cs699fa17/docs/Brier50.pdf'),
('Jain S, Wallace BC. Attention is not Explanation. NAACL, 2019.','https://aclanthology.org/N19-1357/'),
('Piho L. Signal processing and machine learning methods with applications in EEG-based emotion recognition. PhD thesis, University of Warwick, 2019. Section 4.3 and Table 4.12.','https://wrap.warwick.ac.uk/id/eprint/151076/1/WRAP_Theses_Piho_2019.pdf'),
('EmoDLNet. End-to-End Multi-Scale Spatio-Temporal Deep Learning for EEG-Based Emotion Recognition in Affective Human-Computer Interaction. Cognitive Computation, 2026. DOI 10.1007/s12559-026-10585-8.','https://link.springer.com/article/10.1007/s12559-026-10585-8'),
('Simeoni O et al. DINOv3. arXiv 2508.10104, first posted 2025.','https://arxiv.org/abs/2508.10104')]
for n,(title,url) in enumerate(refs,1):add(f'[{n}] {title} [Primary source]({url}).')
add('''## Appendix A. Artifact map and reproduction

All paths below are relative to RoboDINO_Bio/results/joint_dreamer_v1/. The source MATLAB file remains in the workspace root. Full original recordings are not redistributed with the report.

**Table A1.** Evidence files used to construct this manuscript.
''')
add(table(['File','Purpose'],[['protocol.json / trained.json','Design, source identity and training completion'],['analysis/clean.csv','All main clean means and intervals'],['analysis/classwise.csv','Class-wise precision, recall, F1 and confusion counts'],['analysis/curves.csv / all_metrics.csv','Artifact/severity curves and per-seed metrics'],['analysis/robustness.csv / primary.json','Primary and secondary robustness estimates'],['analysis/paired_clean.csv','Paired clean model contrasts'],['analysis/reliability_bins.npz','Reliability counts and confidence sums'],['analysis/attention.npz / attention.csv','Joint attention and fixed-target removal'],['analysis/checks.json / training_checks.csv','Independent audits and selected checkpoint updates'],['analysis/label_budgets.csv','Realized label fractions'],['exploratory_fusion/summary.csv','Post-primary gating results'],['matched_references/summary.csv','Supplementary EEGNet and GP results'],['predictions/','Sealed logits and trial identities'],['tests.log / environment.txt','Final prior test run and training environment']]))
add('''The completed study can be checked with the workspace virtual environment by running joint_validate.py. The software suite uses python -m unittest discover -v with MPLBACKEND=Agg. Reporting uses joint_analyze.py and joint_figures.py. To recreate this document, run build_in_depth_paper.py. That script reads the frozen results and writes the Markdown, PDF, tables, figures and report manifest into a separate research_reports/in_depth_paper directory. It does not retrain the study or rewrite its predictions.

The report build verifies the pre-existing package manifest and records hashes for every input table, source file and figure used. Its own rendering environment is saved separately from the training environment. The final PDF is checked for readable text, embedded images, equation/table/figure numbering and page-boundary overflow. These are document checks in addition to the saved study validation, and are not represented as new model tests.

## Appendix B. All model label-budget results

Tables B1–B4 retain every main method and nominal label budget. They support secondary inspection without replacing the full-label primary endpoint. Performance differences across budgets are conditional on the fixed selection and optimization procedure.
''')
for i,b in enumerate([10,25,50,100],1):
    add(f'**Table B{i}.** Nominal {b}% training labels. Metrics are percentages except ECE and Brier.')
    add(table(['Method','Accuracy','Macro-F1','Sensitivity','ECE','Brier'],
       [[name(r.model),f'{r.accuracy:.2f}',f'{r.macro_f1:.2f}',f'{r.balanced_accuracy:.2f}',f'{r.ece:.4f}',f'{r.brier:.4f}'] for r in C[C.budget==b].itertuples()]))

def render_pdf(markdown):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,KeepTogether
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_JUSTIFY,TA_LEFT
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from PIL import Image as PILImage
    fonts=Path(matplotlib.get_data_path())/'fonts/ttf'
    for key,f in [('Body','DejaVuSerif.ttf'),('Body-Bold','DejaVuSerif-Bold.ttf'),
                  ('Body-Italic','DejaVuSerif-Italic.ttf'),('UI','DejaVuSans.ttf'),('UI-Bold','DejaVuSans-Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(key,str(fonts/f)))
    pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-Bold',italic='Body-Italic',boldItalic='Body-Bold')
    pdfmetrics.registerFontFamily('UI',normal='UI',bold='UI-Bold',italic='UI',boldItalic='UI-Bold')
    styles={
      'p':ParagraphStyle('body',fontName='Body',fontSize=10.2,leading=14.7,spaceAfter=8,alignment=TA_JUSTIFY),
      'h1':ParagraphStyle('title',fontName='UI-Bold',fontSize=24,leading=29,textColor=colors.HexColor('#12324c'),spaceBefore=9,spaceAfter=15,keepWithNext=True),
      'h2':ParagraphStyle('section',fontName='UI-Bold',fontSize=14,leading=18,textColor=colors.HexColor('#12324c'),spaceBefore=15,spaceAfter=8,keepWithNext=True),
      'h3':ParagraphStyle('subsection',fontName='UI-Bold',fontSize=11,leading=15,spaceBefore=10,spaceAfter=6,keepWithNext=True),
      'caption':ParagraphStyle('caption',fontName='UI',fontSize=8.5,leading=11.6,textColor=colors.HexColor('#304a60'),spaceAfter=10),
      'tc':ParagraphStyle('cell',fontName='UI',fontSize=7.9,leading=10.6,wordWrap='CJK'),
      'th':ParagraphStyle('head',fontName='UI-Bold',fontSize=7.9,leading=10.6,textColor=colors.white),
      'ref':ParagraphStyle('reference',fontName='Body',fontSize=9,leading=12.5,spaceAfter=7),
    }
    width=A4[0]-100
    def inline(s):
        s=html.escape(s)
        s=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<a href="\2" color="#125679">\1</a>',s)
        return re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',s)
    flow=[]
    lines=markdown.splitlines();i=0;eqnum=0
    while i<len(lines):
        line=lines[i].strip()
        if not line:i+=1;continue
        if line=='$$':
            eqnum+=1;i+=1;latex=[]
            while lines[i].strip()!='$$':latex.append(lines[i]);i+=1
            fig=plt.figure(figsize=(10,1))
            fig.text(.01,.5,'$'+''.join(latex)+'$',fontsize=14,va='center')
            path=OUT/f'figures/equation_{eqnum}.png'
            fig.savefig(path,dpi=220,bbox_inches='tight',pad_inches=.1);plt.close(fig)
            w,h=PILImage.open(path).size
            scale=min(width/w,1/2.8)
            flow.append(Image(str(path),width=w*scale,height=h*scale));flow.append(Spacer(1,5));i+=1;continue
        if line.startswith('!['):
            source=re.search(r'\]\((.*?)\)',line).group(1)
            path=OUT/source;w,h=PILImage.open(path).size
            scale=min(width/w,330/h)
            flow.append(Image(str(path),width=w*scale,height=h*scale));flow.append(Spacer(1,7));i+=1;continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch('[-: ]+',c) for c in cells):rows.append(cells)
                i+=1
            n=len(rows[0]);weights=[1.6]+[1.]*(n-1)
            if n==2:weights=[1.25,2.]
            if n==3:weights=[1.2,1.25,1.8]
            if n==4:weights=[1.15,1.,1.55,1.55]
            if n==6:weights=[1.6, .8,1.7,1.,1.,.7] if 'Collapsed' in rows[0] else [1.7,.8,1.15,1.,.9,.9]
            tab=Table([[Paragraph(inline(c),styles['th' if j==0 else 'tc']) for c in row] for j,row in enumerate(rows)],
                      colWidths=[width*w/sum(weights) for w in weights],repeatRows=1,hAlign='LEFT')
            tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#173b53')),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f1f5f7'),colors.white]),
                ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),
                ('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#b3c2ce'))]))
            flow.extend([tab,Spacer(1,11)]);continue
        if line.startswith('#'):
            level=len(line)-len(line.lstrip('#'))
            para=Paragraph(inline(line[level:].strip()),styles['h'+str(min(level,3))])
            flow.append(para);i+=1;continue
        text=[line];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','![','$$')):
            text.append(lines[i]);i+=1
        content=' '.join(text)
        iscaption=content.startswith(('**Figure','**Equation','**Table'))
        sty=styles['caption'] if iscaption else styles['ref'] if re.match(r'^\[\d+\]',content) else styles['p']
        para=Paragraph(inline(content),sty)
        if content.startswith('**Table'):para.keepWithNext=True
        flow.append(para)
    class PaperDoc(SimpleDocTemplate):
        def afterFlowable(self,f):
            if isinstance(f,Paragraph) and f.style.name in ('section','title'):
                key='section_'+str(len(getattr(self,'headings',[])))
                if not hasattr(self,'headings'):self.headings=[]
                self.headings.append(key)
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(f.getPlainText(),key,level=0)
    doc=PaperDoc(str(OUT/'RoboDINO_Bio_In_Depth_Paper.pdf'),pagesize=A4,
        leftMargin=50,rightMargin=50,topMargin=54,bottomMargin=51,
        title='RoboDINO-Bio — In-depth research manuscript',author='Research team — draft for review')
    def page(canvas,doc):
        canvas.saveState();canvas.setFont('UI',8);canvas.setFillColor(colors.HexColor('#456075'))
        canvas.drawString(50,A4[1]-30,'ROBODINO-BIO  /  RESEARCH MANUSCRIPT')
        canvas.drawRightString(A4[0]-50,A4[1]-30,'Internal DREAMER evaluation')
        canvas.setStrokeColor(colors.HexColor('#b5c6d2'));canvas.line(50,39,A4[0]-50,39)
        canvas.drawString(50,25,'12 December 2026  •  Draft for scientific review')
        canvas.drawRightString(A4[0]-50,25,str(doc.page));canvas.restoreState()
    doc.build(flow,onFirstPage=page,onLaterPages=page)

def main():
    from research_integrity import verify_integrity_manifest,write_integrity_manifest,sha256_file
    verify_integrity_manifest(ROOT,'package_integrity.json')
    plot_figures()
    md='\n'.join(parts)
    path=OUT/'RoboDINO_Bio_In_Depth_Paper.md'
    path.write_text(md,encoding='utf-8')
    render_pdf(md)
    input_paths=[ROOT/'protocol.json',ROOT/'MANUSCRIPT.md',ROOT/'REPRODUCIBILITY.md',ROOT/'package_integrity.json',
        *[M/f for f in ['clean.csv','classwise.csv','paired_clean.csv','robustness.csv','curves.csv',
                        'checks.json','reliability_bins.npz','attention.csv','clean_confusions_100.npy']],
        ROOT/'matched_references/summary.csv',ROOT/'exploratory_fusion/summary.csv',
        *[Path(f) for f in ['joint_data.py','joint_train.py','joint_gate.py','robodino_training.py']]]
    (OUT/'source_evidence.json').write_text(json.dumps({str(p):sha256_file(p) for p in input_paths},indent=2),encoding='utf-8')
    (OUT/'references.json').write_text(json.dumps([dict(number=i,title=t,url=u,verified_on='2026-12-12')
        for i,(t,u) in enumerate(refs,1)],indent=2,ensure_ascii=False),encoding='utf-8')
    shutil.copy2(__file__,OUT/'build_in_depth_paper.py')
    print('Generated',path,'and matching PDF.',flush=True)
    print('Words',len(md.split()),'Tables',len(re.findall(r'\*\*Table ',md)),
          'Figures',len(re.findall(r'\*\*Figure ',md)),'Equations',len(re.findall(r'\*\*Equation ',md)))

if __name__=='__main__':main()
