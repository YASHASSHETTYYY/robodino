"""Export vector figures and a self-contained multi-page results brief."""
from joint_analyze import ROOT,OUT,CROSS,LABELS
from joint_predict import MODELS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import shutil

INK='#132d49'
MUTED='#435972'
TEAL='#00786c'
RED='#b24329'
BLUE='#2960ac'
GOLD='#935909'
plt.rcParams.update({'font.size':10,'text.color':INK,'axes.labelcolor':MUTED,'xtick.color':MUTED,
    'ytick.color':MUTED,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#abbed2',
    'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlecolor':INK,'axes.titlepad':10})
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
clean=pd.read_csv(OUT/'clean.csv').query('budget==100').set_index('model')
colors=[TEAL,BLUE,GOLD,RED]
def page(num,title,deck):
    fig=plt.figure(figsize=(12,8))
    fig.text(.06,.946,'ROBODINO-BIO     /     DREAMER     •     INTERNAL VALIDATION',color=TEAL,weight='bold',fontsize=10)
    fig.text(.94,.946,f'{num:02d}    /    04',ha='right',color=MUTED)
    fig.text(.06,.872,title,fontsize=21,weight='bold')
    fig.text(.06,.817,deck,fontsize=11,color=MUTED)
    return fig

def save(pdf,fig,name,note):
    fig.text(.06,.062,note,fontsize=10,color=MUTED,linespacing=1.55)
    fig.savefig(FIG/(name+'.png'),dpi=180)
    fig.savefig(FIG/(name+'.pdf'))
    pdf.savefig(fig)
    plt.close(fig)

def performance(pdf):
    fig=page(1,'The EEG-only SVM led on clean macro-F1',
        '23 participants   /   414 film trials   /   5 held-out subject folds   /   3 seeds   /   all training labels')
    ax=fig.add_axes([.237,.193,.39,.515])
    rows=['eeg_svm','joint_svm','joint_rf','joint_scratch','joint_dino','eeg_dino',CROSS,'ecg_dino','majority']
    names=['EEG SVM','Joint SVM','Joint random forest','Joint supervised','Joint DINO','EEG DINO','Joint cross-DINO','ECG DINO','Training majority']
    for i,(name,r) in enumerate(zip(names,rows)):
        a=clean.loc[r]
        col=TEAL if r==CROSS else INK
        ax.plot([a.macro_f1_lo,a.macro_f1_hi],[i,i],color=col,lw=2)
        ax.plot(a.macro_f1,i,'o',color=col,ms=7)
        ax.text(50,i,f'{a.macro_f1:.2f}',va='center',ha='right',color=col,weight='bold')
    ax.set(yticks=range(len(rows)),yticklabels=names,ylim=(8.6,-.6),xlim=(15,51),xlabel='Macro-F1 (%) with paired participant bootstrap intervals')
    ax.grid(axis='x',alpha=.2)
    ax.set_title('Clean classification',loc='left')
    for j,(v,label) in enumerate([('35.35%','Cross-DINO accuracy'),('36.26%','Macro sensitivity'),('68.10%','Macro specificity'),('0 / 15','Single-class runs')]):
        fig.text(.698,.676-.137*j,v,fontsize=23,weight='bold',color=TEAL)
        fig.text(.698,.64-.137*j,label,color=MUTED)
    save(pdf,fig,'01_performance','Intervals resample participants 5,000 times, keeping seeds paired. The same films recur across people.\nThe training-majority baseline had 43.72% accuracy but only 20.28% macro-F1. It always predicted high arousal.')

def matrices(pdf):
    fig=page(2,'Cross-DINO identified 31% of high-arousal trials',
        'Each row shows predictions for one true class. Darker cells indicate a larger share of that class.')
    cms=np.load(OUT/'clean_confusions_100.npy')
    for i,(m,title) in enumerate(zip([CROSS,'joint_scratch','eeg_svm'],['Joint cross-DINO','Joint supervised','EEG SVM'])):
        ax=fig.add_axes([.088+.308*i,.278,.243,.4])
        cm=cms[:,MODELS.index(m)].mean(0)
        pct=100*cm/cm.sum(1,keepdims=True)
        ax.imshow(pct,cmap='Blues',vmin=0,vmax=75)
        ax.set(xticks=range(3),xticklabels=['Low','Mid','High'],yticks=range(3),
               yticklabels=['Low','Mid','High'],xlabel='Predicted arousal',title=title)
        if not i:ax.set_ylabel('Reported arousal')
        for j,k in np.ndindex(3,3):
            ax.text(k,j,f'{pct[j,k]:.1f}%',ha='center',va='center',fontsize=13,
                color='white' if pct[j,k]>40 else INK,weight='bold' if j==k else 'normal')
    save(pdf,fig,'02_confusion','True trial counts per seed were 114 low, 119 mid and 181 high. Ratings 1–2, 3 and 4–5 define the three classes.\nThe diagonal reports class recall averaged over seeds. Off-diagonal cells show the errors.')

def degradation(pdf):
    fig=page(3,'EEG noise had the larger effect on balanced accuracy',
        'Curves average five synthetic interference settings, three paired noise draws and three model seeds.')
    d=pd.read_csv(OUT/'curves.csv').query('budget==100')
    models=[CROSS,'joint_scratch','eeg_dino','ecg_dino']
    labels=['Joint cross-DINO','Joint supervised','EEG DINO','ECG DINO']
    for r,(field,label,factor) in enumerate([('balanced_accuracy','Balanced accuracy (%)',100),
                                              ('ece','ECE',1),('brier','Brier score',1)]):
        for j,sc in enumerate(['eeg','ecg','both']):
            ax=fig.add_axes([.116+j*.29,.187+(.18*(2-r)),.236,.142])
            for k,m in enumerate(models):
                frame=d[(d.model==m)&d.scenario.isin(['clean',sc])]
                value=frame.groupby('severity')[field].mean()*factor
                ax.plot(value.index,value,marker='o',ms=3,lw=2 if k==0 else 1.4,
                        color=colors[k],label=labels[k],ls=['-','--','-.',':'][k])
            ax.grid(alpha=.2)
            ax.set_ylim([(31,40),(0,.085),(.65,.695)][r])
            ax.set_xticks([0,.25,.5,.75,1])
            if r!=2:ax.set_xticklabels([])
            if r==0:ax.set_title(['EEG noise','ECG noise','Both sensors'][j])
            if j==0:ax.set_ylabel(label,fontsize=9)
            if r==2:ax.set_xlabel('Severity')
    fig.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.52,.765),ncol=4,frameon=False)
    save(pdf,fig,'03_noise','Severity 1 adds a disturbance with twice the clean window RMS. Lower ECE and Brier scores indicate better calibration and probability error,\nrespectively. Values use temperatures fitted on clean validation data. Curves average conditions and can conceal individual artifact effects.')

def evidence(pdf):
    fig=page(4,'The study found no clear robustness advantage',
        'A positive CMRS means less degradation than the affected unimodal DINO model. All intervals below include zero.')
    ax=fig.add_axes([.18,.255,.292,.42])
    res=pd.read_csv(OUT/'robustness.csv')
    rows=res[(res.model==CROSS)&(res.budget==100)&(res.reference=='dino')&(res.artifact=='all')]
    for i,r in enumerate(rows.itertuples()):
        col=TEAL if i==2 else INK
        ax.plot([r.degradation_advantage_lo,r.degradation_advantage_hi],[i]*2,color=col,lw=2)
        ax.plot(r.degradation_advantage,i,'o',color=col)
        ax.text(r.degradation_advantage,i-.18,f'{r.degradation_advantage:+.2f}',ha='center',color=col)
    ax.axvline(0,color=MUTED,lw=1,linestyle=':')
    ax.set(ylim=(2.55,-.65),yticks=[0,1,2],yticklabels=['EEG noise','ECG noise','Pooled'],xlabel='CMRS (percentage points)',title='Paired 95% intervals')
    data=pd.read_csv(OUT/'attention.csv')
    for i,(key,title,limits) in enumerate([('attention_pct','Cross-attention (%)',(0,20)),('removal_drop_pp','Probability drop (pp)',(0,.3))]):
        ax=fig.add_axes([.60,.545-.254*i,.345,.121])
        mat=data[key].to_numpy().reshape(2,10)
        ax.imshow(mat,aspect='auto',cmap='Blues',vmin=limits[0],vmax=limits[1])
        ax.set_yticks([0,1],['EEG','ECG'])
        ax.set_xticks(range(10),[str(60-6*j) for j in range(10)])
        ax.set_title(title,fontsize=11)
        if i==1:ax.set_xlabel('Window start, seconds before film end')
        for r,c in np.ndindex(2,10):
            ax.text(c,r,format(mat[r,c],'.1f' if not i else '.2f'),fontsize=7.3,ha='center',va='center',
                    color='white' if mat[r,c]>limits[1]*.56 else INK)
    save(pdf,fig,'04_attention_cmrs','Mean attention was close to uniform across the ten windows. Replacing all EEG features with training means reduced the predicted class\nprobability by 4.89 points on average. Replacing ECG reduced it by 2.23 points. The probes describe model behavior, without causal inference.')

if __name__=='__main__':
    with PdfPages(ROOT/'RoboDINO_Bio_results.pdf') as pdf:
        for plot in (performance,matrices,degradation,evidence):plot(pdf)
    shutil.copy2('joint_figures.py',ROOT/'sources/joint_figures.py')
    print('Figures exported')
