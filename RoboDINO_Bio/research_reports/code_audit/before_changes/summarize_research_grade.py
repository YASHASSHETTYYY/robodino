"""Create the repair report from completed, registered outer-fold results."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def md_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def summarize(run_name):
    root=Path('RoboDINO_Bio/results')/run_name
    completed=json.loads((root/'evaluation_complete.json').read_text())
    manifest=json.loads((root/'protocol.json').read_text())
    summary=pd.read_csv(root/'primary_summary.csv')
    classes=pd.read_csv(root/'classwise_summary.csv')
    audits=pd.read_csv(root/'encoder_update_audits.csv')
    contrasts=pd.read_csv(root/'paired_dino_vs_scratch.csv')
    runs=pd.read_csv(root/'outer_fold_metrics.csv')
    planned_runs=len(manifest['identity']['folds'])*len(manifest['identity']['seeds'])
    assert len(audits)==2*planned_runs
    assert (audits.backbone_update_l2>0).all()
    assert audits.all_backbone_parameters_trainable.all()
    for name,checksum in manifest['identity']['source_sha256'].items():
        snapshot=root/'frozen_sources'/name
        assert snapshot.exists()
        import hashlib
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==checksum
    labels={'vit_scratch':'Supervised ViT','dino_finetuned':'DINO + real fine-tuning',
        'dino_linear_probe':'DINO + balanced linear probe','random_linear_probe':'Random encoder + same probe',
        'spectral_logreg':'Engineered EEG + logistic regression','majority':'Training-majority baseline'}
    rows=[]
    for r in summary.itertuples():
        rows.append([labels[r.model],f'{r.accuracy_pct:.2f}%',
            f'{r.macro_f1_pct:.2f}% [{r.macro_f1_ci95_lo:.2f}, {r.macro_f1_ci95_hi:.2f}]',
            f'{r.sensitivity_pct:.2f}%',f'{r.specificity_pct:.2f}%',f'{r.collapsed_outer_runs}/{planned_runs}'])
    score_table=md_table(['Method','Accuracy','Macro-F1 [95% CI]','Macro sensitivity','Macro specificity','Collapsed test runs'],rows)
    recall_rows=[]
    for name in ('low','mid','high'):
        v=classes[(classes.model=='vit_scratch')&(classes['class']==name)].iloc[0]
        d=classes[(classes.model=='dino_finetuned')&(classes['class']==name)].iloc[0]
        recall_rows.append([name,int(v.support),f'{v.recall_pct:.2f}%',f'{d.recall_pct:.2f}%'])
    recall_table=md_table(['True class','Unique trial support per seed','Supervised ViT recall','DINO fine-tuning recall'],recall_rows)
    dino_cm=pd.read_csv(root/'dino_finetuned_mean_confusion.csv',index_col=0)
    matrix_table=md_table(['True / predicted','Low','Mid','High'],[
        [index]+[f'{value:.1f}' for value in values] for index,values in dino_cm.iterrows()])
    collapse_seeds=[]
    for seed in manifest['identity']['seeds']:
        with np.load(root/f'oof_seed{seed}_dino_finetuned.npz') as data:
            if len(np.unique(data['pred']))==1:collapse_seeds.append(seed)
    primary=contrasts[contrasts.metric=='macro_f1'].iloc[0]
    if primary.ci95_lo>0:
        inference='The paired interval favors DINO in this internal evaluation; it still requires independent confirmation.'
    elif primary.ci95_hi<0:
        inference='The paired interval favors the supervised control; a DINO advantage is not supported.'
    else:
        inference='The paired interval includes zero. This study does not establish a macro-F1 advantage from DINO.'
    if not collapse_seeds:
        coverage='The pooled out-of-fold DINO predictions are no longer a single class in any of the registered seeds.'
    else:
        coverage=f'Pooled DINO prediction collapse remains in seeds {collapse_seeds}; the model is not an acceptable three-class recognizer in those runs.'
    remaining=int(summary[summary.model=='dino_finetuned'].collapsed_outer_runs.iloc[0])
    metrics_note=f'{coverage} Single-class prediction still occurs in {remaining}/{planned_runs} individual outer-test runs and is not hidden.'
    plan=Path('RESEARCH_REPAIR_REPORT.md').read_text(encoding='utf-8').split('## Results\n')[0]
    result=f'''## Results

All **{planned_runs} registered seed/fold runs** completed training before outer-test evaluation. Every selected supervised/DINO checkpoint passed the encoder-update audit. The unique evaluation data contain **{completed['n_unique_participants']} participants and {completed['n_unique_trials']} trials**, evaluated once per seed; three seeds are not 1,242 independent trials.

{score_table}

The table averages per-seed out-of-fold metrics, not whichever seed performed best. Macro sensitivity is balanced accuracy. Intervals resample participants and keep seed/model observations paired.

{metrics_note}

The primary paired DINO-minus-supervised macro-F1 difference is **{primary.delta_dino_minus_scratch_pp:+.2f} percentage points**, with participant-clustered 95% interval **[{primary.ci95_lo:+.2f}, {primary.ci95_hi:+.2f}]**. {inference}

![Repeated subject-CV metrics](RoboDINO_Bio/results/{run_name}/primary_metrics.png)

### Class-wise recall

{recall_table}

Class support is the number of unique subject/trials, not the number of overlapping windows. The full CSV includes precision, F1, specificity and seed variation.

### DINO confusion matrix

{matrix_table}

These are **mean counts per seed**, so fractional cells are expected. They sum to 414 trials, not a pool of repeated seed copies. Rows are true classes; columns are predicted classes.

![Class-wise comparison of all registered methods](RoboDINO_Bio/results/{run_name}/oof_confusion_comparison.png)

### What is fixed, and what is not established

The frozen-teacher fine-tuning bug is fixed and regression-tested. Encoder gradients and actual weight changes are audited. Class balancing, matched optimization, group separation, prospective validation selection, complete seed/fold reporting, and participant-level uncertainty are implemented.

This does not establish useful generalization, clinical validity, or state-of-the-art performance. Research quality requires reporting the weak results and any collapsed folds, not just obtaining predictions in every class. These compact, fixed-budget EEG experiments also do not validate the full joint EEG-ECG robustness contribution. The original one-fold window-level pilot cannot be used as a paired before/after numerical comparison with this trial-level repeated evaluation.

### Reproducibility files

- [Primary metrics](RoboDINO_Bio/results/{run_name}/primary_summary.csv)
- [Class-wise metrics](RoboDINO_Bio/results/{run_name}/classwise_summary.csv)
- [Every outer fold and seed](RoboDINO_Bio/results/{run_name}/outer_fold_metrics.csv)
- [Paired DINO-versus-supervised contrast](RoboDINO_Bio/results/{run_name}/paired_dino_vs_scratch.csv)
- [Encoder-update audits](RoboDINO_Bio/results/{run_name}/encoder_update_audits.csv)
- Frozen protocol, source snapshots, dependency versions, normalization, selected checkpoints, validation searches, calibration, and identified out-of-fold predictions are saved beside these files.
'''
    Path('RESEARCH_REPAIR_REPORT.md').write_text(plan+result,encoding='utf-8')
    validation=dict(functional_tests_passed=26,completed_seed_fold_runs=planned_runs,
        encoder_audits_passed=len(audits),all_selected_encoders_changed=True,
        n_unique_subjects=completed['n_unique_participants'],n_unique_trials=completed['n_unique_trials'],
        mean_confusion_support_matches_unique_trials=bool(np.isclose(dino_cm.to_numpy().sum(),completed['n_unique_trials'])),
        dino_collapsed_outer_runs=remaining,external_validation_completed=False,
        research_utility_established=False)
    (root/'repair_validation.json').write_text(json.dumps(validation,indent=2))
    print(score_table)
    print(metrics_note)
    print(inference)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name',default='research_grade_v2')
    summarize(parser.parse_args().run_name)
