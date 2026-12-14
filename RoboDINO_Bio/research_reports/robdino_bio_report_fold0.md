# RoboDINO-Bio Experiment Summary (Fold 0, Target: arousal)

## Configuration & Placeholder Parameters
- `patch_s`: `0.5` (64 EEG samples, 128 ECG samples, 8 temporal patches/window)
- Backbone: `dim=192`, `depth=6`, `heads=6`, `fusion=cross`
- Note: Patch duration/token settings remain configurable placeholders unless specified by your professor[cite: 2].

## Phase 5: Supervised Experiments
```text
                     exp modality         init  mod_dropout_p  params_M  best_val_nll  test_acc                                                                      ckpt_path
    exp1_eeg_vit_scratch      eeg      scratch            0.0     2.687        1.0802    0.4386     /kaggle/working/RoboDINO_Bio/checkpoints/sup_fold0_exp1_eeg_vit_scratch.pt
   exp2_eeg_dino_teacher      eeg dino_teacher            0.0     2.687        1.1206    0.3947    /kaggle/working/RoboDINO_Bio/checkpoints/sup_fold0_exp2_eeg_dino_teacher.pt
exp3_eeg_ecg_vit_scratch  eeg_ecg      scratch            0.0     6.276        1.0429    0.3702 /kaggle/working/RoboDINO_Bio/checkpoints/sup_fold0_exp3_eeg_ecg_vit_scratch.pt
 exp4_eeg_ecg_dino_teach  eeg_ecg dino_teacher            0.0     6.276        1.0907    0.4246  /kaggle/working/RoboDINO_Bio/checkpoints/sup_fold0_exp4_eeg_ecg_dino_teach.pt
abl_eeg_ecg_dino_moddrop  eeg_ecg dino_teacher            0.3     6.276        1.0865    0.3365 /kaggle/working/RoboDINO_Bio/checkpoints/sup_fold0_abl_eeg_ecg_dino_moddrop.pt
```

## Phase 6: Headline Evaluation Metrics
*Not generated (`phase6_eval_fold0.csv` missing).*

## Phase 6: Corruption Retention & CMRS
*Not generated (`phase6_cmrs_fold0.csv` missing).*

## Phase 6: Cluster Bootstrap 95% CIs
```text
                                     exp  bal_acc  ba_ci95_lo  ba_ci95_hi  macro_f1  f1_ci95_lo  f1_ci95_hi
preds_fold0_abl_eeg_ecg_dino_moddrop.npz   0.2862      0.2456      0.3508    0.2770      0.2164      0.3452
    preds_fold0_exp1_eeg_vit_scratch.npz   0.3334      0.3221      0.3395    0.2221      0.1958      0.2404
   preds_fold0_exp2_eeg_dino_teacher.npz   0.3378      0.2978      0.4075    0.3159      0.2589      0.3780
preds_fold0_exp3_eeg_ecg_vit_scratch.npz   0.3167      0.2886      0.3527    0.2584      0.1945      0.3012
 preds_fold0_exp4_eeg_ecg_dino_teach.npz   0.3567      0.2914      0.4153    0.3424      0.2596      0.4146
```

## Phase 6: Paired Wilcoxon Tests
*Not generated (`phase6_wilcoxon_fold0.csv` missing).*

## Phase 7: Fusion Comparison
*Not generated (`phase7_fusion_comparison_fold0.csv` missing).*

## Phase 7: Explainability Summary
```json
{
  "checkpoint": "exp4_eeg_ecg_dino_teach",
  "n_windows_explained": 64,
  "eeg_cls_attn_mean": 0.008522167801856995,
  "ecg_cls_attn_mean": 0.061076171696186066,
  "cross_eeg_to_ecg_attn_mean": 0.0625,
  "cross_ecg_to_eeg_attn_mean": 0.008928571827709675
}
```

## Key Caveats
- Subject-disjoint splits prevent window/trial leakage, but small per-fold test subject counts yield wide confidence intervals and limited statistical power[cite: 2].
- Attention weights and input gradients are descriptive/exploratory and do not establish causal physiological importance[cite: 2].