"""Paired corruption and calibration benchmark for joint EEG/ECG models.

CMRS v1 is a proposed clean-adjusted AUC difference, not an established metric.
All artifacts are synthetic approximations in training-normalized signal units.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

# Keep plotting caches inside the user's project as well as result artifacts.
os.environ.setdefault("MPLCONFIGDIR",str(Path.cwd()/".cache"/"matplotlib"))

import numpy as np
from scipy import optimize, signal
from scipy.special import logsumexp, softmax
from sklearn.metrics import confusion_matrix, f1_score


ARTIFACTS = ("motion", "electrode", "powerline50", "powerline60", "baseline_wander")


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


def energy_snr_db(signal_energy,noise_energy):
    """Energy SNR; silence plus noise is -inf, silence alone is undefined."""
    if not np.isfinite([signal_energy,noise_energy]).all() or min(signal_energy,noise_energy)<0:
        raise ValueError('Energies must be finite and nonnegative.')
    if noise_energy==0:return np.inf if signal_energy>0 else np.nan
    if signal_energy==0:return -np.inf
    return float(10*np.log10(signal_energy/noise_energy))


@dataclass(frozen=True)
class BenchmarkConfig:
    severities: tuple = (0., .25, .5, .75, 1.)
    artifacts: tuple = ARTIFACTS
    scenarios: tuple = ("eeg", "ecg", "both")
    noise_repeats: int = 3
    max_noise_rms: float = 2.
    ece_bins: int = 15
    bootstrap_repeats: int = 1000
    seed: int = 42
    save_probabilities: bool = True

    def __post_init__(self):
        x = np.asarray(self.severities, dtype=float)
        if len(x) < 2 or x[0] != 0 or x[-1] != 1 or not np.all(np.diff(x) > 0):
            raise ValueError("Severities must increase strictly from 0 to 1.")
        if not set(self.artifacts).issubset(ARTIFACTS) or not self.artifacts:
            raise ValueError("Unknown or empty artifact list.")
        if not self.scenarios or not set(self.scenarios).issubset({"eeg", "ecg", "both"}):
            raise ValueError("Unknown corruption scenario.")
        if self.noise_repeats < 1 or self.ece_bins < 1 or self.bootstrap_repeats < 0:
            raise ValueError("Invalid repeat or calibration-bin count.")
        if not np.isfinite(self.max_noise_rms) or self.max_noise_rms <= 0:
            raise ValueError("max_noise_rms must be positive.")


def corrupt_signal(x, fs, artifact, severity, seed, max_noise_rms=2.):
    """Return a new (channels, samples) array; never mutate the clean signal.

    The same seed is reused across severities and models. Nonzero severity
    scales a fixed perturbation to severity * max_noise_rms in z-score units.
    Electrode noise affects a fixed subset of channels; its RMS is normalized
    over the entire modality, not only the contaminated channels.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] < 4 or not np.isfinite(x).all():
        raise ValueError("Expected finite channels-by-time signal with >=4 samples.")
    if artifact not in ARTIFACTS or not 0 <= severity <= 1 or fs <= 0:
        raise ValueError("Invalid artifact, severity, or sample rate.")
    if artifact.startswith("powerline") and int(artifact[9:]) >= fs / 2:
        raise ValueError("Powerline frequency must be below Nyquist.")
    if severity == 0:
        return x.copy()
    rng = np.random.default_rng(seed)
    c, n = x.shape
    t = np.arange(n) / fs
    if artifact.startswith("powerline"):
        freq = int(artifact[9:])
        noise = np.sin(2 * np.pi * freq * t[None] + rng.uniform(0, 2*np.pi, (c, 1)))
    elif artifact == "baseline_wander":
        freq = rng.uniform(.1, .5, (c, 1))
        noise = np.sin(2*np.pi*freq*t[None] + rng.uniform(0, 2*np.pi, (c, 1)))
    elif artifact == "electrode":
        noise = np.zeros((c, n))
        affected = rng.choice(c, size=max(1, int(np.ceil(.3*c))), replace=False)
        for channel in affected:
            noise[channel] = rng.normal(size=n)
            impulses = rng.choice(n, size=max(1, n//100), replace=False)
            noise[channel, impulses] += rng.normal(0, 8, len(impulses))
    else:  # Smooth, transient motion-like disturbance with contact steps.
        noise = np.zeros((c, n))
        for channel in range(c):
            for _ in range(3):
                center = rng.uniform(0, t[-1])
                width = rng.uniform(.05, .3)
                envelope = np.exp(-.5*((t-center)/width)**2)
                noise[channel] += envelope * rng.normal() * np.sin(
                    2*np.pi*rng.uniform(.5, 8)*t + rng.uniform(0, 2*np.pi))
            start = int(rng.integers(n//4, max(n//4+1, 3*n//4)))
            noise[channel, start:] += rng.normal(0, .3)
    rms = float(np.sqrt(np.mean(noise**2)))
    if rms < 1e-12:
        raise ValueError("Degenerate corruption realization.")
    return (x + noise * (severity * max_noise_rms / rms)).astype(np.float32)


def corrupt_pair(eeg, ecg, ids, fs_eeg, fs_ecg, artifact, severity, scenario,
                 repeat, config):
    e, c = np.array(eeg,dtype=np.float32,copy=True), np.array(ecg,dtype=np.float32,copy=True)
    ids=np.asarray(ids)
    if (e.ndim!=3 or c.ndim!=3 or len(e)!=len(c) or ids.shape!=(len(e),)
        or len(np.unique(ids))!=len(ids) or not np.isfinite(e).all() or not np.isfinite(c).all()):
        raise ValueError('Expected aligned finite signal batches with unique sample IDs.')
    if scenario not in config.scenarios:
        raise ValueError("Scenario is not in this benchmark configuration.")
    for i, sample_id in enumerate(ids):
        for name, data, fs in (("eeg", e, fs_eeg), ("ecg", c, fs_ecg)):
            if scenario in (name, "both"):
                data[i] = corrupt_signal(data[i], fs, artifact, severity,
                    stable_seed(config.seed, repeat, artifact, name, sample_id), config.max_noise_rms)
    return e, c


def validate_predictions(logits, y):
    logits, y = np.asarray(logits, float), np.asarray(y)
    if logits.ndim != 2 or logits.shape[1] < 2 or y.shape != (len(logits),) or not len(y):
        raise ValueError("Invalid logits/labels shape.")
    if not np.isfinite(logits).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite logits or labels.")
    if not np.equal(y, np.floor(y)).all() or (y < 0).any() or (y >= logits.shape[1]).any():
        raise ValueError("Invalid class indices.")
    return logits, y.astype(np.int64)


def fit_temperature(validation_logits, validation_y):
    """Fit one scalar temperature on CLEAN validation logits only."""
    z, y = validate_predictions(validation_logits, validation_y)
    def nll(log_temperature):
        scaled = z / np.exp(log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(y)), y]))
    result = optimize.minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed.")
    return float(np.exp(result.x))


def prediction_metrics(logits, y, temperature=1., bins=15):
    z, y = validate_predictions(logits, y)
    if not np.isfinite(temperature) or temperature <= 0 or bins < 1:
        raise ValueError("Invalid temperature or ECE bin count.")
    probs = softmax(z / temperature, axis=1)
    pred = probs.argmax(axis=1)
    n_classes = probs.shape[1]
    cm = confusion_matrix(y, pred, labels=np.arange(n_classes))
    recall = np.divide(cm.diagonal(), cm.sum(1), out=np.full(n_classes, np.nan), where=cm.sum(1)>0)
    confidence = probs.max(axis=1)
    assignments = np.minimum((confidence*bins).astype(int), bins-1)
    ece = 0.
    reliability = []
    for b in range(bins):
        keep = assignments == b
        count = int(keep.sum())
        acc = float((pred[keep] == y[keep]).mean()) if count else np.nan
        conf = float(confidence[keep].mean()) if count else np.nan
        if count:
            ece += count/len(y)*abs(acc-conf)
        reliability.append({"bin": b, "count": count, "accuracy": acc, "confidence": conf})
    onehot = np.eye(n_classes)[y]
    scaled = z / temperature
    metrics = {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(np.nanmean(recall)),
        "macro_f1": float(f1_score(y, pred, labels=range(n_classes), average="macro", zero_division=0)),
        "ece": float(ece),
        "brier": float(np.mean(np.sum((probs-onehot)**2, axis=1))),
        "nll": float(np.mean(logsumexp(scaled, axis=1)-scaled[np.arange(len(y)), y])),
    }
    return metrics, cm, probs, reliability


def cmrs_v1(severities, joint_scores, unimodal_scores):
    """Positive means less BA degradation than the contaminated unimodal model.

    CMRS = 100 integral_0^1 [(U(0)-U(s)) - (J(0)-J(s))] ds.
    It is a signed difference in percentage points, not a percent retention.
    Improvements under noise are retained, not clipped. Clean scores are
    reported separately because a weak clean model can also have little drop.
    """
    s, j, u = [np.asarray(v, float) for v in (severities, joint_scores, unimodal_scores)]
    if s.ndim != 1 or len(s) < 2 or j.shape != s.shape or u.shape != s.shape:
        raise ValueError("CMRS curves must have identical 1D shapes.")
    if s[0] != 0 or s[-1] != 1 or not np.all(np.diff(s)>0):
        raise ValueError("CMRS requires a strictly increasing severity grid covering [0,1].")
    if not np.isfinite(j).all() or not np.isfinite(u).all() or (j<0).any() or (j>1).any() or (u<0).any() or (u>1).any():
        raise ValueError("CMRS inputs must be finite balanced accuracies in [0,1].")
    return float(100*np.trapezoid((u[0]-u) - (j[0]-j), s))


def engineer_features(eeg, ecg, fs_eeg, fs_ecg, modality="joint"):
    """Signal statistics, Hjorth parameters and spectral band powers.

    Four-second ECG windows do not support reliable long-term HRV features;
    this baseline intentionally avoids claiming SDNN/LF-HF validity.
    """
    if modality not in ("eeg", "ecg", "joint"):
        raise ValueError("Unknown feature modality.")
    parts = []
    for name, x, fs in (("eeg", eeg, fs_eeg), ("ecg", ecg, fs_ecg)):
        if modality not in (name, "joint"):
            continue
        x = np.asarray(x, float)
        centered = x-x.mean(-1, keepdims=True)
        var = np.maximum(centered.var(-1), 1e-12)
        dx, ddx = np.diff(x, axis=-1), np.diff(x, n=2, axis=-1)
        dvar = np.maximum(dx.var(-1), 1e-12)
        mobility = np.sqrt(dvar/var)
        skew = (centered**3).mean(-1)/var**1.5
        kurt = (centered**4).mean(-1)/var**2
        stats = [x.mean(-1), np.sqrt(var), np.sqrt((x*x).mean(-1)), skew, kurt,
                 mobility, np.sqrt(np.maximum(ddx.var(-1), 1e-12)/dvar)/mobility]
        f, psd = signal.welch(x, fs, nperseg=min(x.shape[-1], int(2*fs)), axis=-1)
        total = np.maximum(psd.sum(-1), 1e-12)
        bands = ((.5,4),(4,8),(8,13),(13,30),(30,45)) if name == "eeg" else ((.5,5),(5,15),(15,40))
        stats.extend(psd[..., (f>=lo)&(f<hi)].sum(-1)/total for lo,hi in bands)
        parts.append(np.concatenate(stats, axis=1))
    return np.nan_to_num(np.concatenate(parts, axis=1), nan=0., posinf=0., neginf=0.)


def paired_subject_cmrs_ci(records, joint_name, unimodal_name, scenario,
                            artifact, severities, n_boot=1000, seed=42):
    """Bootstrap subjects, preserving every model/severity/noise-repeat pairing.

    records entries contain model, scenario, artifact, severity, repeat,
    subject, and a per-subject confusion matrix. Caller fixes fold/train seed.
    """
    selected = [r for r in records if r["model"] in (joint_name, unimodal_name)
                and r["scenario"] == scenario and r["artifact"] == artifact]
    lookup = {(r["model"],r["severity"],r["repeat"],r["subject"]): np.asarray(r["cm"])
              for r in selected}
    if len(lookup)!=len(selected):
        raise ValueError('Duplicate paired records; evaluate each training seed/fold separately.')
    subjects = sorted({r["subject"] for r in selected})
    repeats = sorted({r["repeat"] for r in selected})
    if not subjects or not repeats:
        raise ValueError("No paired subject records for CMRS.")
    expected = len(subjects)*len(repeats)*len(severities)*2
    if len(lookup) != expected:
        raise ValueError("Missing paired model/severity/repeat/subject observations.")
    def score(sampled):
        curves = []
        for name in (joint_name, unimodal_name):
            curve = []
            for severity in severities:
                scores = []
                for repeat in repeats:
                    cm = sum((lookup[name,severity,repeat,subj] for subj in sampled))
                    support = cm.sum(1)
                    recalls = np.divide(cm.diagonal(), support, out=np.full(len(cm),np.nan), where=support>0)
                    scores.append(float(np.nanmean(recalls)))
                curve.append(np.mean(scores))
            curves.append(curve)
        return cmrs_v1(severities, *curves)
    point = score(subjects)
    if n_boot == 0 or len(subjects)<2:
        return point, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = [score(rng.choice(subjects, size=len(subjects), replace=True)) for _ in range(n_boot)]
    lo,hi = np.percentile(boot, [2.5,97.5])
    return point,float(lo),float(hi)


def run_benchmark(models, batches_factory, validation, output_dir, fs_eeg, fs_ecg,
                  config=BenchmarkConfig(), comparisons=(), class_names=("low","mid","high")):
    """models maps names to functions (EEG array, ECG array) -> class logits.

    batches_factory returns a fresh iterator of (eeg,ecg,y,subject,window_id).
    It must have exactly the same sample order each time. validation maps model
    names to CLEAN validation (logits,y). comparisons lists (joint,eeg,ecg).
    This protocol corrupts already-preprocessed inputs, after fixed filtering
    and normalization, to measure model sensitivity to residual artifacts.
    """
    import pandas as pd
    from dataclasses import asdict

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    temperatures = {name: fit_temperature(*validation[name]) for name in models}
    (output/"benchmark_config.json").write_text(json.dumps(
        {**asdict(config), "temperatures": temperatures, "class_names": class_names,
         "injection_stage":"post_filter_post_normalization", "cmrs_version":"v1"}, indent=2))
    rows, subject_rows, reference_ids, reference_y, reference_subjects = [], [], None, None, None
    clean_logits = {}
    for artifact in config.artifacts:
        for scenario in config.scenarios:
            for repeat in range(config.noise_repeats):
                for severity in config.severities:
                    outputs = {name: [] for name in models}
                    labels, subjects, ids = [], [], []
                    delta_energy = {"eeg":0.,"ecg":0.}
                    signal_energy = {"eeg":0.,"ecg":0.}
                    # Clean logits are reusable across artifact/repeat/scenario.
                    cached_clean = severity == 0 and bool(clean_logits)
                    if not cached_clean:
                        for eeg,ecg,y,subj,sample_ids in batches_factory():
                            e,c = corrupt_pair(eeg,ecg,sample_ids,fs_eeg,fs_ecg,artifact,
                                               severity,scenario,repeat,config)
                            for name,predict in models.items():
                                outputs[name].append(np.asarray(predict(e,c)))
                            labels.extend(y); subjects.extend(subj); ids.extend(sample_ids)
                            for name,raw,noisy in (("eeg",eeg,e),("ecg",ecg,c)):
                                signal_energy[name] += float(np.sum(np.asarray(raw,dtype=float)**2))
                                delta_energy[name] += float(np.sum((noisy-raw).astype(float)**2))
                        y = np.asarray(labels, dtype=int)
                        subj = np.asarray(subjects, dtype=int)
                        sample_ids = np.asarray(ids)
                        if len(set(sample_ids.tolist())) != len(sample_ids):
                            raise ValueError("Window IDs must be unique.")
                        if reference_ids is None:
                            reference_ids,reference_y,reference_subjects = sample_ids,y,subj
                        elif (not np.array_equal(sample_ids,reference_ids) or
                              not np.array_equal(y,reference_y) or not np.array_equal(subj,reference_subjects)):
                            raise ValueError("Test order, labels, or subject identities changed across conditions.")
                        outputs = {name:np.concatenate(value) for name,value in outputs.items()}
                        if severity == 0:
                            clean_logits = outputs
                    else:
                        outputs,y,subj,sample_ids = clean_logits,reference_y,reference_subjects,reference_ids
                    for name,z in outputs.items():
                        if np.asarray(z).shape != (len(y),len(class_names)):
                            raise ValueError(f"{name}: classifier output must use the fixed class order.")
                        condition = dict(model=name,artifact=artifact,scenario=scenario,repeat=repeat,severity=severity)
                        metrics,cm,probs,reliability = prediction_metrics(z,y,temperatures[name],config.ece_bins)
                        raw_metrics,_,_,_ = prediction_metrics(z,y,1.,config.ece_bins)
                        snr = {f"{m}_snr_db": energy_snr_db(signal_energy[m],delta_energy[m])
                               for m in ("eeg","ecg")}
                        rows.append({**condition,**metrics,**snr,"temperature":temperatures[name],
                                     **{f"raw_{key}":raw_metrics[key] for key in ("ece","brier","nll")}})
                        for subject in np.unique(subj):
                            s_cm = confusion_matrix(y[subj==subject],probs[subj==subject].argmax(1),
                                                    labels=range(len(class_names)))
                            subject_rows.append({**condition,"subject":int(subject),"cm":s_cm.tolist()})
                        stem = f"{name}_{artifact}_{scenario}_r{repeat}_s{severity:g}"
                        if config.save_probabilities:
                            np.savez_compressed(output/f"{stem}.npz",probs=probs,y=y,subject=subj,
                                                window_id=sample_ids,class_names=np.asarray(class_names))
                        if repeat == 0 and (severity == 1 or (severity == 0 and artifact == config.artifacts[0] and scenario == config.scenarios[0])):
                            pd.DataFrame(cm,index=class_names,columns=class_names).to_csv(output/f"{stem}_cm.csv")
                            plot_confusion(cm,class_names,stem,output/f"{stem}_confusion.png")
                            from sklearn.metrics import classification_report
                            report=classification_report(y,probs.argmax(1),labels=range(len(class_names)),
                                    target_names=list(class_names),output_dict=True,zero_division=0)
                            pd.DataFrame(report).T.to_csv(output/f"{stem}_classwise.csv")
                            pd.DataFrame(reliability).to_csv(output/f"{stem}_reliability.csv",index=False)
                    # Save progress so interrupted benchmark runs retain completed measurements.
                    pd.DataFrame(rows).to_csv(output/"robustness_curves.csv",index=False)
            print(f"Benchmark complete: {artifact} / {scenario}")
    (output/"subject_confusions.json").write_text(json.dumps(subject_rows))
    df = pd.DataFrame(rows)
    cmrs_rows = []
    for joint,eeg,ecg in comparisons:
        for scenario,unimodal,clean_other in (("eeg",eeg,ecg),("ecg",ecg,eeg)):
            if scenario not in config.scenarios:
                continue
            for artifact in config.artifacts:
                point,lo,hi = paired_subject_cmrs_ci(subject_rows,joint,unimodal,scenario,artifact,
                    config.severities,config.bootstrap_repeats,stable_seed(config.seed,artifact,scenario))
                subset = df[(df.scenario==scenario)&(df.artifact==artifact)]
                worst_joint = subset[(subset.model==joint)&(subset.severity==1)].balanced_accuracy.mean()
                other_clean = subset[(subset.model==clean_other)&(subset.severity==0)].balanced_accuracy.mean()
                cmrs_rows.append(dict(joint=joint,unimodal=unimodal,scenario=scenario,artifact=artifact,
                    cmrs_v1_pp=point,ci95_lo=lo,ci95_hi=hi,
                    worst_joint_ba=worst_joint,clean_other_ba=other_clean,
                    worst_joint_minus_clean_other_pp=100*(worst_joint-other_clean)))
    pd.DataFrame(cmrs_rows).to_csv(output/"cmrs_v1.csv",index=False)
    if cmrs_rows:
        # Equal weight per artifact and contaminated modality. Component CIs
        # are not averaged into a spurious overall confidence interval.
        pd.DataFrame(cmrs_rows).groupby("joint").agg(
            cmrs_v1_pp=("cmrs_v1_pp","mean"),n_components=("cmrs_v1_pp","size")
        ).to_csv(output/"cmrs_v1_summary.csv")
    return df,pd.DataFrame(cmrs_rows)


def plot_confusion(cm,class_names,title,path):
    import matplotlib.pyplot as plt
    cm=np.asarray(cm)
    support=cm.sum(1,keepdims=True)
    percentages=np.divide(100*cm,support,out=np.full(cm.shape,np.nan),where=support>0)
    fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
    for ax,values,label in zip(axes,(cm,percentages),("Count","Row %")):
        im=ax.imshow(values,cmap="Blues",vmin=0,vmax=100 if label=="Row %" else max(1,cm.max()))
        for i in range(len(cm)):
            for j in range(len(cm)):
                value=values[i,j]
                text="N/A" if not np.isfinite(value) else (f"{value:.1f}" if label=="Row %" else str(int(value)))
                ax.text(j,i,text,ha="center",va="center",color="white" if value>im.norm.vmax/2 else "black")
        ax.set(xticks=range(len(cm)),yticks=range(len(cm)),xticklabels=class_names,
               yticklabels=class_names,xlabel="Predicted",ylabel="True",title=label)
    fig.suptitle(title,fontsize=8)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def plot_benchmark(curves, output_dir):
    import matplotlib.pyplot as plt
    output = Path(output_dir)
    for scenario in curves.scenario.unique():
        for artifact in curves.artifact.unique():
            subset=curves[(curves.scenario==scenario)&(curves.artifact==artifact)]
            fig,axes=plt.subplots(1,4,figsize=(17,4),constrained_layout=True)
            for name,group in subset.groupby("model"):
                avg=group.groupby("severity")[["accuracy","balanced_accuracy","ece","brier"]].mean()
                for ax,metric in zip(axes,("accuracy","balanced_accuracy","ece","brier")):
                    ax.plot(avg.index,avg[metric],marker="o",label=name)
                    ax.set(xlabel="Artifact severity",ylabel=metric)
                    ax.grid(alpha=.25)
            axes[0].legend(fontsize=6)
            fig.suptitle(f"{artifact}: contaminated {scenario}; clean-validation temperature fixed")
            fig.savefig(output/f"curves_{artifact}_{scenario}.png",dpi=200)
            fig.savefig(output/f"curves_{artifact}_{scenario}.pdf")
            plt.close(fig)
