"""Trial aggregation and participant-clustered evaluation for EEG research."""
import numpy as np
from scipy.special import softmax
from robodino_benchmark import validate_predictions
from classwise_evaluation import metrics_from_cm


def aggregate_trials(logits,y,subject_trial_keys):
    """Average probabilities within each subject/trial, never across subjects."""
    z,y=validate_predictions(logits,y)
    keys=np.asarray(subject_trial_keys)
    if keys.shape!=(len(y),2):raise ValueError("Expected one subject/trial key per window.")
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    probabilities=np.zeros((len(unique),z.shape[1]))
    np.add.at(probabilities,inverse,softmax(z,axis=1))
    counts=np.bincount(inverse)
    probabilities/=counts[:,None]
    trial_labels=np.empty(len(unique),dtype=int)
    for index in range(len(unique)):
        values=np.unique(y[inverse==index])
        if len(values)!=1:raise ValueError("Inconsistent ground-truth labels within a subject/trial.")
        trial_labels[index]=values[0]
    return np.log(np.maximum(probabilities,1e-12)),trial_labels,unique


def equal_trial_indices(metadata,max_per_trial):
    """Choose evenly spaced windows per trial without using labels."""
    if max_per_trial<1:raise ValueError("max_per_trial must be positive.")
    selected=[]
    for indices in metadata.groupby(["subject","trial_idx"],sort=True).indices.values():
        indices=np.asarray(indices)
        positions=np.linspace(0,len(indices)-1,min(len(indices),max_per_trial)).round().astype(int)
        selected.extend(indices[positions])
    return np.asarray(sorted(selected),dtype=int)


def labels_to_cm(y,pred,n_classes=3):
    y,pred=np.asarray(y),np.asarray(pred)
    if y.shape!=pred.shape or y.ndim!=1 or not len(y):raise ValueError("Invalid labels/predictions.")
    if not isinstance(n_classes,(int,np.integer)) or n_classes<2:raise ValueError('Invalid number of classes.')
    for value in (y,pred):
        if (not (np.issubdtype(value.dtype,np.integer) or np.issubdtype(value.dtype,np.floating))
            or not np.isfinite(value).all() or not np.equal(value,np.floor(value)).all()):
            raise ValueError('Class labels must be finite integers, not fractional values or strings.')
    y,pred=y.astype(np.int64),pred.astype(np.int64)
    if min(y.min(),pred.min())<0 or max(y.max(),pred.max())>=n_classes:raise ValueError("Invalid class.")
    cm=np.zeros((n_classes,n_classes),dtype=int)
    np.add.at(cm,(y,pred),1)
    return cm


def discrete_metrics(cm):
    _,classes,summary=metrics_from_cm(cm)
    return np.asarray([summary['accuracy_pct'],summary['macro_f1_pct'],summary['balanced_accuracy_pct'],
                       np.nanmean([row['specificity_pct'] for row in classes])])


def clustered_seed_summary(predictions,n_boot=1000,seed=42):
    """Average seed-specific metrics; bootstrap participants, preserving seeds.

    predictions maps training seeds to dicts containing y, pred, subject, keys.
    Repeated seeds are not treated as additional independent participants.
    """
    seeds=sorted(predictions)
    if not seeds:raise ValueError("No seed predictions.")
    if not isinstance(n_boot,(int,np.integer)) or n_boot<1:raise ValueError('n_boot must be a positive integer.')
    first=predictions[seeds[0]]
    for value in predictions.values():
        keys=np.asarray(value['keys'])
        if keys.shape!=(len(value['y']),2) or len(np.unique(keys,axis=0))!=len(keys):
            raise ValueError('Expected unique subject/trial identities.')
        if not np.array_equal(keys[:,0],value['subject']):raise ValueError('Subject identities disagree with trial keys.')
        for key in ('y','subject','keys'):
            if not np.array_equal(value[key],first[key]):raise ValueError("Seed predictions do not align.")
    subjects=np.unique(first['subject'])
    matrices=np.asarray([[labels_to_cm(value['y'][value['subject']==subject],
        value['pred'][value['subject']==subject]) for subject in subjects]
        for value in (predictions[s] for s in seeds)])
    estimates=np.asarray([discrete_metrics(seed_cms.sum(0)) for seed_cms in matrices])
    rng=np.random.default_rng(seed)
    draws=[]
    for _ in range(n_boot):
        indices=rng.integers(len(subjects),size=len(subjects))
        draws.append(np.mean([discrete_metrics(cms[indices].sum(0)) for cms in matrices],axis=0))
    return dict(point=estimates.mean(0),seed_std=estimates.std(0,ddof=1) if len(seeds)>1 else np.full(4,np.nan),
                ci_lo=np.percentile(draws,2.5,axis=0),ci_hi=np.percentile(draws,97.5,axis=0),
                per_seed=estimates,n_subjects=len(subjects),n_trials=len(first['y']))
