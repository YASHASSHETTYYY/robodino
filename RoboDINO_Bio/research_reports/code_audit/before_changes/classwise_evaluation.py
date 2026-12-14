"""Export DREAMER class-wise metrics and confusion matrices without retraining.

Run: python classwise_evaluation.py --results-dir RoboDINO_Bio/results
NumPy is needed to read predictions; Matplotlib is needed to plot them.
"""

import argparse
import csv
import math
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR",str(Path.cwd()/".cache"/"matplotlib"))


def metrics_from_cm(matrix, class_names=("low", "mid", "high")):
    """Rows are true labels; columns are predictions. Class accuracy is recall.

    Undefined recall/specificity is NaN. Undefined precision/F1 is zero,
    matching classification_report(zero_division=0). Macro-F1 includes all labels.
    """
    names = list(class_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Class names must be nonempty and unique.")
    cm = [list(row) for row in matrix]
    n = len(names)
    if len(cm) != n or any(len(row) != n for row in cm):
        raise ValueError("Confusion matrix must be square and match class names.")
    for row in cm:
        for value in row:
            if not math.isfinite(float(value)) or value < 0 or int(value) != value:
                raise ValueError("Confusion matrix entries must be finite nonnegative counts.")
    cm = [[int(value) for value in row] for row in cm]
    total = sum(map(sum, cm))
    if total == 0:
        raise ValueError("Cannot evaluate an empty test set.")
    rows = []
    for i, name in enumerate(names):
        tp = cm[i][i]
        support = sum(cm[i])
        predicted = sum(row[i] for row in cm)
        fn, fp = support - tp, predicted - tp
        tn = total - tp - fn - fp
        recall = tp / support if support else math.nan
        rows.append({
            "class": name, "support": support, "correct": tp,
            "predicted_count": predicted,
            "class_accuracy_pct": 100 * recall,
            "precision_pct": 100 * tp / predicted if predicted else 0.0,
            "recall_pct": 100 * recall,
            "f1_pct": 200 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "specificity_pct": 100 * tn / (tn + fp) if tn + fp else math.nan,
        })
    recalls = [row["recall_pct"] for row in rows if row["support"]]
    summary = {
        "n_test_windows": total,
        "accuracy_pct": 100 * sum(cm[i][i] for i in range(n)) / total,
        "balanced_accuracy_pct": sum(recalls) / len(recalls),
        "macro_f1_pct": sum(row["f1_pct"] for row in rows) / n,
    }
    return cm, rows, summary


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_prediction_cm(path, target, fold, class_names):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        if "target" in data and str(data["target"].item()) != target:
            raise ValueError(f"{path.name}: target differs from {target!r}.")
        if "fold" in data and int(data["fold"].item()) != fold:
            raise ValueError(f"{path.name}: fold metadata does not match requested fold.")
        if "class_names" in data and data["class_names"].tolist() != list(class_names):
            raise ValueError(f"{path.name}: class order differs from {class_names}.")
        if "target" not in data:
            print(f"Legacy predictions: {path.name}; using explicitly requested target={target}.")
        y, probs = np.asarray(data["y"]), np.asarray(data["probs"])
        n = len(class_names)
        if y.ndim != 1 or not len(y) or probs.shape != (len(y), n):
            raise ValueError(f"{path.name}: invalid label/probability shape.")
        if not np.isfinite(y).all() or not np.equal(y, np.floor(y)).all():
            raise ValueError(f"{path.name}: labels must be finite integers.")
        if (y < 0).any() or (y >= n).any():
            raise ValueError(f"{path.name}: labels outside the expected class range.")
        if (not np.isfinite(probs).all() or (probs < 0).any() or
                (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-4)):
            raise ValueError(f"{path.name}: invalid class probabilities.")
        cm = np.zeros((n, n), dtype=np.int64)
        np.add.at(cm, (y.astype(np.int64), probs.argmax(axis=1)), 1)
        return cm.tolist()


def plot_cm(cm, names, title, output_stem, show=False):
    import numpy as np
    import matplotlib.pyplot as plt

    counts = np.asarray(cm)
    support = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(100.0 * counts, support,
                            out=np.full(counts.shape, np.nan), where=support > 0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, values, label in zip(axes, [counts, percentages], ["Counts", "Row percentages"]):
        im = ax.imshow(values, cmap="Blues", vmin=0,
                       vmax=100 if label == "Row percentages" else max(1, counts.max()))
        for i in range(len(names)):
            for j in range(len(names)):
                value = values[i, j]
                text = "N/A" if not np.isfinite(value) else (
                    f"{value:.1f}%" if label == "Row percentages" else str(int(value)))
                ax.text(j, i, text, ha="center", va="center",
                        color="white" if np.isfinite(value) and value > im.norm.vmax / 2 else "black")
        ax.set(xticks=range(len(names)), yticks=range(len(names)),
               xticklabels=names, yticklabels=names,
               xlabel="Predicted class", ylabel="True class", title=label)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    for ext in ("png", "pdf"):
        fig.savefig(f"{output_stem}.{ext}", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def evaluate_saved_predictions(results_dir, target="arousal", fold=0,
                               class_names=("low", "mid", "high"),
                               extra_cms=None, show_runs=(), make_plots=True):
    """Evaluate all saved runs plus optional exact matrices from the live kernel.

    extra_cms maps run names to matrices for this target/fold. It supports the
    existing bal_records/rem_rows results without needing another training run.
    """
    results_dir = Path(results_dir)
    matrices = dict(extra_cms or {})
    prefix = f"preds_fold{fold}_"
    for path in sorted(results_dir.glob(f"{prefix}*.npz")):
        matrices[path.stem[len(prefix):]] = load_prediction_cm(path, target, fold, class_names)
    if not matrices:
        print(f"No saved predictions or live confusion matrices found in {results_dir.resolve()}.")
        print("Exact class-wise metrics cannot be recovered from aggregate notebook outputs.")
        print("After training, rerun this evaluation cell; future runs now save predictions automatically.")
        return [], []

    # Validate every matrix before writing reports.
    evaluated = {name: metrics_from_cm(cm, class_names) for name, cm in matrices.items()}
    output_dir = results_dir / f"classwise_{target}_fold{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)
    class_rows, summary_rows = [], []
    for name, (cm, rows, summary) in sorted(evaluated.items()):
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
        class_rows.extend({"run": name, "target": target, "fold": fold, **row} for row in rows)
        summary_rows.append({"run": name, "target": target, "fold": fold, **summary})
        write_csv(output_dir / f"{safe_name}_cm_counts.csv", [
            {"true_class": label, **dict(zip(class_names, row))}
            for label, row in zip(class_names, cm)])
        write_csv(output_dir / f"{safe_name}_cm_row_percent.csv", [
            {"true_class": label, **{col: 100 * value / sum(row) if sum(row) else math.nan
                                     for col, value in zip(class_names, row)}}
            for label, row in zip(class_names, cm)])
        print(f"\n{name}: accuracy={summary['accuracy_pct']:.2f}%, "
              f"balanced accuracy={summary['balanced_accuracy_pct']:.2f}%, "
              f"macro-F1={summary['macro_f1_pct']:.2f}%")
        print("Class      Support    Class accuracy (recall)    Precision       F1")
        for row in rows:
            print(f"{row['class']:<10} {row['support']:>7} {row['recall_pct']:>24.2f}% "
                  f"{row['precision_pct']:>11.2f}% {row['f1_pct']:>8.2f}%")
        if make_plots:
            plot_cm(cm, class_names, f"{name} | DREAMER {target}, fold {fold}",
                    output_dir / f"{safe_name}_confusion", show=name in show_runs)
    write_csv(output_dir / "classwise_metrics.csv", class_rows)
    write_csv(output_dir / "model_comparison.csv", summary_rows)
    print(f"\nSaved class-wise CSVs and confusion matrices to {output_dir.resolve()}")
    print("These are window-level metrics. Overlapping windows are correlated; use subject-level CIs.")
    return class_rows, summary_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path.cwd() / "RoboDINO_Bio" / "results")
    parser.add_argument("--target", choices=["arousal", "valence", "dominance"], default="arousal")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    evaluate_saved_predictions(args.results_dir, args.target, args.fold, make_plots=not args.no_plots)
