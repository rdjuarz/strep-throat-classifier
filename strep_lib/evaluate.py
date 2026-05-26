"""
Evaluation metrics, threshold search, and visualization for classification results.

The key function is threshold_search(), which finds the decision threshold that
maximizes correct predictions. Medical classifiers often use thresholds other
than 0.5 because the cost of missing a strep case (false negative) is different
from a false alarm (false positive).

Plotting functions generate confusion matrices and ROC curves saved as PNGs
for the results directory.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve,
    precision_score, recall_score,
)


def compute_metrics(probs, labels, threshold=0.5):
    """Compute a full set of classification metrics at a given threshold."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "auc_roc": float(roc_auc_score(labels, probs)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def threshold_search(probs, labels, thresholds=None):
    """Find the decision threshold that maximizes correct predictions.

    Sweeps through candidate thresholds and returns the one with the highest
    accuracy. Also reports sensitivity (strep detection rate) and specificity
    (healthy detection rate) at that threshold.
    """
    if thresholds is None:
        thresholds = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
    best_result = None
    for t in thresholds:
        preds = (probs >= t).astype(int)
        correct = (preds == labels).sum()
        missed = ((preds == 0) & (labels == 1)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        n_pos = labels.sum()
        n_neg = len(labels) - n_pos
        result = {
            "threshold": t,
            "correct": int(correct),
            "total": len(labels),
            "missed": int(missed),
            "fp": int(fp),
            "accuracy": correct / len(labels),
            "sensitivity": 1 - missed / n_pos if n_pos > 0 else 0.0,
            "specificity": 1 - fp / n_neg if n_neg > 0 else 0.0,
        }
        if best_result is None or correct > best_result["correct"]:
            best_result = result
    return best_result


def print_results_table(results, title="Results"):
    """Pretty-print a comparison table of model results."""
    print(f"\n{'='*90}")
    print(title)
    print(f"{'='*90}")
    print(f"  {'Config':>30s}  {'Score':>7s}  {'@t':>5s}  {'Miss':>4s}  {'FP':>4s}  {'Sens':>5s}  {'Spec':>5s}")
    for r in results:
        n = r["total"]
        print(f"  {r['name']:>30s}  {r['correct']:>3d}/{n}  {r['threshold']:.2f}   "
              f"{r['missed']:>3d}   {r['fp']:>3d}  {r['sensitivity']:.0%}   {r['specificity']:.0%}")


def plot_confusion_matrix(labels, preds, save_path):
    """Save a confusion matrix heatmap as a PNG."""
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(labels, probs, save_path, label=None):
    """Save an ROC curve plot as a PNG."""
    auc = roc_auc_score(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"{label or 'Model'} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
