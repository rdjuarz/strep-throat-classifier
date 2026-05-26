"""Experiment 07: Two-stage cascade — ResNet catches all, GBT/MLP filters FPs."""
import yaml
import numpy as np
import pickle

from strep_lib import OUTPUT_DIR
from strep_lib.evaluate import threshold_search, print_results_table

with open("configs/exp07_cascade.yaml") as f:
    cfg = yaml.safe_load(f)


def load_holdout_probs():
    path = OUTPUT_DIR / "exp06_holdout_eval.pkl"
    if not path.exists():
        print("Run exp06 first.")
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_holdout_probs()
    if data is None:
        return

    test_probs = data["test_probs"]
    test_labels = data["test_labels"]
    thresholds = cfg["evaluation"]["thresholds"]
    n = len(test_labels)

    resnet_probs = test_probs.get("ResNet18", np.zeros(n))
    gbt_probs = test_probs.get("GBT_v2", np.zeros(n))
    mlp_probs = test_probs.get("MLP_small", np.zeros(n))

    results = []

    # Strategy 1: GBT gatekeeper
    for rt in [0.15, 0.2, 0.25]:
        for gt in [0.4, 0.5, 0.6]:
            preds = np.zeros(n, dtype=int)
            resnet_pos = resnet_probs >= rt
            preds[resnet_pos] = 1
            override = resnet_pos & (gbt_probs < gt)
            preds[override] = 0
            correct = (preds == test_labels).sum()
            missed = ((preds == 0) & (test_labels == 1)).sum()
            fp = ((preds == 1) & (test_labels == 0)).sum()
            results.append({
                "name": f"GBT_gate(R@{rt},G@{gt})",
                "correct": int(correct), "total": n,
                "missed": int(missed), "fp": int(fp),
                "threshold": rt,
                "sensitivity": 1 - missed / test_labels.sum(),
                "specificity": 1 - fp / (n - test_labels.sum()),
            })

    # Strategy 2: Weighted cascade
    for wr in [0.4, 0.5, 0.6, 0.7]:
        for wg in [0.1, 0.2, 0.3]:
            wm = round(1.0 - wr - wg, 2)
            if wm < 0:
                continue
            combined = wr * resnet_probs + wg * gbt_probs + wm * mlp_probs
            for t in thresholds:
                preds = (combined >= t).astype(int)
                correct = (preds == test_labels).sum()
                missed = ((preds == 0) & (test_labels == 1)).sum()
                fp = ((preds == 1) & (test_labels == 0)).sum()
                results.append({
                    "name": f"W(R{wr}+G{wg}+M{wm})@{t}",
                    "correct": int(correct), "total": n,
                    "missed": int(missed), "fp": int(fp),
                    "threshold": t,
                    "sensitivity": 1 - missed / test_labels.sum() if test_labels.sum() > 0 else 0,
                    "specificity": 1 - fp / (n - test_labels.sum()) if (n - test_labels.sum()) > 0 else 0,
                })

    # Strategy 3: Majority vote cascade
    for rt in [0.15, 0.2]:
        for gt in [0.4, 0.5]:
            for mt in [0.4, 0.5]:
                votes = ((resnet_probs >= rt).astype(int) +
                         (gbt_probs >= gt).astype(int) +
                         (mlp_probs >= mt).astype(int))
                preds = (votes >= 2).astype(int)
                correct = (preds == test_labels).sum()
                missed = ((preds == 0) & (test_labels == 1)).sum()
                fp = ((preds == 1) & (test_labels == 0)).sum()
                results.append({
                    "name": f"Vote(R@{rt},G@{gt},M@{mt})",
                    "correct": int(correct), "total": n,
                    "missed": int(missed), "fp": int(fp),
                    "threshold": rt,
                    "sensitivity": 1 - missed / test_labels.sum() if test_labels.sum() > 0 else 0,
                    "specificity": 1 - fp / (n - test_labels.sum()) if (n - test_labels.sum()) > 0 else 0,
                })

    results.sort(key=lambda x: (-x["correct"], x["missed"]))
    print_results_table(results[:20], title="Exp07: Cascade Strategies (Top 20)")

    with open(OUTPUT_DIR / "exp07_cascade.pkl", "wb") as f:
        pickle.dump({"results": results, "test_labels": test_labels}, f)
    print(f"\nSaved {len(results)} cascade results.")


if __name__ == "__main__":
    main()
