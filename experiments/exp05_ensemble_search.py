"""
Experiment 05: Exhaustive ensemble search over model combinations.

Takes the per-sample probability outputs from exp01 (GBT), exp02 (ResNet),
and exp03 (MLP) and tries every possible combination to find the best ensemble.

Two ensemble strategies:
1. Equal-weight averaging: for every subset of 2-5 models, average their
   probabilities and threshold-search for the best cutoff
2. Weighted blending: for ResNet + GBT + MLP triplets, try various weight
   combinations (e.g., 60% ResNet + 20% GBT + 20% MLP)

This is a post-hoc analysis -- it uses CV probabilities from prior experiments,
so no new models are trained. The goal is to see if combining models with
different strengths (ResNet's sensitivity + GBT's specificity) yields a
better overall classifier.

Depends on: exp01, exp02, exp03 must be run first to produce .pkl files.
"""
import yaml
import numpy as np
import pickle
from itertools import combinations

from strep_lib import OUTPUT_DIR
from strep_lib.evaluate import threshold_search

with open("experiments/configs/exp05_ensemble_search.yaml") as f:
    cfg = yaml.safe_load(f)


def load_model_probs():
    """Load per-sample probabilities saved by earlier experiments."""
    probs = {}
    for pkl_name in ["exp01_baseline_gbt.pkl", "exp02_resnet18.pkl", "exp03_mlp_variants.pkl"]:
        path = OUTPUT_DIR / pkl_name
        if path.exists():
            with open(path, "rb") as f:
                d = pickle.load(f)
            if "probs" in d:
                probs.update(d["probs"])
    return probs


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    probs = load_model_probs()
    if not probs:
        print("No model probability files found. Run exp01-03 first.")
        return

    thresholds = cfg["evaluation"]["thresholds"]
    model_names = list(probs.keys())
    labels = None

    # Grab labels from any available experiment output
    for pkl_name in ["exp01_baseline_gbt.pkl"]:
        path = OUTPUT_DIR / pkl_name
        if path.exists():
            with open(path, "rb") as f:
                d = pickle.load(f)
            if "train_labels" in d:
                labels = d["train_labels"]
                break

    if labels is None:
        print("No labels found.")
        return

    results = []
    print(f"Searching ensembles over {len(model_names)} models...")

    # Strategy 1: equal-weight average of every 2-5 model subset
    for r in range(2, min(len(model_names) + 1, 6)):
        for combo in combinations(model_names, r):
            combo_probs = np.mean([probs[m] for m in combo], axis=0)
            result = threshold_search(combo_probs, labels, thresholds)
            result["name"] = "+".join(combo)
            results.append(result)

    # Strategy 2: weighted blending for ResNet + GBT + MLP triplets
    for w_resnet in [0.4, 0.5, 0.6, 0.7]:
        for w_gbt in [0.1, 0.2, 0.3]:
            w_mlp = 1.0 - w_resnet - w_gbt
            if w_mlp < 0:
                continue
            for rn in [m for m in model_names if "ResNet" in m or "resnet" in m]:
                for gn in [m for m in model_names if "GBT" in m]:
                    for mn in [m for m in model_names if "MLP" in m or "mlp" in m]:
                        wp = w_resnet * probs[rn] + w_gbt * probs[gn] + w_mlp * probs[mn]
                        result = threshold_search(wp, labels, thresholds)
                        result["name"] = f"W({rn}:{w_resnet}+{gn}:{w_gbt}+{mn}:{w_mlp:.1f})"
                        results.append(result)

    # Sort by accuracy (correct count), break ties by fewer missed strep cases
    results.sort(key=lambda x: (-x["correct"], x["missed"]))
    print(f"\nTop 10 Ensembles:")
    for r in results[:10]:
        print(f"  {r['name']:>50s}  {r['correct']}/{r['total']}  miss={r['missed']} fp={r['fp']}")

    with open(OUTPUT_DIR / "exp05_ensemble_search.pkl", "wb") as f:
        pickle.dump({"results": results}, f)
    print(f"\nSaved {len(results)} ensemble results.")


if __name__ == "__main__":
    main()
