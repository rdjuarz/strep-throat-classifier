"""Experiment 01: Baseline GBT on v2 color channel deviation features."""
import yaml
import numpy as np
import pickle

from strep_lib import IMAGE_DIR, PROCESSED_DIR, OUTPUT_DIR, SEED, NUM_FOLDS, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_normalized_images
from strep_lib.features import compute_channel_maps_v2, extract_all_features, compute_grid_features, build_deviation_features
from strep_lib.models import get_gbt_pipeline
from strep_lib.evaluate import threshold_search, print_results_table

with open("configs/exp01_baseline_gbt.yaml") as f:
    cfg = yaml.safe_load(f)


def run_gbt_cv(name, images, labels, channel_fn, channel_names, gbt_params, thresholds):
    all_channel_data, channel_names = extract_all_features(images, channel_fn, channel_names)
    folds = get_cv_folds(labels)
    n = len(labels)
    all_probs = np.zeros(n)

    for fold, (train_idx, val_idx) in enumerate(folds):
        template = {ch: np.mean(all_channel_data[ch][train_idx], axis=0) for ch in channel_names}
        X_train = np.array([
            build_deviation_features(channel_names, {ch: all_channel_data[ch][i:i+1][0] for ch in channel_names}, template)
            for i in train_idx
        ])
        X_val = np.array([
            build_deviation_features(channel_names, {ch: all_channel_data[ch][i:i+1][0] for ch in channel_names}, template)
            for i in val_idx
        ])
        pipe = get_gbt_pipeline(**gbt_params)
        pipe.fit(X_train, labels[train_idx])
        all_probs[val_idx] = pipe.predict_proba(X_val)[:, 1]

    result = threshold_search(all_probs, labels, thresholds)
    result["name"] = name
    return result, all_probs


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    thresholds = cfg["evaluation"]["thresholds"]
    channel_names = cfg["features"]["channels"]

    print("Loading images...")
    train_images = load_normalized_images(train_df)
    test_images = load_normalized_images(test_df)

    results = []
    all_probs = {}

    for model_cfg in cfg["model"]["configs"]:
        name = model_cfg["name"]
        params = {k: v for k, v in model_cfg.items() if k != "name"}
        params["random_state"] = SEED

        result, probs = run_gbt_cv(
            name, train_images, train_df["label_int"].values,
            compute_channel_maps_v2, channel_names, params, thresholds
        )
        results.append(result)
        all_probs[name] = probs
        print(f"  {name}: {result['correct']}/{result['total']} @ t={result['threshold']:.2f}")

    print_results_table(results, title="Exp01: Baseline GBT Results (CV)")

    with open(OUTPUT_DIR / "exp01_baseline_gbt.pkl", "wb") as f:
        pickle.dump({"results": results, "probs": all_probs,
                      "train_labels": train_df["label_int"].values}, f)
    print("Saved to exp01_baseline_gbt.pkl")


if __name__ == "__main__":
    main()
