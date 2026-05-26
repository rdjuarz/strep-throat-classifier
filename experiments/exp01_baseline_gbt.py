"""
Experiment 01: Baseline GBT on v2 color channel deviation features.

Establishes the performance floor using gradient boosted trees on hand-crafted
color features. Each image is converted to 5 color channels (saturation, darkness,
whiteness, yellowness, redness_ratio), divided into a 14x14 spatial grid, and
compared against the training set average to produce deviation features. These
deviation features capture how much each image region differs from "typical,"
which is the signal the GBT learns to classify on.

This experiment uses 5-fold cross-validation on the training set only -- no
holdout data is touched. Multiple GBT hyperparameter configs are swept
(varying n_estimators and max_depth) to find the best setup.
"""
import yaml
import numpy as np
import pickle

from strep_lib import OUTPUT_DIR, SEED, NUM_FOLDS, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_normalized_images
from strep_lib.features import compute_channel_maps_v2, extract_all_features, compute_grid_features, build_deviation_features
from strep_lib.models import get_gbt_pipeline
from strep_lib.evaluate import threshold_search, print_results_table

with open("experiments/configs/exp01_baseline_gbt.yaml") as f:
    cfg = yaml.safe_load(f)


def run_gbt_cv(name, images, labels, channel_fn, channel_names, gbt_params, thresholds):
    """Run 5-fold CV for one GBT config and return the best threshold result.

    The template (average spatial pattern) is recomputed per fold using only
    the training fold, so validation images never leak into the feature
    construction. This is critical -- if we built the template on all data,
    the deviation features would be biased toward the validation set.
    """
    all_channel_data, channel_names = extract_all_features(images, channel_fn, channel_names)
    folds = get_cv_folds(labels)
    n = len(labels)
    # Collect out-of-fold predictions so every sample gets scored exactly once
    all_probs = np.zeros(n)

    for fold, (train_idx, val_idx) in enumerate(folds):
        # Build the "average throat" template from training fold only
        template = {ch: np.mean(all_channel_data[ch][train_idx], axis=0) for ch in channel_names}

        # Deviation features = how each image's grid stats differ from the template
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

    # Search across thresholds to find the one that maximizes correct predictions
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

    # Sweep over GBT hyperparameter configs defined in the YAML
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

    # Save probabilities so exp05 (ensemble search) can combine these with other models
    with open(OUTPUT_DIR / "exp01_baseline_gbt.pkl", "wb") as f:
        pickle.dump({"results": results, "probs": all_probs,
                      "train_labels": train_df["label_int"].values}, f)
    print("Saved to exp01_baseline_gbt.pkl")


if __name__ == "__main__":
    main()
