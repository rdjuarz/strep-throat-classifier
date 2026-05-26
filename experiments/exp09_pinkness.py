"""
Experiment 09: Pinkness/inflammation features (v4 channels) for GBT.

The key breakthrough experiment. v2 features used basic color channels
(saturation, darkness, etc.) but couldn't distinguish between healthy pink
and inflammatory red. v4 introduces a "pinkness" channel defined as:

    pinkness = redness * (1 - saturation)

This separates:
- Healthy throats: pink (high redness, low saturation) -> high pinkness
- Strep throats: angry red/inflamed (high redness, HIGH saturation) -> low pinkness

Additional v4 channels: inflammation (redness * saturation -- the inverse),
plus saturation, redness_ratio, and darkness for context.

Three experiment groups:
1. v2 baselines: same features as exp01, on holdout set (for direct comparison)
2. v4 pinkness: the new channel set on holdout set
3. v4 + symptoms: concatenate self-reported symptom columns (fever, sore throat,
   etc.) with image features to test whether patient-reported data helps

Result: v4 pinkness GBT = 19/24 (79.2%), our best single model. Adding
symptoms actually hurt performance (17/24) -- at 120 samples the symptom
distributions are too similar between classes to provide useful signal.
"""
import yaml
import numpy as np
import pickle

from strep_lib import OUTPUT_DIR, SEED, NUM_FOLDS, IMAGE_SIZE, SYMPTOM_COLS
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_normalized_images
from strep_lib.features import compute_channel_maps_v2, compute_channel_maps_v4, extract_all_features, build_deviation_features
from strep_lib.models import get_gbt_pipeline
from strep_lib.evaluate import threshold_search, print_results_table

with open("experiments/configs/exp09_pinkness.yaml") as f:
    cfg = yaml.safe_load(f)


def run_holdout_experiment(name, train_images, test_images, train_labels, test_labels,
                           channel_fn, gbt_params, thresholds, use_scaler=False):
    """Train on full training set and evaluate on holdout with given channel function.

    Returns both train and test probabilities -- train probs are needed by
    exp12 (multimodal) for late fusion where the GBT output becomes an input
    feature to a second-stage classifier.
    """
    all_train, ch_names = extract_all_features(train_images, channel_fn)
    all_test, _ = extract_all_features(test_images, channel_fn, ch_names)
    template = {ch: np.mean(all_train[ch], axis=0) for ch in ch_names}

    X_train = np.array([
        build_deviation_features(ch_names, {ch: all_train[ch][i] for ch in ch_names}, template)
        for i in range(len(train_images))
    ])
    X_test = np.array([
        build_deviation_features(ch_names, {ch: all_test[ch][i] for ch in ch_names}, template)
        for i in range(len(test_images))
    ])

    pipe = get_gbt_pipeline(**gbt_params, use_scaler=use_scaler)
    pipe.fit(X_train, train_labels)
    train_probs = pipe.predict_proba(X_train)[:, 1]
    test_probs = pipe.predict_proba(X_test)[:, 1]

    result = threshold_search(test_probs, test_labels, thresholds)
    result["name"] = name
    return result, test_probs, train_probs


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    train_labels = train_df["label_int"].values
    test_labels = test_df["label_int"].values
    thresholds = cfg["evaluation"]["thresholds"]

    print("Loading images...")
    train_images = load_normalized_images(train_df)
    test_images = load_normalized_images(test_df)

    results = []
    test_probs = {}
    use_scaler = cfg["model"].get("use_scaler", False)

    # --- Group 1: v2 baselines (for direct comparison with v4) ---
    for model_cfg in cfg["model"]["configs"]:
        name_v2 = f"v2_baseline_{model_cfg['n_estimators']}_d{model_cfg['max_depth']}"
        params = {k: v for k, v in model_cfg.items() if k != "name"}
        params["random_state"] = SEED
        r, tp, _ = run_holdout_experiment(
            name_v2, train_images, test_images, train_labels, test_labels,
            compute_channel_maps_v2, params, thresholds, use_scaler=use_scaler
        )
        results.append(r)
        test_probs[name_v2] = tp
        print(f"  {name_v2}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Group 2: v4 pinkness features (the key innovation) ---
    for model_cfg in cfg["model"]["configs"]:
        name = model_cfg["name"]
        params = {k: v for k, v in model_cfg.items() if k != "name"}
        params["random_state"] = SEED
        r, tp, _ = run_holdout_experiment(
            name, train_images, test_images, train_labels, test_labels,
            compute_channel_maps_v4, params, thresholds, use_scaler=use_scaler
        )
        results.append(r)
        test_probs[name] = tp
        print(f"  {name}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Group 3: v4 pinkness + self-reported symptoms ---
    # Tests whether adding patient-reported symptoms (fever, sore throat, etc.)
    # improves classification beyond image features alone
    for model_cfg in cfg["model"]["configs"]:
        name_sym = f"{model_cfg['name']}_symptoms"
        params = {k: v for k, v in model_cfg.items() if k != "name"}
        params["random_state"] = SEED

        all_train, ch_names = extract_all_features(train_images, compute_channel_maps_v4)
        all_test, _ = extract_all_features(test_images, compute_channel_maps_v4, ch_names)
        template = {ch: np.mean(all_train[ch], axis=0) for ch in ch_names}

        X_train_img = np.array([
            build_deviation_features(ch_names, {ch: all_train[ch][i] for ch in ch_names}, template)
            for i in range(len(train_images))
        ])
        X_test_img = np.array([
            build_deviation_features(ch_names, {ch: all_test[ch][i] for ch in ch_names}, template)
            for i in range(len(test_images))
        ])

        # Concatenate 7 binary symptom columns alongside image features
        train_symptoms = train_df[SYMPTOM_COLS].values.astype(np.float32)
        test_symptoms = test_df[SYMPTOM_COLS].values.astype(np.float32)
        X_train_combined = np.hstack([X_train_img, train_symptoms])
        X_test_combined = np.hstack([X_test_img, test_symptoms])

        pipe = get_gbt_pipeline(**params, use_scaler=use_scaler)
        pipe.fit(X_train_combined, train_labels)
        tp = pipe.predict_proba(X_test_combined)[:, 1]

        r = threshold_search(tp, test_labels, thresholds)
        r["name"] = name_sym
        results.append(r)
        test_probs[name_sym] = tp
        print(f"  {name_sym}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    print_results_table(results, title="Exp09: Pinkness Features")

    with open(OUTPUT_DIR / "exp09_pinkness.pkl", "wb") as f:
        pickle.dump({
            "test_probs": test_probs, "test_labels": test_labels,
            "train_labels": train_labels, "results": results,
        }, f)
    print("Saved to exp09_pinkness.pkl")


if __name__ == "__main__":
    main()
