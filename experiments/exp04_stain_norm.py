"""
Experiment 04: Reinhard stain normalization -- impact on all model types.

Medical images often have inconsistent lighting and color balance due to
different cameras, flash settings, and ambient light. Reinhard stain
normalization (originally designed for histopathology slides) maps each
image's LAB color distribution to match a reference distribution computed
from the training set mean/std.

This experiment compares GBT performance on raw (already brightness-normalized)
images vs. Reinhard-normalized images to see if standardizing color helps.

Result: Stain normalization actually hurt GBT performance. The color variation
between strep and healthy throats IS the signal -- normalizing it away removes
the very features the model needs. This makes sense: unlike histopathology
where stain variation is noise, throat redness/inflammation is diagnostic.
"""
import yaml
import cv2
import numpy as np
import pickle

from strep_lib import OUTPUT_DIR, SEED, NUM_FOLDS, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_images, load_normalized_images
from strep_lib.features import compute_channel_maps_v2, extract_all_features, compute_grid_features, build_deviation_features
from strep_lib.models import get_gbt_pipeline
from strep_lib.evaluate import threshold_search, print_results_table

with open("experiments/configs/exp04_stain_norm.yaml") as f:
    cfg = yaml.safe_load(f)


def reinhard_normalize(image_bgr, ref_mean, ref_std):
    """Map an image's LAB channels to match a reference mean and std.

    For each LAB channel: subtract the image's mean, divide by its std,
    multiply by the reference std, and add the reference mean. This forces
    all images to share the same color distribution.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        ch = lab[:, :, c]
        ch_mean, ch_std = ch.mean(), ch.std()
        if ch_std > 0:
            lab[:, :, c] = (ch - ch_mean) / ch_std * ref_std[c] + ref_mean[c]
    lab = np.clip(lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def compute_reference_stats(images):
    """Compute the average LAB mean and std across all training images.

    This becomes the target distribution that all images get mapped to.
    """
    all_means, all_stds = [], []
    for img in images:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        all_means.append([lab[:, :, c].mean() for c in range(3)])
        all_stds.append([lab[:, :, c].std() for c in range(3)])
    return np.mean(all_means, axis=0), np.mean(all_stds, axis=0)


def run_gbt_experiment(name, images, labels, gbt_params, thresholds):
    """Standard GBT 5-fold CV on v2 features (same as exp01)."""
    all_channel_data, channel_names = extract_all_features(images, compute_channel_maps_v2)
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
    return result


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    labels = train_df["label_int"].values
    thresholds = cfg["evaluation"]["thresholds"]

    print("Loading images...")
    # Load both normalized (our standard preprocessing) and raw versions
    norm_images = load_normalized_images(train_df)
    raw_images = load_images(train_df, use_processed=False)

    print("Computing reference stain statistics...")
    ref_mean, ref_std = compute_reference_stats(norm_images)
    stain_images = [reinhard_normalize(img, ref_mean, ref_std) for img in norm_images]

    # Compare each GBT config on raw vs. stain-normalized images
    results = []
    for mode_name, images in [("raw", norm_images), ("stain", stain_images)]:
        for model_cfg in cfg["model"]["gbt_configs"]:
            name = f"{model_cfg['name']}_{mode_name}"
            params = {k: v for k, v in model_cfg.items() if k != "name"}
            params["random_state"] = SEED
            result = run_gbt_experiment(name, images, labels, params, thresholds)
            results.append(result)
            print(f"  {name}: {result['correct']}/{result['total']}")

    print_results_table(results, title="Exp04: Stain Normalization Impact")

    with open(OUTPUT_DIR / "exp04_stain_norm.pkl", "wb") as f:
        pickle.dump({"results": results}, f)
    print("Saved to exp04_stain_norm.pkl")


if __name__ == "__main__":
    main()
