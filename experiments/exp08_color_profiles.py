"""
Experiment 08: Class-conditional color profiles for GBT.

Instead of comparing each image to the overall average (like v2 features),
this experiment builds separate "strep template" and "healthy template" by
averaging the LAB color values of each class in the training set. Each image
is then scored by its LAB distance to both templates.

Features extracted:
- dist_strep: per-pixel Euclidean distance to the average strep throat
- dist_healthy: per-pixel Euclidean distance to the average healthy throat
- dist_ratio: dist_healthy / (dist_strep + dist_healthy) -- higher = more strep-like

Two configurations:
1. CP_dist_only: just the 3 distance-based features
2. CP_v2_combined: distance features + standard v2 deviation features

Result: Color profiles add a different perspective but don't beat v2 alone.
The ratio feature (how much more "strep-like" vs "healthy-like" each region
looks) is informative but redundant with what redness/saturation already capture.
"""
import yaml
import cv2
import numpy as np
import pickle

from strep_lib import OUTPUT_DIR, SEED, NUM_FOLDS, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_normalized_images
from strep_lib.features import (
    compute_channel_maps_v2, compute_color_profile_features,
    compute_grid_features, extract_all_features, build_deviation_features,
)
from strep_lib.models import get_gbt_pipeline
from strep_lib.evaluate import threshold_search, print_results_table

with open("experiments/configs/exp08_color_profiles.yaml") as f:
    cfg = yaml.safe_load(f)


def compute_class_templates(images, labels, size=IMAGE_SIZE):
    """Build average LAB images for strep-positive and healthy classes.

    These templates represent what a "typical" strep throat and "typical"
    healthy throat look like in LAB color space, spatially aligned.
    """
    strep_lab = []
    healthy_lab = []
    for img, label in zip(images, labels):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab = cv2.resize(lab, (size, size))
        if label == 1:
            strep_lab.append(lab)
        else:
            healthy_lab.append(lab)
    return np.mean(strep_lab, axis=0), np.mean(healthy_lab, axis=0)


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

    # Extract standard v2 features for the combined configuration
    all_v2_train, ch_names_v2 = extract_all_features(train_images, compute_channel_maps_v2)
    all_v2_test, _ = extract_all_features(test_images, compute_channel_maps_v2, ch_names_v2)

    test_probs = {}

    # Build class-conditional templates from training data
    strep_tmpl, healthy_tmpl = compute_class_templates(train_images, train_labels)
    template_v2 = {ch: np.mean(all_v2_train[ch], axis=0) for ch in ch_names_v2}

    configs = [
        ("CP_dist_only", ["dist_strep", "dist_healthy", "dist_ratio"], False),
        ("CP_v2_combined", ["dist_strep", "dist_healthy", "dist_ratio"] + ch_names_v2, True),
    ]

    results = []
    for name, feat_channels, use_v2 in configs:
        X_train_parts, X_test_parts = [], []
        for i, img in enumerate(train_images):
            # Compute distance to strep and healthy templates
            cp = compute_color_profile_features(img, strep_tmpl, healthy_tmpl)
            feats = [compute_grid_features(cp[ch]) for ch in ["dist_strep", "dist_healthy", "dist_ratio"]]
            if use_v2:
                # Append standard v2 deviation features
                for ch in ch_names_v2:
                    feats.append(compute_grid_features(all_v2_train[ch][i] - template_v2[ch]))
            X_train_parts.append(np.concatenate(feats))
        for i, img in enumerate(test_images):
            cp = compute_color_profile_features(img, strep_tmpl, healthy_tmpl)
            feats = [compute_grid_features(cp[ch]) for ch in ["dist_strep", "dist_healthy", "dist_ratio"]]
            if use_v2:
                for ch in ch_names_v2:
                    feats.append(compute_grid_features(all_v2_test[ch][i] - template_v2[ch]))
            X_test_parts.append(np.concatenate(feats))

        X_train = np.array(X_train_parts)
        X_test = np.array(X_test_parts)

        pipe = get_gbt_pipeline(n_estimators=200, max_depth=5, random_state=SEED)
        pipe.fit(X_train, train_labels)
        probs = pipe.predict_proba(X_test)[:, 1]
        test_probs[name] = probs

        r = threshold_search(probs, test_labels, thresholds)
        r["name"] = name
        results.append(r)
        print(f"  {name}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    print_results_table(results, title="Exp08: Color Profiles")

    with open(OUTPUT_DIR / "exp08_color_profiles.pkl", "wb") as f:
        pickle.dump({
            "test_probs": test_probs, "test_labels": test_labels,
            "train_labels": train_labels, "results": results,
        }, f)
    print("Saved to exp08_color_profiles.pkl")


if __name__ == "__main__":
    main()
