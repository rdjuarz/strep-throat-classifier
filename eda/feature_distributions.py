"""EDA: v2/v4 channel feature distributions by class, correlation matrix."""
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from strep_lib import IMAGE_DIR, IMAGE_SIZE
from strep_lib.data import load_dataframe, load_images
from strep_lib.anatomy import normalize_image
from strep_lib.features import compute_channel_maps_v2, compute_channel_maps_v4

FIGURES_DIR = Path("/app/results/figures")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    labels = df["label_int"].values

    print("Computing features for all images...")
    images = [normalize_image(img) for img in load_images(df)]

    v2_means = {ch: [] for ch in ["saturation", "darkness", "whiteness", "yellowness", "redness_ratio"]}
    v4_means = {ch: [] for ch in ["pinkness", "inflammation", "inflam_ratio", "sat_redness", "dark_redness"]}

    for img in images:
        v2 = compute_channel_maps_v2(img)
        v4 = compute_channel_maps_v4(img)
        for ch in v2_means:
            v2_means[ch].append(float(np.mean(v2[ch])))
        for ch in v4_means:
            v4_means[ch].append(float(np.mean(v4[ch])))

    # v2 feature distributions
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, ch in enumerate(v2_means):
        vals = np.array(v2_means[ch])
        axes[i].hist(vals[labels == 0], bins=15, alpha=0.6, color="green", label="Healthy")
        axes[i].hist(vals[labels == 1], bins=15, alpha=0.6, color="red", label="Strep")
        axes[i].set_title(ch)
        axes[i].legend(fontsize=8)
    fig.suptitle("v2 Channel Mean Distributions by Class", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "v2_feature_distributions.png", dpi=150)
    plt.close(fig)

    # v4 feature distributions
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for i, ch in enumerate(v4_means):
        vals = np.array(v4_means[ch])
        axes[i].hist(vals[labels == 0], bins=15, alpha=0.6, color="green", label="Healthy")
        axes[i].hist(vals[labels == 1], bins=15, alpha=0.6, color="red", label="Strep")
        axes[i].set_title(ch)
        axes[i].legend(fontsize=8)
    fig.suptitle("v4 Channel Mean Distributions by Class", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "v4_feature_distributions.png", dpi=150)
    plt.close(fig)

    # Correlation matrix
    all_features = {}
    all_features.update(v2_means)
    all_features.update(v4_means)
    feature_matrix = np.column_stack([np.array(all_features[ch]) for ch in all_features])
    feature_names = list(all_features.keys())

    corr = np.corrcoef(feature_matrix.T)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                xticklabels=feature_names, yticklabels=feature_names,
                center=0, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_correlation.png", dpi=150)
    plt.close(fig)

    print("Feature separability (|mean_diff| / pooled_std):")
    for ch in all_features:
        vals = np.array(all_features[ch])
        h_vals = vals[labels == 0]
        s_vals = vals[labels == 1]
        pooled_std = np.sqrt((h_vals.std()**2 + s_vals.std()**2) / 2)
        sep = abs(h_vals.mean() - s_vals.mean()) / pooled_std if pooled_std > 0 else 0
        print(f"  {ch:>20s}: {sep:.3f}")

    print(f"\nSaved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
