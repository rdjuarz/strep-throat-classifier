"""
EDA: Per-class color distributions in LAB and HSV color spaces.

Compares the average color properties of strep vs. healthy throat images.
This analysis motivated the feature engineering choices in the experiments:
- LAB a* channel (green-red axis) shows some separation between classes,
  which led to the redness_ratio feature in v2
- HSV saturation differences between classes led to the pinkness insight
  in v4 (healthy = pink/desaturated, strep = red/saturated)

Three plot types generated:
1. Histograms: show the full distribution overlap between classes
2. Box plots: show median, quartiles, and outliers side by side
3. Summary statistics: printed mean +/- std for each channel

All images are normalized before analysis to match what the models see.
"""
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from strep_lib import IMAGE_DIR, IMAGE_SIZE
from strep_lib.data import load_dataframe
from strep_lib.anatomy import normalize_image

FIGURES_DIR = Path("/app/results/figures")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()

    # Compute per-image mean LAB and HSV values, grouped by class
    strep_lab, healthy_lab = [], []
    strep_hsv, healthy_hsv = [], []

    for _, row in df.iterrows():
        img = cv2.imread(str(IMAGE_DIR / row["ImageName"]))
        if img is None:
            continue
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = normalize_image(img)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        if row["label_int"] == 1:
            strep_lab.append(lab.mean(axis=(0, 1)))
            strep_hsv.append(hsv.mean(axis=(0, 1)))
        else:
            healthy_lab.append(lab.mean(axis=(0, 1)))
            healthy_hsv.append(hsv.mean(axis=(0, 1)))

    strep_lab = np.array(strep_lab)
    healthy_lab = np.array(healthy_lab)
    strep_hsv = np.array(strep_hsv)
    healthy_hsv = np.array(healthy_hsv)

    # LAB channel histograms -- a* channel shows the most class separation
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    lab_names = ["L (Lightness)", "a* (Green-Red)", "b* (Blue-Yellow)"]
    for i, name in enumerate(lab_names):
        axes[i].hist(healthy_lab[:, i], bins=20, alpha=0.6, color="green", label="Healthy")
        axes[i].hist(strep_lab[:, i], bins=20, alpha=0.6, color="red", label="Strep")
        axes[i].set_title(name)
        axes[i].legend()
    fig.suptitle("LAB Color Space Distribution by Class", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lab_distributions.png", dpi=150)
    plt.close(fig)

    # HSV channel histograms -- saturation is the key differentiator
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    hsv_names = ["Hue", "Saturation", "Value"]
    for i, name in enumerate(hsv_names):
        axes[i].hist(healthy_hsv[:, i], bins=20, alpha=0.6, color="green", label="Healthy")
        axes[i].hist(strep_hsv[:, i], bins=20, alpha=0.6, color="red", label="Strep")
        axes[i].set_title(name)
        axes[i].legend()
    fig.suptitle("HSV Color Space Distribution by Class", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hsv_distributions.png", dpi=150)
    plt.close(fig)

    # Side-by-side box plots for quick visual comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for i, name in enumerate(lab_names):
        data = [healthy_lab[:, i], strep_lab[:, i]]
        bp = axes[0, i].boxplot(data, tick_labels=["Healthy", "Strep"], patch_artist=True)
        bp["boxes"][0].set_facecolor("lightgreen")
        bp["boxes"][1].set_facecolor("lightcoral")
        axes[0, i].set_title(f"LAB: {name}")
    for i, name in enumerate(hsv_names):
        data = [healthy_hsv[:, i], strep_hsv[:, i]]
        bp = axes[1, i].boxplot(data, tick_labels=["Healthy", "Strep"], patch_artist=True)
        bp["boxes"][0].set_facecolor("lightgreen")
        bp["boxes"][1].set_facecolor("lightcoral")
        axes[1, i].set_title(f"HSV: {name}")
    fig.suptitle("Color Channel Distributions by Class", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "color_boxplots.png", dpi=150)
    plt.close(fig)

    # Print summary statistics for quick reference
    print("LAB Mean Values:")
    for i, name in enumerate(["L", "a*", "b*"]):
        print(f"  {name}: Healthy={healthy_lab[:, i].mean():.1f}+/-{healthy_lab[:, i].std():.1f}  "
              f"Strep={strep_lab[:, i].mean():.1f}+/-{strep_lab[:, i].std():.1f}")

    print("\nHSV Mean Values:")
    for i, name in enumerate(["H", "S", "V"]):
        print(f"  {name}: Healthy={healthy_hsv[:, i].mean():.1f}+/-{healthy_hsv[:, i].std():.1f}  "
              f"Strep={strep_hsv[:, i].mean():.1f}+/-{strep_hsv[:, i].std():.1f}")

    print(f"\nSaved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
