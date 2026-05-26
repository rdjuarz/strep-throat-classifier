"""
EDA: Dataset overview -- class balance, image dimensions, sample grid, symptom stats.

First script to run when exploring a new dataset. Answers basic questions:
- How many images per class? (60/60 -- perfectly balanced)
- What are the image dimensions? (varies widely -- need to resize)
- What do the images actually look like? (sample grid for visual inspection)
- What symptom columns exist and how complete are they?

All plots are saved to results/figures/ for inclusion in reports.
"""
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from strep_lib import IMAGE_DIR, IMAGE_SIZE
from strep_lib.data import load_dataframe

FIGURES_DIR = Path("/app/results/figures")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()

    print(f"Dataset: {len(df)} images")
    print(f"  Positive (Strep): {(df['label_int']==1).sum()}")
    print(f"  Negative (Healthy): {(df['label_int']==0).sum()}")

    # Class balance bar chart -- confirms the dataset is perfectly balanced
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["label"].value_counts()
    ax.bar(counts.index, counts.values, color=["#4CAF50", "#F44336"])
    ax.set_ylabel("Count")
    ax.set_title("Class Distribution")
    for i, (label, count) in enumerate(counts.items()):
        ax.text(i, count + 1, str(count), ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Image dimension survey -- important for choosing resize target
    widths, heights = [], []
    for _, row in df.iterrows():
        img = cv2.imread(str(IMAGE_DIR / row["ImageName"]))
        if img is not None:
            h, w = img.shape[:2]
            widths.append(w)
            heights.append(h)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(widths, bins=20, color="steelblue", alpha=0.8)
    axes[0].set_title("Image Widths")
    axes[0].set_xlabel("Pixels")
    axes[1].hist(heights, bins=20, color="coral", alpha=0.8)
    axes[1].set_title("Image Heights")
    axes[1].set_xlabel("Pixels")
    fig.suptitle("Image Dimension Distribution")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "image_dimensions.png", dpi=150)
    plt.close(fig)

    print(f"  Width range: {min(widths)}-{max(widths)}")
    print(f"  Height range: {min(heights)}-{max(heights)}")

    # Sample grid -- 6 strep and 6 healthy for visual comparison
    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    pos = df[df["label_int"] == 1].sample(6, random_state=42)
    neg = df[df["label_int"] == 0].sample(6, random_state=42)
    for i, (_, row) in enumerate(pos.iterrows()):
        img = cv2.imread(str(IMAGE_DIR / row["ImageName"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[0, i].imshow(img)
        axes[0, i].set_title("STREP", color="red", fontsize=10)
        axes[0, i].axis("off")
    for i, (_, row) in enumerate(neg.iterrows()):
        img = cv2.imread(str(IMAGE_DIR / row["ImageName"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[1, i].imshow(img)
        axes[1, i].set_title("HEALTHY", color="green", fontsize=10)
        axes[1, i].axis("off")
    fig.suptitle("Sample Images: Strep (top) vs Healthy (bottom)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "sample_grid.png", dpi=150)
    plt.close(fig)

    # Symptom column summary -- check completeness and class distributions
    from strep_lib import SYMPTOM_COLS
    print(f"\nSymptom columns: {SYMPTOM_COLS}")
    for col in SYMPTOM_COLS:
        if col in df.columns:
            print(f"  {col}: mean={df[col].mean():.2f}, missing={df[col].isna().sum()}")

    print(f"\nSaved figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
