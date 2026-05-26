"""
Data preparation script — run once before experiments.

1. Copies raw images + CSV into data/raw/
2. Preprocesses (normalize, resize 224x224) into data/processed/
3. Generates augmented training examples into augmented/examples/
4. Creates train/test split CSV files in data/
"""
import cv2
import shutil
import numpy as np
from pathlib import Path
from PIL import Image

from strep_lib import CSV_PATH, IMAGE_DIR, IMAGE_SIZE, SEED
from strep_lib.data import load_dataframe, get_holdout_split
from strep_lib.anatomy import normalize_image
from strep_lib.augmentation import get_train_transforms, get_eval_transforms, IMAGENET_MEAN, IMAGENET_STD

RAW_DIR = Path("/app/data/raw")
PROCESSED_DIR = Path("/app/data/processed")
AUGMENTED_DIR = Path("/app/augmented/examples")


def denormalize(tensor):
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    img = tensor.permute(1, 2, 0).numpy()
    img = img * std + mean
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def step1_copy_raw():
    print("Step 1: Copying raw data to data/raw/...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    csv_dest = RAW_DIR / "dataset_120.csv"
    if not csv_dest.exists():
        shutil.copy2(CSV_PATH, csv_dest)
        print(f"  Copied CSV -> {csv_dest}")

    images_dir = RAW_DIR / "images"
    images_dir.mkdir(exist_ok=True)
    df = load_dataframe()
    copied = 0
    for _, row in df.iterrows():
        src = IMAGE_DIR / row["ImageName"]
        dst = images_dir / row["ImageName"]
        if not dst.exists() and src.exists():
            shutil.copy2(src, dst)
            copied += 1
    print(f"  Copied {copied} images -> {images_dir}")


def step2_preprocess():
    print("\nStep 2: Preprocessing into data/processed/...")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataframe()
    for _, row in df.iterrows():
        src = IMAGE_DIR / row["ImageName"]
        dst = PROCESSED_DIR / row["ImageName"]
        if dst.exists():
            continue
        img = cv2.imread(str(src))
        if img is None:
            print(f"  WARNING: Cannot read {src}")
            continue
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = normalize_image(img)
        dst = dst.with_suffix(".png")
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])

    count = len(list(PROCESSED_DIR.glob("*.jpg"))) + len(list(PROCESSED_DIR.glob("*.png")))
    print(f"  Processed {count} images -> {PROCESSED_DIR}")


def step3_augmented_examples():
    print("\nStep 3: Generating augmented examples...")
    AUGMENTED_DIR.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_dataframe()
    train_transform = get_train_transforms()
    eval_transform = get_eval_transforms()

    pos_sample = df[df["label_int"] == 1].iloc[0]
    neg_sample = df[df["label_int"] == 0].iloc[0]

    for label_name, row in [("strep", pos_sample), ("healthy", neg_sample)]:
        img_path = str(IMAGE_DIR / row["ImageName"])
        pil_img = Image.open(img_path).convert("RGB")

        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.suptitle(f"Augmentation Examples: {label_name.upper()}", fontsize=16)

        original = denormalize(eval_transform(pil_img))
        axes[0, 0].imshow(original)
        axes[0, 0].set_title("Original")
        axes[0, 0].axis("off")

        for i in range(1, 10):
            augmented = denormalize(train_transform(pil_img))
            axes[i // 5, i % 5].imshow(augmented)
            axes[i // 5, i % 5].set_title(f"Aug #{i}")
            axes[i // 5, i % 5].axis("off")

        fig.tight_layout()
        out_path = AUGMENTED_DIR / f"augmentation_{label_name}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  Saved {out_path}")


def step4_split_csvs():
    print("\nStep 4: Creating train/test split CSVs...")
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)

    data_dir = Path("/app/data")
    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    print(f"  train.csv: {len(train_df)} images ({train_df['label_int'].sum()} pos)")
    print(f"  test.csv:  {len(test_df)} images ({test_df['label_int'].sum()} pos)")


def main():
    print("=" * 60)
    print("DATA PREPARATION")
    print("=" * 60)
    step1_copy_raw()
    step2_preprocess()
    step3_augmented_examples()
    step4_split_csvs()
    print(f"\n{'='*60}")
    print("DONE — data directories populated:")
    print(f"  data/raw/         Raw images + CSV")
    print(f"  data/processed/   Normalized, resized to {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  data/train.csv    Training split (80%)")
    print(f"  data/test.csv     Holdout split (20%)")
    print(f"  augmented/examples/  Augmentation visualizations")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
