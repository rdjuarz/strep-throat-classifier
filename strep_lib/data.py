"""
Data loading, splitting, and dataset classes for strep throat classification.

Handles three data access patterns:
1. DataFrame loading from the raw CSV with label encoding
2. Stratified train/test splitting (80/20) with deterministic seeding
3. Image loading from either preprocessed PNGs or raw JPGs with on-the-fly normalization

The holdout split is created once and saved to CSV files so all experiments
evaluate on the exact same 24 test images. Cross-validation folds are also
deterministic via the fixed random seed.
"""
import cv2
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold, train_test_split
from PIL import Image

from strep_lib import (
    CSV_PATH, IMAGE_DIR, PROCESSED_DIR, TRAIN_CSV, TEST_CSV,
    SYMPTOM_COLS, IMAGE_SIZE, SEED, NUM_FOLDS,
)


def load_dataframe():
    """Load the master CSV and add a binary label column (Positive=1, Negative=0)."""
    df = pd.read_csv(CSV_PATH)
    df["label_int"] = (df["label"] == "Positive").astype(int)
    return df


def get_holdout_split(df, holdout_ratio=0.2):
    """Return (train_df, test_df) using saved CSVs if available.

    On first run inside Docker, prepare_data.py creates the CSVs. Subsequent
    experiments just load them, guaranteeing the same split every time.
    """
    if TRAIN_CSV.exists() and TEST_CSV.exists():
        train_df = pd.read_csv(TRAIN_CSV)
        test_df = pd.read_csv(TEST_CSV)
        if "label_int" not in train_df.columns:
            train_df["label_int"] = (train_df["label"] == "Positive").astype(int)
            test_df["label_int"] = (test_df["label"] == "Positive").astype(int)
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
    train_df, test_df = train_test_split(
        df, test_size=holdout_ratio, stratify=df["label_int"], random_state=SEED
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_cv_folds(labels, n_splits=NUM_FOLDS, seed=SEED):
    """Generate stratified k-fold indices. Returns list of (train_idx, val_idx) tuples."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(labels, labels))


def load_images(df, size=IMAGE_SIZE, use_processed=True):
    """Load images as BGR numpy arrays, preferring preprocessed PNGs when available.

    Preprocessed images are already resized to 224x224 and brightness-normalized
    by prepare_data.py. Raw images are resized on the fly as a fallback.
    """
    images = []
    for _, row in df.iterrows():
        name = row["ImageName"]
        processed_path = PROCESSED_DIR / Path(name).with_suffix(".png")
        if use_processed and processed_path.exists():
            img = cv2.imread(str(processed_path))
        else:
            img = cv2.imread(str(IMAGE_DIR / name))
            img = cv2.resize(img, (size, size))
        images.append(img)
    return images


def load_normalized_images(df, size=IMAGE_SIZE):
    """Load images with brightness normalization applied.

    If preprocessed PNGs exist (from prepare_data.py), loads those directly.
    Otherwise falls back to loading raw images and normalizing on the fly.
    This ensures all experiments get consistent input regardless of whether
    prepare_data.py was run first.
    """
    from strep_lib.anatomy import normalize_image
    use_processed = PROCESSED_DIR.exists() and any(PROCESSED_DIR.iterdir())
    if use_processed:
        return load_images(df, size=size, use_processed=True)
    return [normalize_image(img) for img in load_images(df, size=size, use_processed=False)]



def resolve_image_paths(df):
    """Resolve image paths, preferring processed PNGs over raw originals.

    Checks datasets/processed/ first (resized + normalized by prepare_data.py).
    Falls back to the raw mounted volume if processed versions don't exist.
    This avoids redundant reprocessing when prepare_data.py has already run.
    """
    paths = []
    for _, row in df.iterrows():
        name = row["ImageName"]
        processed_path = PROCESSED_DIR / Path(name).with_suffix(".png")
        if processed_path.exists():
            paths.append(str(processed_path))
        else:
            paths.append(str(IMAGE_DIR / name))
    return paths

class ThroatDataset(Dataset):
    """PyTorch dataset for deep learning experiments (ResNet, etc.).

    Loads images from file paths and applies torchvision transforms.
    Used with DataLoader for batched training with augmentation.
    """
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


class StrepDataset(Dataset):
    """Full dataset with image + symptom data for multimodal experiments.

    Returns (image_tensor, symptom_vector, label) for each sample.
    Applies normalization on the fly when preprocessed images are not available.
    """
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.symptom_data = torch.tensor(
            df[SYMPTOM_COLS].values.astype(np.float32)
        )
        self.labels = torch.tensor(df["label_int"].values, dtype=torch.long)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        processed_path = PROCESSED_DIR / Path(row["ImageName"]).with_suffix(".png")
        img_path = str(processed_path) if processed_path.exists() else str(IMAGE_DIR / row["ImageName"])
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Cannot load {img_path}")
        from strep_lib.anatomy import normalize_image
        image = cv2.cvtColor(normalize_image(image), cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image)
        return image, self.symptom_data[idx], self.labels[idx]
