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
    df = pd.read_csv(CSV_PATH)
    df["label_int"] = (df["label"] == "Positive").astype(int)
    return df


def get_holdout_split(df, holdout_ratio=0.2):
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
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(labels, labels))


def load_images(df, size=IMAGE_SIZE, use_processed=True):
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
    from strep_lib.anatomy import normalize_image
    use_processed = PROCESSED_DIR.exists() and any(PROCESSED_DIR.iterdir())
    if use_processed:
        return load_images(df, size=size, use_processed=True)
    return [normalize_image(img) for img in load_images(df, size=size, use_processed=False)]


class ThroatDataset(Dataset):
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
        img_path = str(IMAGE_DIR / row["ImageName"])
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Cannot load {img_path}")
        from strep_lib.anatomy import normalize_image
        image = cv2.cvtColor(normalize_image(image), cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image)
        return image, self.symptom_data[idx], self.labels[idx]
