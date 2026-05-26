"""
Shared library for strep throat image classification experiments.

Central configuration module that defines all paths, constants, and column
names used across experiments. Paths are split into two groups:
- RAW_DATA_DIR: mounted volume with original dataset (read-only)
- DATASETS_DIR: working directory for processed data, splits, and augmentations
"""

from pathlib import Path

# Original dataset mounted as a Docker volume at /data (read-only)
RAW_DATA_DIR = Path("/data")
CSV_PATH = RAW_DATA_DIR / "dataset_120.csv"
IMAGE_DIR = RAW_DATA_DIR / "extracted_120_images"

# Working datasets directory for all derived/processed data
DATASETS_DIR = Path("/app/datasets")
PROCESSED_DIR = DATASETS_DIR / "processed"
TRAIN_CSV = DATASETS_DIR / "train.csv"
TEST_CSV = DATASETS_DIR / "test.csv"
AUGMENTED_DIR = DATASETS_DIR / "augmented"

# Experiment outputs
OUTPUT_DIR = Path("/app/results/model_outputs")

IMAGE_SIZE = 224
SEED = 42
NUM_FOLDS = 5

# Binary symptom columns from the dataset CSV (Centor-like criteria)
SYMPTOM_COLS = [
    "Hoarseness", "Rhinorrhea", "sorethroat",
    "Congestion", "Knownrecentcontact", "Headache", "Fever",
]
