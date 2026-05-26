"""Shared library for strep throat image classification experiments."""

from pathlib import Path

RAW_DATA_DIR = Path("/data")
CSV_PATH = RAW_DATA_DIR / "dataset_120.csv"
IMAGE_DIR = RAW_DATA_DIR / "extracted_120_images"

DATA_DIR = Path("/app/data")
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"

OUTPUT_DIR = Path("/app/results/model_outputs")

IMAGE_SIZE = 224
SEED = 42
NUM_FOLDS = 5

SYMPTOM_COLS = [
    "Hoarseness", "Rhinorrhea", "sorethroat",
    "Congestion", "Knownrecentcontact", "Headache", "Fever",
]
