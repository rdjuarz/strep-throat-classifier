# Strep Throat Image Classifier

Binary classifier that looks at throat photos and predicts strep-positive or strep-negative. Built with 120 images (60 per class) using hand-crafted color features and deep learning.

Best result: **19/24 (79.2%)** on a held-out test set using gradient boosted trees on pinkness/inflammation features extracted from the image.

## Setup

You need Docker with GPU support (NVIDIA Container Toolkit).

```bash
# 1. Build the image
docker build -t strep-classifier .

# 2. Prepare the data (resize, normalize, split into train/test)
docker run --rm \
  -v ./take_home_assignment:/data:ro \
  -v ./results:/app/results \
  strep-classifier python prepare_data.py
```

This creates:
- `data/raw/` -- copy of original images and CSV
- `data/processed/` -- resized (224x224) and normalized PNGs
- `data/train.csv` -- 96 training images (80%)
- `data/test.csv` -- 24 test images (20% holdout)
- `augmented/examples/` -- sample augmented images

## Running Experiments

Each experiment has a script in `experiments/` and a matching config in `configs/`.

```bash
# Run a single experiment
docker run --rm --gpus all \
  -v ./take_home_assignment:/data:ro \
  -v ./results:/app/results \
  strep-classifier python experiments/exp09_pinkness.py

# Run EDA (generates plots in results/figures/)
docker run --rm \
  -v ./take_home_assignment:/data:ro \
  -v ./results:/app/results \
  strep-classifier python eda/generate_eda_report.py
```

### Experiment List

| # | Script | What it does |
|---|--------|-------------|
| 01 | `exp01_baseline_gbt.py` | Baseline GBT on v2 color features, 5-fold CV |
| 02 | `exp02_resnet18.py` | Fine-tuned ResNet18 with augmentation |
| 03 | `exp03_mlp_variants.py` | MLP architectures on extracted features |
| 04 | `exp04_stain_norm.py` | Reinhard stain normalization impact |
| 05 | `exp05_ensemble_search.py` | Exhaustive ensemble weight combos |
| 06 | `exp06_holdout_eval.py` | Top models evaluated on holdout set |
| 07 | `exp07_cascade.py` | Two-stage: ResNet (sensitivity) then GBT (specificity) |
| 08 | `exp08_color_profiles.py` | Class-conditional LAB color templates |
| 09 | `exp09_pinkness.py` | v4 pinkness/inflammation features (best single model) |
| 10 | `exp10_model_analysis.py` | Feature importances and error patterns |
| 11 | `exp11_v4_cascade.py` | Cascade using v4 features + ResNet |
| 12 | `exp12_multimodal.py` | Image features + self-reported symptoms |

Some experiments depend on others. exp05 needs exp01-03 results. exp07 needs exp06. All others run independently.

## Results

Experiments print results to the terminal and save detailed outputs to `results/`.

```
results/
  model_outputs/    # pickle files with per-image probabilities and metrics
    exp01_baseline_gbt.pkl
    exp09_pinkness.pkl
    exp12_multimodal.pkl
    ...
  figures/          # EDA plots (class distribution, color analysis, etc.)
  tables/           # CSV exports from model analysis
```

Each pkl file contains:
- `test_probs` -- predicted probabilities per model variant
- `test_labels` -- ground truth labels
- `results` -- accuracy, sensitivity, specificity at each threshold

### Key Results (20% Holdout, 24 images)

| Model | Correct | Missed Strep | False Positives | Sensitivity | Specificity |
|-------|---------|-------------|-----------------|-------------|-------------|
| **v4 Pinkness GBT** | **19/24** | 3 | 2 | 75% | 83% |
| ResNet18 | 18/24 | 0 | 6 | 100% | 50% |
| Symptoms-only GBT | 18/24 | 4 | 2 | 67% | 83% |
| Cascade (ResNet + GBT) | 18/24 | 2 | 4 | 83% | 67% |
| Multimodal MLP | 14/24 | 4 | 6 | 67% | 50% |

Adding self-reported symptoms (fever, sore throat, etc.) did not improve the image-only model at this dataset size. See exp09 and exp12 for details.

## Repo Structure

```
strep-throat-classifier/
|
|-- strep_lib/              # shared python package (pip install -e .)
|   |-- __init__.py         # paths, constants, symptom column names
|   |-- data.py             # load CSV, train/test split, image loading, datasets
|   |-- features.py         # color channel extraction (v2 and v4 pinkness)
|   |-- anatomy.py          # image normalization, throat ROI detection
|   |-- models.py           # ResNet18, MLP, GBT pipeline builders
|   |-- evaluate.py         # metrics, threshold search, plotting
|   |-- augmentation.py     # training and eval image transforms
|
|-- experiments/            # one script per experiment, numbered
|   |-- exp01 through exp12
|
|-- configs/                # YAML config for each experiment (hyperparams, settings)
|   |-- exp01 through exp12
|
|-- eda/                    # exploratory data analysis
|   |-- dataset_overview.py       # class balance, image sizes, symptom stats
|   |-- color_analysis.py         # LAB/HSV distributions by class
|   |-- feature_distributions.py  # v2/v4 feature histograms, correlations
|   |-- generate_eda_report.py    # runs all EDA, saves figures
|
|-- results/                # all outputs go here
|   |-- model_outputs/      # pkl files from experiments
|   |-- figures/            # EDA plots
|   |-- tables/             # CSV exports
|
|-- data/                   # populated by prepare_data.py
|   |-- raw/                # original images + CSV
|   |-- processed/          # normalized, resized PNGs
|   |-- train.csv           # training split (96 images)
|   |-- test.csv            # holdout split (24 images)
|
|-- augmented/              # augmentation strategy
|   |-- README.md           # documents the transforms used
|   |-- generate_examples.py
|   |-- examples/           # before/after augmentation grids
|
|-- take_home_assignment/   # original dataset and assignment doc
|   |-- dataset_120.csv
|   |-- extracted_120_images/
|   |-- Take_Home.docx
|
|-- prepare_data.py         # run first: preprocess images, create splits
|-- Dockerfile
|-- docker-compose.yml
|-- requirements.txt
|-- setup.py
|-- final_report.md
```

## How It Works

The best model (exp09) extracts color features from each image:
1. Resize to 224x224 and normalize lighting
2. Compute color channel maps: pinkness, inflammation, saturation, redness, darkness
3. Divide each channel into a 14x14 grid and compute stats (mean, std, max, range)
4. Compare each image's grid stats against the training set average (deviation features)
5. Feed the deviation features into a gradient boosted tree classifier

The "pinkness" channel (`redness * (1 - saturation)`) separates healthy pink from inflammatory red, which was the key insight that pushed accuracy from 66% to 79%.
