# Strep Throat Image Classifier

Binary classifier that looks at throat photos and predicts strep-positive or strep-negative. Built with 120 images (60 per class) using hand-crafted color features and deep learning.

Best result: **19/24 (79.2%)** on a held-out test set using gradient boosted trees on pinkness/inflammation features extracted from the image.

## Quick Start

You need Docker with GPU support (NVIDIA Container Toolkit).

1. Place the assignment data in `take_home_assignment/` at the repo root. It should contain:
   - `dataset_120.csv` -- labels + symptom columns for all 120 images
   - `extracted_120_images/` -- the 120 throat JPGs
   - `Take_Home.docx` -- the original assignment prompt

2. Build and run the best model:

```bash
docker compose build
docker compose run --rm strep
```

This runs `prepare_data.py` (preprocesses images, creates train/test split) followed by `exp09_pinkness.py` (the best-performing model). Results print to the terminal and save to `results/model_outputs/`.

## How Reproducibility Works

All generated data flows through volume mounts so outputs persist on the host and survive container restarts:

```
Host                          Container
./take_home_assignment/  -->  /data         (read-only, original images + CSV)
./datasets/              <->  /app/datasets (processed images, splits, augmented images)
./results/               <->  /app/results  (model outputs, figures, tables)
```

On first run, `prepare_data.py` populates `datasets/`:
- `datasets/raw/` -- copy of original images and CSV
- `datasets/processed/` -- resized to 224x224 with CLAHE brightness normalization
- `datasets/train.csv` -- 96 training images (80%, stratified)
- `datasets/test.csv` -- 24 holdout images (20%, stratified)

On subsequent runs, existing files are reused (not regenerated). The train/test split is fixed by seed 42 and saved to CSV, so every experiment evaluates on the exact same 24 holdout images.

Experiments that use data augmentation (exp12, exp13) save each augmented image to `datasets/augmented/` as a PNG. On rerun, existing augmented images are detected and reused rather than regenerated. This means you can visually inspect exactly what the model trained on, and reruns are fast.

## Running Experiments

Each experiment has a script in `experiments/` and a matching YAML config in `experiments/configs/`.

```bash
# Run any experiment (docker compose handles volumes + GPU)
docker compose run --rm strep python experiments/exp09_pinkness.py
docker compose run --rm strep python experiments/exp12_multimodal.py

# Run EDA (generates plots in results/figures/)
docker compose run --rm strep python eda/generate_eda_report.py

# Or run without compose (--gpus all needed for neural network experiments)
docker run --rm --gpus all \
  -v ./take_home_assignment:/data:ro \
  -v ./results:/app/results \
  -v ./datasets:/app/datasets \
  strep-classifier python experiments/exp09_pinkness.py
```

### Experiment List

| # | Script | Needs GPU | What it does |
|---|--------|-----------|-------------|
| 01 | `exp01_baseline_gbt.py` | No | Baseline GBT on v2 color features, 5-fold CV |
| 02 | `exp02_resnet18.py` | Yes | Fine-tuned ResNet18 with on-the-fly augmentation |
| 03 | `exp03_mlp_variants.py` | No | MLP architectures on extracted color features |
| 04 | `exp04_stain_norm.py` | No | Reinhard stain normalization impact on GBT |
| 05 | `exp05_ensemble_search.py` | No | Exhaustive ensemble weight search (needs exp01-03 first) |
| 06 | `exp06_holdout_eval.py` | Yes | Top models evaluated on holdout set (needs exp05 first) |
| 07 | `exp07_cascade.py` | No | Two-stage cascade: ResNet then GBT (needs exp06 first) |
| 08 | `exp08_color_profiles.py` | No | Class-conditional LAB color templates |
| 09 | `exp09_pinkness.py` | No | v4 pinkness/inflammation features (best single model) |
| 10 | `exp10_model_analysis.py` | Yes | Feature importances, Grad-CAM, error analysis |
| 11 | `exp11_v4_cascade.py` | Yes | Cascade using v4 features + ResNet |
| 12 | `exp12_multimodal.py` | Yes | Image + symptoms fusion, tested across augmentation strategies |
| 13 | `exp13_augmentation_ablation.py` | Yes | Each augmentation transform tested individually on ResNet18 |

Dependencies: exp05 needs exp01-03 results. exp07 needs exp06. All others run independently.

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

### Augmentation Impact

Exp12 tests all fusion approaches across 4 augmentation strategies (none, hflip, color_jitter, blur). Augmented images are saved to `datasets/augmented/exp12/` for visual inspection.

| Approach | none | hflip | color_jitter | blur |
|----------|------|-------|-------------|------|
| v4 GBT (image) | **19/24** | 14/24 | 13/24 | 16/24 |
| Multimodal MLP | 14/24 | 13/24 | 16/24 | 15/24 |
| Late fusion | 18/24 | 12/24 | 12/24 | 16/24 |

Augmentation hurts the GBT because v4 pinkness features measure precise color deviations from a training-set template -- augmented images shift the template average, diluting the signal. The MLP gets a slight bump from color_jitter but still underperforms the unaugmented GBT.

Exp13 tests each augmentation individually on ResNet18 (saved to `datasets/augmented/ablation/`):

| Transform | Score | CV AUC | Train Size |
|-----------|-------|--------|------------|
| none | 16/24 | 0.699 | 77 |
| hflip | 15/24 | 0.724 | 154 |
| color_jitter | 16/24 | 0.711 | 154 |
| blur | 15/24 | 0.746 | 154 |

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
|   |-- exp01 through exp13
|   |-- configs/            # YAML config for each experiment (hyperparams, settings)
|       |-- exp01 through exp13
|
|-- eda/                    # exploratory data analysis
|   |-- dataset_overview.py       # class balance, image sizes, symptom stats
|   |-- color_analysis.py         # LAB/HSV distributions by class
|   |-- feature_distributions.py  # v2/v4 feature histograms, correlations
|   |-- generate_eda_report.py    # runs all EDA, saves figures
|
|-- results/                # all outputs (persisted via volume mount)
|   |-- model_outputs/      # pkl files from experiments
|   |-- figures/            # EDA plots
|   |-- tables/             # CSV exports
|
|-- datasets/               # all processed data (persisted via volume mount)
|   |-- raw/                # copy of original images + CSV
|   |-- processed/          # normalized, resized to 224x224
|   |-- augmented/          # augmentation outputs saved to disk for inspection
|   |   |-- examples/       # visualization grids + generate_examples.py + README
|   |   |-- exp12/          # augmented images from multimodal experiment
|   |   |-- ablation/       # per-transform augmented images from exp13
|   |-- train.csv           # training split (96 images, fixed seed)
|   |-- test.csv            # holdout split (24 images, never augmented)
|
|-- take_home_assignment/   # original dataset (not in repo -- place here before running)
|   |-- dataset_120.csv
|   |-- extracted_120_images/
|   |-- Take_Home.docx
|
|-- prepare_data.py         # run first: preprocess images, create splits
|-- Dockerfile
|-- docker-compose.yml
|-- requirements.txt
|-- setup.py
```

## How It Works

The best model (exp09) extracts color features from each image:
1. Resize to 224x224 and normalize lighting via CLAHE
2. Compute color channel maps: pinkness, inflammation, saturation, redness, darkness
3. Divide each channel into a 14x14 spatial grid and compute per-cell statistics (mean, std)
4. Compare each image's grid stats against the training set average (deviation features)
5. Feed the deviation features into a gradient boosted tree classifier

The "pinkness" channel (`redness * (1 - saturation)`) separates healthy pink from inflammatory red, which was the key insight that pushed accuracy from 66% to 79%.

### Data Flow

```
Original images (120 JPGs)
    |
    v
prepare_data.py
    |-- resize to 224x224 + CLAHE normalize --> datasets/processed/
    |-- stratified 80/20 split (seed 42)    --> datasets/train.csv, test.csv
    |-- augmentation example grids           --> datasets/augmented/examples/
    v
Experiment scripts
    |-- extract color features from processed images (GBT experiments)
    |-- or load raw images with torchvision transforms (ResNet experiments)
    |-- train on 96 training images, evaluate on 24 holdout images
    |-- save augmented images to datasets/augmented/ (exp12, exp13 only)
    v
results/model_outputs/*.pkl
```

All experiments prefer preprocessed images from `datasets/processed/` when available, falling back to raw images from the mounted volume if not. This avoids redundant reprocessing across experiments.
