# Augmentation Strategy

With only 120 images (60 strep, 60 healthy), data augmentation helps prevent
overfitting during deep learning training.

## Artifact-Free Transforms

Only transforms that don't introduce artifacts on throat images are used:

| Transform | Parameters | Rationale |
|-----------|-----------|-----------|
| RandomHorizontalFlip | p=1.0 | Throats are symmetric, clean 2x with no information loss |
| ColorJitter | brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05 | Simulates lighting/white-balance variation between cameras |
| GaussianBlur | kernel=3, sigma=0.1-1.0 | Simulates out-of-focus phone camera photos |

Excluded transforms: rotation (fills corners with black), erasing (removes
diagnostic regions), affine (black fill artifacts).

## Evaluation Transforms

Only resize to 224x224 and ImageNet normalization -- no augmentation applied
during evaluation to ensure consistent, deterministic predictions. The holdout
test set is always evaluated on raw unaugmented images.

## Augmented Image Outputs

Each experiment saves its augmented training images to a dedicated subfolder:

- `../exp12/{transform}/` -- multimodal fusion experiment (96 images per transform)
- `../ablation/{transform}_fold{N}/` -- augmentation ablation experiment (per-fold outputs)

## Example Visualizations

`generate_examples.py` creates side-by-side grids showing each transform
applied to a representative strep and healthy throat image. These are for
documentation only -- actual training augmentation is done by the experiments.

## Implementation

See `strep_lib/augmentation.py` for the transform definitions used across all
deep learning experiments.
