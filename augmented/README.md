# Augmentation Strategy

With only 120 images (60 strep, 60 healthy), aggressive data augmentation is critical
to prevent overfitting during deep learning training.

## Transforms Applied (Training)

| Transform | Parameters | Rationale |
|-----------|-----------|-----------|
| Resize + RandomCrop | 256 -> 224 | Slight position variation |
| RandomHorizontalFlip | p=0.5 | Throat images have no left-right bias |
| RandomVerticalFlip | p=0.1 | Minor variation, low probability |
| RandomRotation | 20 degrees | Compensate for camera angle variation |
| ColorJitter | brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05 | Simulate lighting variation |
| RandomAffine | translate=0.1, scale=0.9-1.1 | Position and zoom variation |
| GaussianBlur | kernel=3, sigma=0.1-1.0 | Simulate focus variation |
| RandomErasing | p=0.3, scale=0.02-0.15 | Cutout regularization |
| ImageNet Normalize | mean/std from ImageNet | Required for pretrained backbones |

## Evaluation Transforms

Only resize to 224x224 and ImageNet normalization — no augmentation applied during
evaluation to ensure consistent predictions.

## Implementation

See `strep_lib/augmentation.py` for the transform definitions used across all
deep learning experiments.

## Example Outputs

The `examples/` subdirectory contains sample augmented images showing the effect
of the augmentation pipeline on representative throat images.
