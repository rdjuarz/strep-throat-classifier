"""
Image augmentation transforms for deep learning experiments.

Two augmentation approaches in this project:

1. On-the-fly pipeline (this module): get_train_transforms() applies a heavy
   random pipeline each epoch. Used by exp02/exp06/exp11 for ResNet training.
   Includes rotation, affine, erasing -- acceptable for on-the-fly use since
   they're combined with many other transforms and never inspected individually.

2. Saved-to-disk ablation (exp12/exp13): each transform tested individually,
   output images saved to datasets/augmented/ for visual inspection. Only
   artifact-free transforms (hflip, color_jitter, blur) are used there.

Evaluation transforms apply only resize and normalization -- no augmentation --
so predictions are deterministic and reproducible.

All transforms use ImageNet normalization (mean/std) because our deep learning
models start from ImageNet-pretrained weights.
"""
from torchvision import transforms

from strep_lib import IMAGE_SIZE

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms():
    """Heavy augmentation pipeline for training deep learning models."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
    ])


def get_eval_transforms():
    """Minimal transforms for evaluation -- resize and normalize only."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
