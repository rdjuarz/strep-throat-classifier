"""
Model builders for strep throat classification.

Three model families:
- ResNet18: pretrained on ImageNet, fine-tuned on throat images (deep learning)
- MLP: simple feedforward network on extracted feature vectors
- GBT: gradient boosted trees via scikit-learn (our best performer)

The GBT pipeline optionally includes StandardScaler preprocessing. For feature-
based models (GBT, MLP), the input is a 1D feature vector from features.py.
For ResNet, the input is the raw 224x224 image tensor.
"""
import torch
import torch.nn as nn
from torchvision import models
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def make_resnet18(num_classes=2, freeze_mode="partial"):
    """Build a ResNet18 with ImageNet weights and a custom classification head.

    freeze_mode controls how much of the pretrained backbone to fine-tune:
    - "frozen": freeze everything, only train the new head (fastest, least flexible)
    - "partial": freeze early layers, fine-tune layer3+layer4+head (best tradeoff)
    - anything else: fine-tune all layers (most flexible, highest overfitting risk)

    The custom head adds dropout for regularization on our small dataset.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if freeze_mode == "frozen":
        for param in model.parameters():
            param.requires_grad = False
    elif freeze_mode == "partial":
        for name, param in model.named_parameters():
            if "layer3" not in name and "layer4" not in name and "fc" not in name:
                param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )
    return model


def make_efficientnet_b0(num_classes=2, freeze_mode="partial"):
    """Build EfficientNet-B0 with custom head (alternative to ResNet18)."""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    if freeze_mode == "frozen":
        for param in model.parameters():
            param.requires_grad = False
    elif freeze_mode == "partial":
        for i, (name, param) in enumerate(model.features.named_parameters()):
            block_num = int(name.split(".")[0]) if name[0].isdigit() else -1
            if block_num < 5:
                param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )
    return model


def make_mlp(input_dim, hidden_dims=(256, 128), dropout=0.5, num_classes=2):
    """Build a simple feedforward MLP for feature-based classification.

    Architecture: input -> [Linear -> ReLU -> Dropout] x N -> Linear -> output
    Used in exp03 (MLP variants) and exp11 (cascade MLP component).
    """
    layers = []
    prev = input_dim
    for h in hidden_dims:
        layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
        prev = h
    layers.append(nn.Linear(prev, num_classes))
    return nn.Sequential(*layers)


def get_gbt_pipeline(n_estimators=200, max_depth=5, learning_rate=0.1,
                     subsample=1.0, random_state=42, use_scaler=True):
    """Build a scikit-learn pipeline with optional StandardScaler + GBT.

    GBT (Gradient Boosted Trees) is our best-performing model family on this
    dataset. The scaler is optional because tree-based models don't technically
    need feature scaling, but it can help when features have very different
    magnitude ranges.
    """
    steps = []
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", GradientBoostingClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        random_state=random_state,
    )))
    return Pipeline(steps)


def count_params(model):
    """Count total and trainable parameters in a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
