import torch
import torch.nn as nn
from torchvision import models
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def make_resnet18(num_classes=2, freeze_mode="partial"):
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
    layers = []
    prev = input_dim
    for h in hidden_dims:
        layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
        prev = h
    layers.append(nn.Linear(prev, num_classes))
    return nn.Sequential(*layers)


def get_gbt_pipeline(n_estimators=200, max_depth=5, learning_rate=0.1,
                     subsample=1.0, random_state=42, use_scaler=True):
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
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
