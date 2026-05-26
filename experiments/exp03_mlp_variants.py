"""
Experiment 03: MLP variants on extracted image features.

Tests whether a neural network can learn better decision boundaries than GBT
on the same v2 color deviation features. Three MLP architectures are compared:
- Small (64-32): fast, less prone to overfitting
- Wide (128-64): more capacity for feature interactions
- Deep (128-64-32): tests if depth helps on this feature set

Feature-space augmentation (Gaussian noise on input features) acts as a
regularizer since we only have 96 training images. Each model uses 5-fold CV
with early stopping on validation AUC.

Result: MLPs generally underperform GBT on these features -- the dataset is
too small for neural nets to find better boundaries than boosted trees.
"""
import yaml
import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from strep_lib import OUTPUT_DIR, SEED, NUM_FOLDS, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_normalized_images
from strep_lib.features import compute_channel_maps_v2, extract_all_features, compute_grid_features, build_deviation_features
from strep_lib.models import make_mlp
from strep_lib.evaluate import threshold_search

with open("experiments/configs/exp03_mlp_variants.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FeatureDataset(Dataset):
    """Wraps extracted feature vectors for PyTorch DataLoader.

    When augment=True, adds small Gaussian noise to features during training.
    This is the feature-space equivalent of image augmentation -- it creates
    slight variations of each sample to reduce overfitting.
    """
    def __init__(self, features, labels, augment=False):
        self.features = features.astype(np.float32)
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        feat = torch.from_numpy(self.features[idx])
        if self.augment:
            feat = feat + torch.randn_like(feat) * 0.05
        return feat, torch.tensor(self.labels[idx], dtype=torch.long)


def train_mlp_fold(model, train_loader, val_loader, epochs, lr, patience=20):
    """Train MLP for one fold with warmup, cosine annealing, and early stopping."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = min(10, epochs // 5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(epochs - warmup, 1))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_auc, best_state, no_improve = 0.0, None, 0

    for epoch in range(epochs):
        if epoch < warmup:
            for pg in optimizer.param_groups:
                pg["lr"] = lr * (epoch + 1) / warmup
        model.train()
        for feats, labels in train_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(feats), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if epoch >= warmup:
            scheduler.step()

        model.eval()
        all_p, all_l = [], []
        with torch.no_grad():
            for feats, labels in val_loader:
                p = F.softmax(model(feats.to(DEVICE)), dim=1)[:, 1]
                all_p.extend(p.cpu().numpy())
                all_l.extend(labels.numpy())
        try:
            auc = roc_auc_score(all_l, all_p)
        except Exception:
            auc = 0.5
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break
    if best_state:
        model.load_state_dict(best_state)
    return model, best_auc


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    labels = train_df["label_int"].values

    print("Loading images and extracting features...")
    images = load_normalized_images(train_df)
    all_channel_data, channel_names = extract_all_features(images, compute_channel_maps_v2)

    results = []
    for model_cfg in cfg["model"]["configs"]:
        name = model_cfg["name"]
        print(f"\n  Config: {name}")
        hidden = tuple(model_cfg["hidden_dims"])
        dropout = model_cfg["dropout"]

        folds = get_cv_folds(labels)
        fold_aucs = []
        for fold, (train_idx, val_idx) in enumerate(folds):
            # Recompute template per fold to prevent data leakage
            template = {ch: np.mean(all_channel_data[ch][train_idx], axis=0) for ch in channel_names}
            X_train = np.array([
                build_deviation_features(channel_names, {ch: all_channel_data[ch][i:i+1][0] for ch in channel_names}, template)
                for i in train_idx
            ])
            X_val = np.array([
                build_deviation_features(channel_names, {ch: all_channel_data[ch][i:i+1][0] for ch in channel_names}, template)
                for i in val_idx
            ])
            # StandardScaler fit on training fold only
            scaler = StandardScaler().fit(X_train)
            train_ds = FeatureDataset(scaler.transform(X_train), labels[train_idx], augment=True)
            val_ds = FeatureDataset(scaler.transform(X_val), labels[val_idx])
            train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

            model = make_mlp(X_train.shape[1], hidden, dropout).to(DEVICE)
            _, auc = train_mlp_fold(model, train_loader, val_loader,
                                     model_cfg["epochs"], model_cfg["learning_rate"])
            fold_aucs.append(auc)

        mean_auc = np.mean(fold_aucs)
        print(f"    Mean AUC: {mean_auc:.3f} +/- {np.std(fold_aucs):.3f}")
        results.append({"name": name, "auc_mean": mean_auc, "auc_std": np.std(fold_aucs)})

    with open(OUTPUT_DIR / "exp03_mlp_variants.pkl", "wb") as f:
        pickle.dump({"results": results, "config": cfg}, f)
    print("\nSaved to exp03_mlp_variants.pkl")


if __name__ == "__main__":
    main()
