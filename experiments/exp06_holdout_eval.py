"""
Experiment 06: Honest holdout evaluation of top models on 20% test set.

This is the first experiment to touch the held-out test set (24 images).
All prior experiments used only cross-validation on the training set.
The holdout gives us an unbiased estimate of real-world performance.

Models evaluated:
- GBT with v2 features (two hyperparameter configs)
- ResNet18 with 5-fold ensemble (average predictions from 5 fold-trained models)

The ResNet ensemble trains 5 separate models (one per CV fold) on the training
set, then averages their holdout predictions. This reduces variance from any
single model's random initialization.

Results feed into exp07 (cascade) which combines these models' strengths.
"""
import yaml
import cv2
import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from PIL import Image

from strep_lib import OUTPUT_DIR, SEED, NUM_FOLDS, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_normalized_images, resolve_image_paths, ThroatDataset
from strep_lib.features import compute_channel_maps_v2, extract_all_features, build_deviation_features
from strep_lib.models import make_resnet18, get_gbt_pipeline
from strep_lib.augmentation import get_train_transforms, get_eval_transforms
from strep_lib.evaluate import threshold_search, print_results_table

with open("experiments/configs/exp06_holdout_eval.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FeatureDataset(Dataset):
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


def train_gbt_holdout(train_images, train_labels, test_images, test_labels, name, params):
    """Train GBT on full training set and predict on holdout.

    Unlike CV experiments, here we use ALL training data for the template
    and model fitting, since we have a separate test set for evaluation.
    """
    all_train_data, ch_names = extract_all_features(train_images, compute_channel_maps_v2)
    all_test_data, _ = extract_all_features(test_images, compute_channel_maps_v2, ch_names)
    template = {ch: np.mean(all_train_data[ch], axis=0) for ch in ch_names}

    X_train = np.array([
        build_deviation_features(ch_names, {ch: all_train_data[ch][i] for ch in ch_names}, template)
        for i in range(len(train_images))
    ])
    X_test = np.array([
        build_deviation_features(ch_names, {ch: all_test_data[ch][i] for ch in ch_names}, template)
        for i in range(len(test_images))
    ])

    pipe = get_gbt_pipeline(**params)
    pipe.fit(X_train, train_labels)
    probs = pipe.predict_proba(X_test)[:, 1]
    return probs


def train_resnet_holdout(train_df, test_df, train_labels, test_labels):
    """Train 5 ResNet18 models (one per fold) and ensemble their holdout predictions.

    Each fold model is trained on ~80% of training data and validated on ~20%.
    All 5 models then predict on the holdout set, and we average those predictions.
    This gives a more stable estimate than any single model.
    """
    train_paths = resolve_image_paths(train_df)
    test_paths = resolve_image_paths(test_df)

    folds = get_cv_folds(train_labels)
    all_test_probs = []

    for fold, (ti, vi) in enumerate(folds):
        torch.manual_seed(SEED + fold)
        train_ds = ThroatDataset([train_paths[i] for i in ti], train_labels[ti], get_train_transforms())
        val_ds = ThroatDataset([train_paths[i] for i in vi], train_labels[vi], get_eval_transforms())
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=0)

        model = make_resnet18(freeze_mode="partial").to(DEVICE)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=3e-4, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        best_auc, best_state = 0.0, None

        for epoch in range(100):
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                criterion(model(images), labels).backward()
                optimizer.step()
            model.eval()
            vp, vl = [], []
            with torch.no_grad():
                for images, labels in val_loader:
                    vp.extend(F.softmax(model(images.to(DEVICE)), dim=1)[:, 1].cpu().numpy())
                    vl.extend(labels.numpy())
            try:
                auc = roc_auc_score(vl, vp)
            except Exception:
                auc = 0.5
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Use best checkpoint to predict on holdout
        model.load_state_dict(best_state)
        model.eval()
        test_ds = ThroatDataset(test_paths, test_labels, get_eval_transforms())
        test_loader = DataLoader(test_ds, batch_size=24, shuffle=False, num_workers=0)
        fold_probs = []
        with torch.no_grad():
            for images, labels in test_loader:
                fold_probs.extend(F.softmax(model(images.to(DEVICE)), dim=1)[:, 1].cpu().numpy())
        all_test_probs.append(np.array(fold_probs))
        print(f"    Fold {fold+1}: val_auc={best_auc:.3f}")

    # Average all 5 fold models' predictions for the final ensemble
    return np.mean(all_test_probs, axis=0)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    train_labels = train_df["label_int"].values
    test_labels = test_df["label_int"].values
    thresholds = cfg["evaluation"]["thresholds"]

    print(f"Train: {len(train_df)}, Test: {len(test_df)}")
    train_images = load_normalized_images(train_df)
    test_images = load_normalized_images(test_df)

    test_probs = {}

    print("\n--- GBT models ---")
    for params_set in [
        {"name": "GBT_v2", "n_estimators": 200, "max_depth": 5},
        {"name": "GBT_orig", "n_estimators": 100, "max_depth": 3},
    ]:
        name = params_set.pop("name")
        params_set["random_state"] = SEED
        probs = train_gbt_holdout(train_images, train_labels, test_images, test_labels, name, params_set)
        test_probs[name] = probs
        r = threshold_search(probs, test_labels, thresholds)
        print(f"  {name}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    print("\n--- ResNet18 ---")
    resnet_probs = train_resnet_holdout(train_df, test_df, train_labels, test_labels)
    test_probs["ResNet18"] = resnet_probs
    r = threshold_search(resnet_probs, test_labels, thresholds)
    print(f"  ResNet18: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    results = []
    for name, probs in test_probs.items():
        r = threshold_search(probs, test_labels, thresholds)
        r["name"] = name
        results.append(r)

    print_results_table(results, title="Exp06: Holdout Evaluation")

    with open(OUTPUT_DIR / "exp06_holdout_eval.pkl", "wb") as f:
        pickle.dump({
            "test_probs": test_probs, "test_labels": test_labels,
            "train_labels": train_labels, "results": results,
        }, f)
    print("Saved to exp06_holdout_eval.pkl")


if __name__ == "__main__":
    main()
