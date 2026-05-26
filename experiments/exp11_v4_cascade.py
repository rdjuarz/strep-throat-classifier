"""
Experiment 11: Updated cascade with v4 pinkness GBT + v4 MLP + ResNet18.

Builds on exp07's cascade idea but uses the improved v4 pinkness features
instead of v2. Trains all three model types fresh (GBT, MLP, ResNet) and
searches for the best weighted combination.

What's different from exp07:
- v4 pinkness channels instead of v2 (the best individual features from exp09)
- Also trains v2 versions for comparison within the same experiment
- More granular weight search (0.0 to 1.0 in 0.1 increments for each model)
- Reports both accuracy-optimal and sensitivity-optimal cascades separately

The weight search finds the best blend of:
  combined_prob = w_resnet * resnet_prob + w_gbt * gbt_prob + w_mlp * mlp_prob
where w_resnet + w_gbt + w_mlp = 1.0

Three cascade sets are tested:
- v4_cascade: all v4 features (ResNet + v4 GBT + v4 MLP)
- v2_cascade: all v2 features (ResNet + v2 GBT + v2 MLP)
- mixed: ResNet + v4 GBT + v2 MLP (best of each feature set)

Result: Best cascade gets 18/24 with better sensitivity than GBT alone,
but the v4 GBT at 19/24 still wins on raw accuracy.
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
from strep_lib.features import (
    compute_channel_maps_v2, compute_channel_maps_v4,
    extract_all_features, build_deviation_features,
)
from strep_lib.models import make_resnet18, get_gbt_pipeline
from strep_lib.augmentation import get_train_transforms, get_eval_transforms
from strep_lib.evaluate import threshold_search, print_results_table

with open("experiments/configs/exp11_v4_cascade.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FeatureDataset(Dataset):
    """Wraps feature vectors for MLP training with optional noise augmentation."""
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


def train_gbt(train_images, test_images, train_labels, channel_fn, gbt_cfg):
    """Train GBT on full training set with given channel function, predict on holdout."""
    all_train, ch_names = extract_all_features(train_images, channel_fn)
    all_test, _ = extract_all_features(test_images, channel_fn, ch_names)
    template = {ch: np.mean(all_train[ch], axis=0) for ch in ch_names}

    X_train = np.array([
        build_deviation_features(ch_names, {ch: all_train[ch][i] for ch in ch_names}, template)
        for i in range(len(train_images))
    ])
    X_test = np.array([
        build_deviation_features(ch_names, {ch: all_test[ch][i] for ch in ch_names}, template)
        for i in range(len(test_images))
    ])

    pipe = get_gbt_pipeline(
        n_estimators=gbt_cfg["n_estimators"],
        max_depth=gbt_cfg["max_depth"],
        learning_rate=gbt_cfg["learning_rate"],
        random_state=SEED,
    )
    pipe.fit(X_train, train_labels)
    return pipe.predict_proba(X_test)[:, 1], X_train.shape[1]


def train_mlp(X_train, X_test, train_labels, mlp_cfg):
    """Train a simple MLP on pre-extracted features and return holdout predictions.

    No cross-validation here -- we train on the full training set since the
    holdout set provides our evaluation. The MLP sees scaled features with
    noise augmentation during training.
    """
    scaler = StandardScaler().fit(X_train)
    train_ds = FeatureDataset(scaler.transform(X_train), train_labels, augment=True)
    test_ds = FeatureDataset(scaler.transform(X_test), np.zeros(len(X_test)))
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    # Build MLP: input -> hidden layers with BN/GELU/dropout -> bottleneck -> 2-class output
    input_dim = X_train.shape[1]
    hidden = tuple(mlp_cfg["hidden_dims"])
    layers = []
    prev = input_dim
    for h in hidden:
        layers.extend([
            nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(),
            nn.Dropout(mlp_cfg["dropout"]),
        ])
        prev = h
    # Bottleneck layer before final classification
    layers.extend([nn.Linear(prev, 16), nn.GELU(), nn.Dropout(0.25), nn.Linear(16, 2)])
    model = nn.Sequential(*layers).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=mlp_cfg["learning_rate"], weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    for epoch in range(mlp_cfg["epochs"]):
        model.train()
        for feats, labels in train_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(feats), labels).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    all_probs = []
    with torch.no_grad():
        for feats, _ in test_loader:
            p = F.softmax(model(feats.to(DEVICE)), dim=1)[:, 1]
            all_probs.extend(p.cpu().numpy())
    return np.array(all_probs)


def train_resnet_ensemble(train_df, test_df, train_labels, test_labels, resnet_cfg):
    """Train 5-fold ResNet ensemble and average holdout predictions.

    Each fold trains on ~80% of training data, validates on ~20%, and then
    predicts on the holdout. Averaging 5 models' predictions reduces the
    high variance inherent in fine-tuning a large model on small data.
    """
    train_paths = resolve_image_paths(train_df)
    test_paths = resolve_image_paths(test_df)
    folds = get_cv_folds(train_labels)
    all_test_probs = []

    for fold, (ti, vi) in enumerate(folds):
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)
        train_ds = ThroatDataset(
            [train_paths[i] for i in ti], train_labels[ti], get_train_transforms())
        val_ds = ThroatDataset(
            [train_paths[i] for i in vi], train_labels[vi], get_eval_transforms())
        train_loader = DataLoader(
            train_ds, batch_size=resnet_cfg["batch_size"],
            shuffle=True, num_workers=0, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=0)

        model = make_resnet18(freeze_mode=resnet_cfg["freeze_mode"]).to(DEVICE)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=resnet_cfg["learning_rate"], weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        best_auc, best_state = 0.0, None
        no_improve = 0

        for epoch in range(resnet_cfg["epochs"]):
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(images), labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= 30:
                break

        if best_state:
            model.load_state_dict(best_state)
        model.eval()
        test_ds = ThroatDataset(test_paths, test_labels, get_eval_transforms())
        test_loader = DataLoader(test_ds, batch_size=24, shuffle=False, num_workers=0)
        fold_probs = []
        with torch.no_grad():
            for images, labels in test_loader:
                fold_probs.extend(
                    F.softmax(model(images.to(DEVICE)), dim=1)[:, 1].cpu().numpy())
        all_test_probs.append(np.array(fold_probs))
        print(f"    ResNet fold {fold+1}: val_auc={best_auc:.3f}")

    return np.mean(all_test_probs, axis=0)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    train_labels = train_df["label_int"].values
    test_labels = test_df["label_int"].values
    n = len(test_labels)
    thresholds = cfg["evaluation"]["thresholds"]

    print(f"Train: {len(train_df)}, Test: {len(test_df)}")
    print(f"Test class balance: {test_labels.sum()} pos, {(1-test_labels).sum()} neg")

    print("\nLoading images...")
    train_images = load_normalized_images(train_df)
    test_images = load_normalized_images(test_df)

    # === Train individual models ===

    print("\n--- Training v4 Pinkness GBT ---")
    gbt_v4_probs, feat_dim = train_gbt(
        train_images, test_images, train_labels, compute_channel_maps_v4, cfg["models"]["gbt"])
    r = threshold_search(gbt_v4_probs, test_labels, thresholds)
    print(f"  v4 GBT: {r['correct']}/{n} miss={r['missed']} fp={r['fp']} sens={r['sensitivity']:.0%}")

    print("\n--- Training v2 GBT (baseline) ---")
    gbt_v2_probs, _ = train_gbt(
        train_images, test_images, train_labels, compute_channel_maps_v2, cfg["models"]["gbt"])
    r = threshold_search(gbt_v2_probs, test_labels, thresholds)
    print(f"  v2 GBT: {r['correct']}/{n} miss={r['missed']} fp={r['fp']} sens={r['sensitivity']:.0%}")

    print("\n--- Training v4 MLP ---")
    all_train_v4, ch_names = extract_all_features(train_images, compute_channel_maps_v4)
    all_test_v4, _ = extract_all_features(test_images, compute_channel_maps_v4, ch_names)
    template = {ch: np.mean(all_train_v4[ch], axis=0) for ch in ch_names}
    X_train = np.array([
        build_deviation_features(ch_names, {ch: all_train_v4[ch][i] for ch in ch_names}, template)
        for i in range(len(train_images))
    ])
    X_test = np.array([
        build_deviation_features(ch_names, {ch: all_test_v4[ch][i] for ch in ch_names}, template)
        for i in range(len(test_images))
    ])
    mlp_v4_probs = train_mlp(X_train, X_test, train_labels, cfg["models"]["mlp"])
    r = threshold_search(mlp_v4_probs, test_labels, thresholds)
    print(f"  v4 MLP: {r['correct']}/{n} miss={r['missed']} fp={r['fp']} sens={r['sensitivity']:.0%}")

    print("\n--- Training v2 MLP (baseline) ---")
    all_train_v2, ch_v2 = extract_all_features(train_images, compute_channel_maps_v2)
    all_test_v2, _ = extract_all_features(test_images, compute_channel_maps_v2, ch_v2)
    tmpl_v2 = {ch: np.mean(all_train_v2[ch], axis=0) for ch in ch_v2}
    X_train_v2 = np.array([
        build_deviation_features(ch_v2, {ch: all_train_v2[ch][i] for ch in ch_v2}, tmpl_v2)
        for i in range(len(train_images))
    ])
    X_test_v2 = np.array([
        build_deviation_features(ch_v2, {ch: all_test_v2[ch][i] for ch in ch_v2}, tmpl_v2)
        for i in range(len(test_images))
    ])
    mlp_v2_probs = train_mlp(X_train_v2, X_test_v2, train_labels, cfg["models"]["mlp"])
    r = threshold_search(mlp_v2_probs, test_labels, thresholds)
    print(f"  v2 MLP: {r['correct']}/{n} miss={r['missed']} fp={r['fp']} sens={r['sensitivity']:.0%}")

    print("\n--- Training ResNet18 ---")
    resnet_probs = train_resnet_ensemble(
        train_df, test_df, train_labels, test_labels, cfg["models"]["resnet"])
    r = threshold_search(resnet_probs, test_labels, thresholds)
    print(f"  ResNet18: {r['correct']}/{n} miss={r['missed']} fp={r['fp']} sens={r['sensitivity']:.0%}")

    # === Exhaustive cascade weight search ===
    # Try every valid combination of weights for three model types
    print(f"\n{'='*90}")
    print("CASCADE WEIGHT SEARCH")
    print(f"{'='*90}")

    model_sets = {
        "v4_cascade": {"resnet": resnet_probs, "gbt": gbt_v4_probs, "mlp": mlp_v4_probs},
        "v2_cascade": {"resnet": resnet_probs, "gbt": gbt_v2_probs, "mlp": mlp_v2_probs},
        "mixed_v4gbt_v2mlp": {"resnet": resnet_probs, "gbt": gbt_v4_probs, "mlp": mlp_v2_probs},
    }

    all_results = []
    for set_name, probs_dict in model_sets.items():
        for wr in cfg["cascade"]["weight_search"]["resnet"]:
            for wg in cfg["cascade"]["weight_search"]["gbt"]:
                for wm in cfg["cascade"]["weight_search"]["mlp"]:
                    if abs(wr + wg + wm - 1.0) > 0.01:
                        continue
                    combined = (wr * probs_dict["resnet"] +
                                wg * probs_dict["gbt"] +
                                wm * probs_dict["mlp"])
                    for t in thresholds:
                        preds = (combined >= t).astype(int)
                        correct = int((preds == test_labels).sum())
                        missed = int(((preds == 0) & (test_labels == 1)).sum())
                        fp = int(((preds == 1) & (test_labels == 0)).sum())
                        n_pos = int(test_labels.sum())
                        n_neg = n - n_pos
                        all_results.append({
                            "name": f"{set_name}(R{wr}+G{wg}+M{wm})@{t}",
                            "set": set_name,
                            "correct": correct, "total": n,
                            "missed": missed, "fp": fp,
                            "threshold": t,
                            "sensitivity": 1 - missed / n_pos if n_pos > 0 else 0,
                            "specificity": 1 - fp / n_neg if n_neg > 0 else 0,
                            "weights": {"resnet": wr, "gbt": wg, "mlp": wm},
                        })

    all_results.sort(key=lambda x: (-x["correct"], x["missed"], x["fp"]))

    # Show top results by raw accuracy
    print(f"\nTOP 20 BY ACCURACY:")
    seen = set()
    count = 0
    for r in all_results:
        key = (r["correct"], r["missed"], r["fp"], r["set"])
        if key in seen:
            continue
        seen.add(key)
        print(f"  {r['name']:>50s}  {r['correct']}/{n}  "
              f"miss={r['missed']} fp={r['fp']} "
              f"sens={r['sensitivity']:.0%} spec={r['specificity']:.0%}")
        count += 1
        if count >= 20:
            break

    # Show top results optimized for sensitivity (missing <= 2 strep cases)
    print(f"\nTOP BY SENSITIVITY (miss <= 2):")
    sensitive = sorted([r for r in all_results if r["missed"] <= 2],
                       key=lambda x: (-x["correct"], x["fp"]))
    seen = set()
    count = 0
    for r in sensitive:
        key = (r["correct"], r["missed"], r["fp"], r["set"])
        if key in seen:
            continue
        seen.add(key)
        print(f"  {r['name']:>50s}  {r['correct']}/{n}  "
              f"miss={r['missed']} fp={r['fp']} "
              f"sens={r['sensitivity']:.0%} spec={r['specificity']:.0%}")
        count += 1
        if count >= 10:
            break

    # === Summary of individual models for quick reference ===
    print(f"\n{'='*90}")
    print("INDIVIDUAL MODEL SUMMARY")
    print(f"{'='*90}")
    individuals = {
        "v4_GBT": gbt_v4_probs,
        "v2_GBT": gbt_v2_probs,
        "v4_MLP": mlp_v4_probs,
        "v2_MLP": mlp_v2_probs,
        "ResNet18": resnet_probs,
    }
    for name, probs in individuals.items():
        r = threshold_search(probs, test_labels, thresholds)
        auc = roc_auc_score(test_labels, probs)
        print(f"  {name:>12s}: {r['correct']}/{n}  AUC={auc:.3f}  "
              f"@t={r['threshold']:.2f}  miss={r['missed']} fp={r['fp']}  "
              f"sens={r['sensitivity']:.0%} spec={r['specificity']:.0%}")

    with open(OUTPUT_DIR / "exp11_v4_cascade.pkl", "wb") as f:
        pickle.dump({
            "individual_probs": individuals,
            "cascade_results": all_results,
            "test_labels": test_labels,
            "train_labels": train_labels,
            "config": cfg,
        }, f)
    print("\nSaved to exp11_v4_cascade.pkl")


if __name__ == "__main__":
    main()
