"""Experiment 12: Multimodal fusion -- image features + self-reported symptoms."""
import yaml
import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from strep_lib import IMAGE_DIR, PROCESSED_DIR, OUTPUT_DIR, SEED, SYMPTOM_COLS
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_normalized_images
from strep_lib.features import compute_channel_maps_v4, extract_all_features, build_deviation_features
from strep_lib.models import get_gbt_pipeline
from strep_lib.evaluate import threshold_search, print_results_table

with open("configs/exp12_multimodal.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultimodalDataset(Dataset):
    def __init__(self, img_features, symptoms, labels, augment=False):
        self.img_features = img_features.astype(np.float32)
        self.symptoms = symptoms.astype(np.float32)
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_feat = torch.from_numpy(self.img_features[idx])
        sym_feat = torch.from_numpy(self.symptoms[idx])
        if self.augment:
            img_feat = img_feat + torch.randn_like(img_feat) * 0.05
        return img_feat, sym_feat, torch.tensor(self.labels[idx], dtype=torch.long)


class MultimodalMLP(nn.Module):
    def __init__(self, img_dim, sym_dim, hidden_dims, dropout):
        super().__init__()
        self.img_branch = nn.Sequential(
            nn.Linear(img_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.sym_branch = nn.Sequential(
            nn.Linear(sym_dim, 16),
            nn.GELU(),
        )
        fused_dim = hidden_dims[0] + 16
        layers = []
        prev = fused_dim
        for h in hidden_dims[1:]:
            layers.extend([
                nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.classifier = nn.Sequential(*layers)

    def forward(self, img_feat, sym_feat):
        img_out = self.img_branch(img_feat)
        sym_out = self.sym_branch(sym_feat)
        fused = torch.cat([img_out, sym_out], dim=1)
        return self.classifier(fused)


def extract_image_features(images):
    all_data, ch_names = extract_all_features(images, compute_channel_maps_v4)
    template = {ch: np.mean(all_data[ch], axis=0) for ch in ch_names}
    X = np.array([
        build_deviation_features(ch_names, {ch: all_data[ch][i] for ch in ch_names}, template)
        for i in range(len(images))
    ])
    return X, ch_names, template


def train_mlp(model, train_loader, val_loader, epochs, lr, patience):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_auc, best_state, no_improve = 0.0, None, 0

    for epoch in range(epochs):
        model.train()
        for img_feat, sym_feat, labels in train_loader:
            img_feat = img_feat.to(DEVICE)
            sym_feat = sym_feat.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(img_feat, sym_feat), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        all_p, all_l = [], []
        with torch.no_grad():
            for img_feat, sym_feat, labels in val_loader:
                p = F.softmax(model(img_feat.to(DEVICE), sym_feat.to(DEVICE)), dim=1)[:, 1]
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
    train_labels = train_df["label_int"].values
    test_labels = test_df["label_int"].values
    thresholds = cfg["evaluation"]["thresholds"]

    train_symptoms = train_df[SYMPTOM_COLS].values.astype(np.float32)
    test_symptoms = test_df[SYMPTOM_COLS].values.astype(np.float32)

    print("Loading images and extracting v4 features...")
    train_images = load_normalized_images(train_df)
    test_images = load_normalized_images(test_df)
    X_train_img, ch_names, template = extract_image_features(train_images)

    all_test, _ = extract_all_features(test_images, compute_channel_maps_v4, ch_names)
    X_test_img = np.array([
        build_deviation_features(ch_names, {ch: all_test[ch][i] for ch in ch_names}, template)
        for i in range(len(test_images))
    ])

    results = []
    test_probs = {}
    img_dim = X_train_img.shape[1]
    sym_dim = len(SYMPTOM_COLS)

    # --- Baseline: image-only GBT (for comparison) ---
    print("\n--- Baseline: v4 GBT (image only) ---")
    gbt_cfg = cfg["models"]["gbt"]
    pipe = get_gbt_pipeline(
        n_estimators=gbt_cfg["n_estimators"], max_depth=gbt_cfg["max_depth"],
        learning_rate=gbt_cfg["learning_rate"], random_state=SEED, use_scaler=False)
    pipe.fit(X_train_img, train_labels)
    img_probs_train = pipe.predict_proba(X_train_img)[:, 1]
    img_probs_test = pipe.predict_proba(X_test_img)[:, 1]
    r = threshold_search(img_probs_test, test_labels, thresholds)
    r["name"] = "v4_gbt_image_only"
    results.append(r)
    test_probs["v4_gbt_image_only"] = img_probs_test
    print(f"  {r['name']}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Symptoms-only GBT ---
    print("\n--- Symptoms-only GBT ---")
    pipe_sym = get_gbt_pipeline(
        n_estimators=100, max_depth=2, learning_rate=0.1, random_state=SEED, use_scaler=False)
    pipe_sym.fit(train_symptoms, train_labels)
    sym_probs_test = pipe_sym.predict_proba(test_symptoms)[:, 1]
    r = threshold_search(sym_probs_test, test_labels, thresholds)
    r["name"] = "symptoms_only_gbt"
    results.append(r)
    test_probs["symptoms_only_gbt"] = sym_probs_test
    print(f"  {r['name']}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Multimodal MLP: image features + symptoms ---
    print("\n--- Multimodal MLP (image + symptoms) ---")
    mlp_cfg = cfg["models"]["mlp"]
    scaler = StandardScaler().fit(X_train_img)
    X_train_scaled = scaler.transform(X_train_img)
    X_test_scaled = scaler.transform(X_test_img)

    folds = get_cv_folds(train_labels)
    all_test_probs_mlp = []

    for fold, (ti, vi) in enumerate(folds):
        torch.manual_seed(SEED + fold)
        train_ds = MultimodalDataset(X_train_scaled[ti], train_symptoms[ti], train_labels[ti], augment=True)
        val_ds = MultimodalDataset(X_train_scaled[vi], train_symptoms[vi], train_labels[vi])
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

        model = MultimodalMLP(
            img_dim, sym_dim, tuple(mlp_cfg["hidden_dims"]), mlp_cfg["dropout"]
        ).to(DEVICE)
        model, best_auc = train_mlp(
            model, train_loader, val_loader,
            mlp_cfg["epochs"], mlp_cfg["learning_rate"], mlp_cfg["patience"])

        model.eval()
        test_ds = MultimodalDataset(X_test_scaled, test_symptoms, test_labels)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
        fold_probs = []
        with torch.no_grad():
            for img_feat, sym_feat, _ in test_loader:
                p = F.softmax(model(img_feat.to(DEVICE), sym_feat.to(DEVICE)), dim=1)[:, 1]
                fold_probs.extend(p.cpu().numpy())
        all_test_probs_mlp.append(np.array(fold_probs))
        print(f"  Fold {fold+1}: val_auc={best_auc:.3f}")

    mlp_probs = np.mean(all_test_probs_mlp, axis=0)
    r = threshold_search(mlp_probs, test_labels, thresholds)
    r["name"] = "multimodal_mlp"
    results.append(r)
    test_probs["multimodal_mlp"] = mlp_probs
    print(f"  multimodal_mlp: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Late fusion: GBT image probs + symptoms -> classifier ---
    print("\n--- Late Fusion: GBT probs + symptoms ---")
    fusion_cfg = cfg["models"]["late_fusion"]
    X_train_fusion = np.column_stack([img_probs_train, train_symptoms])
    X_test_fusion = np.column_stack([img_probs_test, test_symptoms])

    pipe_fusion = get_gbt_pipeline(
        n_estimators=fusion_cfg["n_estimators"], max_depth=fusion_cfg["max_depth"],
        learning_rate=fusion_cfg["learning_rate"], random_state=SEED, use_scaler=False)
    pipe_fusion.fit(X_train_fusion, train_labels)
    fusion_probs = pipe_fusion.predict_proba(X_test_fusion)[:, 1]
    r = threshold_search(fusion_probs, test_labels, thresholds)
    r["name"] = "late_fusion_gbt"
    results.append(r)
    test_probs["late_fusion_gbt"] = fusion_probs
    print(f"  late_fusion_gbt: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Ensemble blend: image GBT + multimodal MLP ---
    print("\n--- Ensemble: image GBT + multimodal MLP ---")
    for w_img in [0.3, 0.5, 0.7]:
        w_mlp = 1 - w_img
        blended = w_img * img_probs_test + w_mlp * mlp_probs
        r = threshold_search(blended, test_labels, thresholds)
        name = f"ensemble_img{int(w_img*100)}_mlp{int(w_mlp*100)}"
        r["name"] = name
        results.append(r)
        test_probs[name] = blended
        print(f"  {name}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    print_results_table(results, title="Exp12: Multimodal Fusion")

    with open(OUTPUT_DIR / "exp12_multimodal.pkl", "wb") as f:
        pickle.dump({
            "test_probs": test_probs, "test_labels": test_labels,
            "train_labels": train_labels, "results": results,
        }, f)
    print("Saved to exp12_multimodal.pkl")


if __name__ == "__main__":
    main()
