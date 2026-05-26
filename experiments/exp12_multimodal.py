"""
Experiment 12: Multimodal fusion -- image features + self-reported symptoms,
now tested across multiple augmentation strategies.

Tests whether combining image-based features with patient-reported symptoms
(fever, sore throat, hoarseness, congestion, etc.) improves classification.
In a real clinical app, users would answer symptom questions alongside taking
a throat photo -- this experiment simulates that workflow.

The dataset includes 7 binary symptom columns from the Centor score criteria
(used by doctors to assess strep likelihood): Hoarseness, Rhinorrhea,
sorethroat, Congestion, Knownrecentcontact, Headache, Fever.

For each augmentation strategy (none, hflip, color_jitter, blur), five fusion
approaches are tested:
1. Image-only GBT (v4 pinkness features) -- baseline for comparison
2. Symptoms-only GBT -- how well can symptoms alone predict strep?
3. Multimodal MLP -- neural net with separate image and symptom branches
   that are concatenated and fed through shared classification layers
4. Late fusion -- feed GBT's image probability + raw symptoms into a
   second-stage GBT classifier
5. Ensemble blend -- weighted average of image GBT and multimodal MLP

Augmented images are saved to datasets/augmented/exp12/{transform_name}/
so every transformed image can be visually inspected for artifacts.
"""
import yaml
import numpy as np
import pickle
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from torchvision import transforms
from PIL import Image
from pathlib import Path

from strep_lib import OUTPUT_DIR, SEED, SYMPTOM_COLS, AUGMENTED_DIR, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, load_normalized_images, resolve_image_paths
from strep_lib.features import compute_channel_maps_v4, extract_all_features, build_deviation_features
from strep_lib.models import get_gbt_pipeline
from strep_lib.evaluate import threshold_search, print_results_table
from strep_lib.augmentation import IMAGENET_MEAN, IMAGENET_STD

with open("experiments/configs/exp12_multimodal.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP12_AUG_DIR = AUGMENTED_DIR / "exp12"


# -- Augmentation transforms (same as exp13, artifact-free for throat images) --

TRANSFORM_REGISTRY = {
    "none": None,
    "hflip": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=1.0),
    ]),
    "color_jitter": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    ]),
    "blur": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    ]),
}


def save_augmented_images(image_paths, transform_name, transform):
    """Apply one transform to each image and save results to disk.

    Saves to datasets/augmented/exp12/{transform_name}/ as PNG files.
    Returns list of saved file paths in the same order as input.
    """
    out_dir = EXP12_AUG_DIR / transform_name
    out_dir.mkdir(parents=True, exist_ok=True)

    aug_paths = []
    generated = 0
    for path in image_paths:
        stem = Path(path).stem
        out_path = out_dir / f"{stem}_aug.png"
        if not out_path.exists():
            pil_img = Image.open(path).convert("RGB")
            augmented = transform(pil_img)
            aug_np = np.array(augmented)
            aug_bgr = cv2.cvtColor(aug_np, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path), aug_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            generated += 1
        aug_paths.append(str(out_path))

    if generated > 0:
        print(f"    Generated {generated} augmented images -> {out_dir}")
    else:
        print(f"    Reusing {len(aug_paths)} existing augmented images from {out_dir}")
    return aug_paths


class MultimodalDataset(Dataset):
    """Dataset that pairs image features with symptom vectors.

    Keeps image features and symptoms separate so the model can process
    them through different branches before fusion.
    """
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
    """Two-branch architecture: image features and symptoms are processed
    separately, then concatenated and fed through shared classification layers.

    The image branch is larger (128 units) because image features are high-
    dimensional (~1000 features). The symptom branch is small (16 units)
    since there are only 7 binary inputs.
    """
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
    """Extract v4 pinkness deviation features from a set of images."""
    all_data, ch_names = extract_all_features(images, compute_channel_maps_v4)
    template = {ch: np.mean(all_data[ch], axis=0) for ch in ch_names}
    X = np.array([
        build_deviation_features(ch_names, {ch: all_data[ch][i] for ch in ch_names}, template)
        for i in range(len(images))
    ])
    return X, ch_names, template


def train_mlp(model, train_loader, val_loader, epochs, lr, patience):
    """Train multimodal MLP with early stopping on validation AUC."""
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


def load_images_from_paths(paths):
    """Load BGR images from a list of file paths."""
    images = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(f"Cannot load {p}")
        images.append(img)
    return images


def run_fusion_approaches(X_train_img, X_test_img, train_symptoms, test_symptoms,
                          train_labels, test_labels, aug_name, cfg):
    """Run all 5 fusion approaches on a given feature set.

    Returns list of result dicts and dict of test probabilities.
    """
    thresholds = cfg["evaluation"]["thresholds"]
    results = []
    test_probs = {}
    img_dim = X_train_img.shape[1]
    sym_dim = len(SYMPTOM_COLS)

    # --- Approach 1: Image-only GBT ---
    gbt_cfg = cfg["models"]["gbt"]
    pipe = get_gbt_pipeline(
        n_estimators=gbt_cfg["n_estimators"], max_depth=gbt_cfg["max_depth"],
        learning_rate=gbt_cfg["learning_rate"], random_state=SEED, use_scaler=False)
    pipe.fit(X_train_img, train_labels)
    img_probs_train = pipe.predict_proba(X_train_img)[:, 1]
    img_probs_test = pipe.predict_proba(X_test_img)[:, 1]
    r = threshold_search(img_probs_test, test_labels, thresholds)
    r["name"] = f"{aug_name}/v4_gbt_image_only"
    results.append(r)
    test_probs["v4_gbt_image_only"] = img_probs_test
    print(f"    {r['name']}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Approach 2: Symptoms-only GBT ---
    # Uses original symptom count (no augmentation on binary symptoms)
    pipe_sym = get_gbt_pipeline(
        n_estimators=100, max_depth=2, learning_rate=0.1, random_state=SEED, use_scaler=False)
    # Only fit on original-sized symptoms (not duplicated) since symptoms don't change with augmentation
    orig_n = test_labels.shape[0]  # test set size for reference
    orig_train_n = len(train_symptoms) if aug_name == "none" else len(train_symptoms) // 2
    pipe_sym.fit(train_symptoms[:orig_train_n], train_labels[:orig_train_n])
    sym_probs_test = pipe_sym.predict_proba(test_symptoms)[:, 1]
    r = threshold_search(sym_probs_test, test_labels, thresholds)
    r["name"] = f"{aug_name}/symptoms_only_gbt"
    results.append(r)
    test_probs["symptoms_only_gbt"] = sym_probs_test
    print(f"    {r['name']}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Approach 3: Multimodal MLP (5-fold CV) ---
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

    mlp_probs = np.mean(all_test_probs_mlp, axis=0)
    r = threshold_search(mlp_probs, test_labels, thresholds)
    r["name"] = f"{aug_name}/multimodal_mlp"
    results.append(r)
    test_probs["multimodal_mlp"] = mlp_probs
    print(f"    {r['name']}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Approach 4: Late fusion (GBT prob + symptoms -> second GBT) ---
    fusion_cfg = cfg["models"]["late_fusion"]
    X_train_fusion = np.column_stack([img_probs_train, train_symptoms])
    X_test_fusion = np.column_stack([img_probs_test, test_symptoms])

    pipe_fusion = get_gbt_pipeline(
        n_estimators=fusion_cfg["n_estimators"], max_depth=fusion_cfg["max_depth"],
        learning_rate=fusion_cfg["learning_rate"], random_state=SEED, use_scaler=False)
    pipe_fusion.fit(X_train_fusion, train_labels)
    fusion_probs = pipe_fusion.predict_proba(X_test_fusion)[:, 1]
    r = threshold_search(fusion_probs, test_labels, thresholds)
    r["name"] = f"{aug_name}/late_fusion_gbt"
    results.append(r)
    test_probs["late_fusion_gbt"] = fusion_probs
    print(f"    {r['name']}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    # --- Approach 5: Ensemble blend (image GBT + multimodal MLP) ---
    for w_img in [0.3, 0.5, 0.7]:
        w_mlp = 1 - w_img
        blended = w_img * img_probs_test + w_mlp * mlp_probs
        r = threshold_search(blended, test_labels, thresholds)
        name = f"{aug_name}/ensemble_img{int(w_img*100)}_mlp{int(w_mlp*100)}"
        r["name"] = name
        results.append(r)
        test_probs[f"ensemble_img{int(w_img*100)}_mlp{int(w_mlp*100)}"] = blended
        print(f"    {name}: {r['correct']}/{r['total']} miss={r['missed']} fp={r['fp']}")

    return results, test_probs


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EXP12_AUG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    train_labels = train_df["label_int"].values
    test_labels = test_df["label_int"].values

    # Original symptom vectors (7 binary features per patient)
    orig_train_symptoms = train_df[SYMPTOM_COLS].values.astype(np.float32)
    test_symptoms = test_df[SYMPTOM_COLS].values.astype(np.float32)

    orig_train_paths = resolve_image_paths(train_df)

    # Load and extract test image features once (test set is never augmented)
    print("Loading test images and extracting v4 features...")
    test_images = load_normalized_images(test_df)

    all_results = []
    all_test_probs = {}

    for aug_cfg in cfg["augmentations"]:
        aug_name = aug_cfg["name"]
        transform = TRANSFORM_REGISTRY[aug_name]

        print(f"\n{'='*80}")
        print(f"AUGMENTATION: {aug_name} -- {aug_cfg['description']}")
        print(f"{'='*80}")

        if aug_name == "none":
            # No augmentation: use original training images only
            print("  Loading original training images...")
            train_images = load_normalized_images(train_df)
            train_symptoms = orig_train_symptoms
            current_labels = train_labels
        else:
            # Save augmented copies to disk, then combine with originals
            print(f"  Generating {aug_name} augmented images...")
            aug_paths = save_augmented_images(orig_train_paths, aug_name, transform)
            aug_images = load_images_from_paths(aug_paths)

            # Combine: original images + augmented copies (2x training set)
            train_images = load_normalized_images(train_df) + aug_images
            # Duplicate symptom vectors for augmented copies (same patient, same symptoms)
            train_symptoms = np.vstack([orig_train_symptoms, orig_train_symptoms])
            current_labels = np.concatenate([train_labels, train_labels])

        print(f"  Training set size: {len(train_images)} images")

        # Extract v4 features from all training images (originals + augmented)
        print("  Extracting v4 pinkness features...")
        X_train_img, ch_names, template = extract_image_features(train_images)

        # Use training template for test features (no leakage)
        all_test, _ = extract_all_features(test_images, compute_channel_maps_v4, ch_names)
        X_test_img = np.array([
            build_deviation_features(ch_names, {ch: all_test[ch][i] for ch in ch_names}, template)
            for i in range(len(test_images))
        ])

        # Run all 5 fusion approaches on this augmentation's features
        results, probs = run_fusion_approaches(
            X_train_img, X_test_img, train_symptoms, test_symptoms,
            current_labels, test_labels, aug_name, cfg)

        all_results.extend(results)
        all_test_probs[aug_name] = probs

    # Summary table across all augmentations
    print_results_table(all_results, title="Exp12: Multimodal Fusion x Augmentation")

    # Cross-augmentation comparison for each approach
    print(f"\n{'='*90}")
    print("AUGMENTATION IMPACT ON EACH FUSION APPROACH")
    print(f"{'='*90}")
    approaches = ["v4_gbt_image_only", "symptoms_only_gbt", "multimodal_mlp",
                   "late_fusion_gbt", "ensemble_img50_mlp50"]
    print(f"  {'Approach':<25s}", end="")
    for aug_cfg in cfg["augmentations"]:
        print(f"  {aug_cfg['name']:>14s}", end="")
    print()
    for approach in approaches:
        print(f"  {approach:<25s}", end="")
        for aug_cfg in cfg["augmentations"]:
            aug_name = aug_cfg["name"]
            match = [r for r in all_results if r["name"] == f"{aug_name}/{approach}"]
            if match:
                print(f"  {match[0]['correct']:>6d}/24    ", end="")
            else:
                print(f"  {'--':>14s}", end="")
        print()

    with open(OUTPUT_DIR / "exp12_multimodal.pkl", "wb") as f:
        pickle.dump({
            "test_probs": all_test_probs, "test_labels": test_labels,
            "train_labels": train_labels, "results": all_results,
            "config": cfg,
        }, f)
    print("\nSaved to exp12_multimodal.pkl")
    print(f"Augmented images saved in: {EXP12_AUG_DIR}")


if __name__ == "__main__":
    main()
