"""
Experiment 13: Augmentation ablation -- test each transform individually.

Instead of stacking all augmentations at once, this experiment isolates each
transform to measure its individual contribution to ResNet18 performance.
For each transform, we create a 2x dataset (every original image + its
transformed copy) and train a fresh model on the doubled data.

This answers the question: which augmentations actually help on throat images?
Some transforms common in natural image tasks are bad for medical images.
For example, rotation fills empty corners with black pixels, which introduces
artifacts the model can latch onto instead of learning real features.

Each transform's output images are saved to datasets/augmented/ablation/{transform_name}/
so you can visually verify what the model is seeing and confirm no artifacts.

Transforms tested (all artifact-free for throat images):
- none: baseline with only resize + normalize (no augmentation)
- hflip: horizontal flip -- throats are symmetric, so this is a clean 2x
- color_jitter: brightness/contrast/saturation variation (simulates lighting)
- blur: Gaussian blur (simulates out-of-focus phone camera photos)
"""
import yaml
import os
import numpy as np
import pickle
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import roc_auc_score
from PIL import Image
from pathlib import Path

from strep_lib import OUTPUT_DIR, SEED, AUGMENTED_DIR, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, resolve_image_paths
from strep_lib.models import make_resnet18
from strep_lib.augmentation import get_eval_transforms, IMAGENET_MEAN, IMAGENET_STD
from strep_lib.evaluate import threshold_search, print_results_table

with open("experiments/configs/exp13_augmentation_ablation.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ABLATION_DIR = AUGMENTED_DIR / "ablation"


# -- Individual transform definitions --
# Each applies exactly one augmentation on top of the mandatory resize + normalize.
# We only include transforms that don't introduce artifacts on throat images.

TRANSFORM_REGISTRY = {
    "none": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    # Horizontal flip: throats have no left-right bias, so flipping is a clean
    # way to exactly double the dataset with no information loss or artifacts.
    "hflip": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    # Color jitter: simulates the lighting/white-balance variation between
    # different phone cameras and flash settings. Important because our dataset
    # has images from many different capture conditions.
    "color_jitter": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
    # Gaussian blur: simulates slightly out-of-focus photos, which are common
    # with phone cameras in low light (exactly when throat photos are taken).
    "blur": transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]),
}


def denormalize(tensor):
    """Convert normalized tensor back to a saveable BGR numpy array."""
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    img = tensor.permute(1, 2, 0).numpy()
    img = img * std + mean
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def save_augmented_images(image_paths, labels, transform_name, transform):
    """Apply one transform to each image and save the results to disk.

    Creates datasets/augmented/ablation/{transform_name}/ with one PNG per
    image. These saved images become part of the 2x training set -- the model
    trains on originals + these copies together.

    Saving to disk (instead of augmenting on-the-fly) means:
    1. You can visually inspect every augmented image for artifacts
    2. Training is deterministic -- same augmented images every epoch
    3. The output folder serves as documentation of what the model saw
    """
    out_dir = ABLATION_DIR / transform_name
    out_dir.mkdir(parents=True, exist_ok=True)

    aug_paths = []
    aug_labels = []
    generated = 0

    for i, (path, label) in enumerate(zip(image_paths, labels)):
        stem = Path(path).stem
        out_path = out_dir / f"{stem}_aug.png"
        if not out_path.exists():
            pil_img = Image.open(path).convert("RGB")
            augmented_tensor = transform(pil_img)
            augmented_bgr = denormalize(augmented_tensor)
            cv2.imwrite(str(out_path), augmented_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            generated += 1
        aug_paths.append(str(out_path))
        aug_labels.append(label)

    if generated > 0:
        print(f"    Generated {generated} augmented images -> {out_dir}")
    else:
        print(f"    Reusing {len(aug_paths)} existing augmented images from {out_dir}")
    return aug_paths, aug_labels


class AblationDataset(Dataset):
    """Dataset that loads from a mix of original and augmented image paths.

    All images get only resize + normalize (no random transforms) since the
    augmentation was already applied and saved to disk. This makes training
    deterministic and reproducible.
    """
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = get_eval_transforms()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


def train_one_fold(model, train_loader, val_loader, cfg):
    """Train ResNet18 for one fold with early stopping on validation AUC."""
    lr = cfg["model"]["learning_rate"]
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=cfg["training"]["weight_decay"])
    criterion = nn.CrossEntropyLoss(
        label_smoothing=cfg["training"]["label_smoothing"])

    best_auc, best_state, no_improve = 0.0, None, 0
    for epoch in range(cfg["model"]["epochs"]):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["training"]["grad_clip"])
            optimizer.step()

        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                probs = F.softmax(model(images.to(DEVICE)), dim=1)[:, 1]
                all_probs.extend(probs.cpu().numpy())
                all_labels.extend(labels.numpy())
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except Exception:
            auc = 0.5
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= cfg["model"]["patience"]:
            break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_auc


def run_ablation(transform_name, image_paths, labels, test_paths, test_labels, cfg):
    """Run 5-fold CV + holdout eval for one augmentation setting.

    For each fold:
    1. Save augmented copies of training fold images to disk
    2. Train ResNet18 on originals + augmented copies (2x data)
    3. Validate on the original validation fold (no augmentation)
    4. After all folds, average holdout predictions from all 5 models
    """
    transform = TRANSFORM_REGISTRY[transform_name]
    folds = get_cv_folds(labels)
    thresholds = cfg["evaluation"]["thresholds"]
    all_test_probs = []
    fold_aucs = []

    print(f"\n--- {transform_name} ---")

    for fold, (ti, vi) in enumerate(folds):
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)

        train_paths_fold = [image_paths[i] for i in ti]
        train_labels_fold = labels[ti]
        val_paths_fold = [image_paths[i] for i in vi]
        val_labels_fold = labels[vi]

        if transform_name == "none":
            # Baseline: train on originals only, no augmentation
            train_ds = AblationDataset(train_paths_fold, train_labels_fold)
        else:
            # Save augmented copies, then train on originals + copies (2x)
            aug_paths, aug_labels = save_augmented_images(
                train_paths_fold, train_labels_fold,
                f"{transform_name}_fold{fold}", transform)
            doubled_paths = train_paths_fold + aug_paths
            doubled_labels = np.concatenate([train_labels_fold, aug_labels])
            train_ds = AblationDataset(doubled_paths, doubled_labels)

        val_ds = AblationDataset(val_paths_fold, val_labels_fold)

        train_loader = DataLoader(
            train_ds, batch_size=cfg["model"]["batch_size"],
            shuffle=True, num_workers=0, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=0)

        model = make_resnet18(freeze_mode=cfg["model"]["freeze_mode"]).to(DEVICE)
        model, best_auc = train_one_fold(model, train_loader, val_loader, cfg)
        fold_aucs.append(best_auc)

        # Predict on holdout with this fold's trained model
        model.eval()
        test_ds = AblationDataset(test_paths, test_labels)
        test_loader = DataLoader(test_ds, batch_size=24, shuffle=False, num_workers=0)
        fold_probs = []
        with torch.no_grad():
            for images, _ in test_loader:
                p = F.softmax(model(images.to(DEVICE)), dim=1)[:, 1]
                fold_probs.extend(p.cpu().numpy())
        all_test_probs.append(np.array(fold_probs))
        print(f"    Fold {fold+1}: val_auc={best_auc:.3f}, "
              f"train_size={len(train_ds)}")

    # Average predictions from all 5 fold models
    mean_probs = np.mean(all_test_probs, axis=0)
    mean_auc = np.mean(fold_aucs)
    r = threshold_search(mean_probs, test_labels, thresholds)
    r["name"] = transform_name
    r["cv_auc_mean"] = float(mean_auc)
    r["cv_auc_std"] = float(np.std(fold_aucs))
    r["train_size_per_fold"] = len(train_ds)

    print(f"  {transform_name}: {r['correct']}/{r['total']} "
          f"miss={r['missed']} fp={r['fp']} cv_auc={mean_auc:.3f}")
    return r, mean_probs


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    labels = train_df["label_int"].values
    test_labels = test_df["label_int"].values

    image_paths = resolve_image_paths(train_df)
    test_paths = resolve_image_paths(test_df)

    print(f"Train: {len(train_df)}, Test: {len(test_df)}")
    print(f"Augmented images saved to: {ABLATION_DIR}")

    results = []
    test_probs = {}

    # Test each artifact-free transform individually
    # Excluded: rotation (black fill artifacts), erasing (removes diagnostic
    # regions), affine (black fill), full pipeline (combines problematic ones)
    transform_order = ["none", "hflip", "color_jitter", "blur"]

    for t_name in transform_order:
        r, probs = run_ablation(t_name, image_paths, labels, test_paths, test_labels, cfg)
        results.append(r)
        test_probs[t_name] = probs

    # Summary table
    print_results_table(results, title="Exp13: Augmentation Ablation (ResNet18)")

    # Impact comparison vs. baseline
    print(f"\n{'='*90}")
    print("AUGMENTATION IMPACT SUMMARY")
    print(f"{'='*90}")
    baseline = next(r for r in results if r["name"] == "none")
    print(f"  {'Transform':<20s}  {'Score':>7s}  {'vs Baseline':>12s}  {'CV AUC':>8s}  {'Train Size':>10s}")
    for r in results:
        delta = r["correct"] - baseline["correct"]
        sign = "+" if delta >= 0 else ""
        print(f"  {r['name']:<20s}  {r['correct']:>3d}/{r['total']}  "
              f"{sign}{delta:>10d}      {r['cv_auc_mean']:.3f}     {r['train_size_per_fold']:>6d}")

    with open(OUTPUT_DIR / "exp13_augmentation_ablation.pkl", "wb") as f:
        pickle.dump({
            "test_probs": test_probs, "test_labels": test_labels,
            "train_labels": labels, "results": results,
            "config": cfg,
        }, f)
    print("\nSaved to exp13_augmentation_ablation.pkl")
    print(f"Augmented images saved in: {ABLATION_DIR}")


if __name__ == "__main__":
    main()
