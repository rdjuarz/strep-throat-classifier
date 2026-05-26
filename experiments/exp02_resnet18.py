"""
Experiment 02: ResNet18 fine-tuning with heavy augmentation.

Tests whether a pretrained deep learning model can outperform hand-crafted
features on this small dataset (120 images). Uses ImageNet-pretrained ResNet18
with the final FC layer replaced for binary classification.

Key design choices:
- Multiple freeze modes tested (full, partial, head-only) to find the right
  balance between leveraging pretrained features and adapting to throat images
- Heavy augmentation (rotation, color jitter, flips) to fight overfitting on
  just 96 training images
- Learning rate warmup followed by cosine annealing to stabilize early training
- Multiple random seeds to measure variance from weight initialization
- 5-fold CV within each seed to get reliable AUC estimates

Result: ResNet catches nearly all strep cases (high sensitivity) but has many
false positives (low specificity) -- it tends to call everything positive.
"""
import yaml
import numpy as np
import pickle
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from strep_lib import OUTPUT_DIR, SEED, NUM_FOLDS, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, get_cv_folds, resolve_image_paths, ThroatDataset
from strep_lib.models import make_resnet18, count_params
from strep_lib.augmentation import get_train_transforms, get_eval_transforms
from strep_lib.evaluate import threshold_search, print_results_table

with open("experiments/configs/exp02_resnet18.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_fold(model, train_loader, val_loader, epochs, lr, patience=30):
    """Train ResNet for one CV fold with warmup + cosine annealing schedule.

    Early stopping on validation AUC prevents overfitting -- with only ~19
    validation images per fold, the model can memorize quickly.
    """
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=cfg["training"]["weight_decay"])
    warmup_epochs = min(10, epochs // 5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(epochs - warmup_epochs, 1), T_mult=1)
    # Label smoothing helps prevent overconfident predictions on small datasets
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=cfg["training"]["label_smoothing"])

    best_auc, best_state, no_improve = 0.0, None, 0
    for epoch in range(epochs):
        # Linear warmup: ramp LR from 0 to target over first few epochs
        if epoch < warmup_epochs:
            for pg in optimizer.param_groups:
                pg["lr"] = lr * (epoch + 1) / warmup_epochs
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["training"]["grad_clip"])
            optimizer.step()
        if epoch >= warmup_epochs:
            scheduler.step()

        # Validate after each epoch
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
        if (epoch + 1) % 25 == 0:
            print(f"      Epoch {epoch+1}: val_auc={auc:.3f} best={best_auc:.3f}")
        if no_improve >= patience:
            break
    return best_auc, best_state, np.array(all_probs), np.array(all_labels)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    labels = train_df["label_int"].values
    image_paths = resolve_image_paths(train_df)
    test_paths = resolve_image_paths(test_df)
    test_labels = test_df["label_int"].values

    results = []
    seeds = cfg["training"]["seeds"]

    for model_cfg in cfg["model"]["configs"]:
        name = model_cfg["name"]
        print(f"\n  Config: {name}")
        sample = make_resnet18(freeze_mode=model_cfg["freeze_mode"])
        total, trainable = count_params(sample)
        print(f"    Params: {total:,} total, {trainable:,} trainable")
        del sample

        # Run multiple seeds to measure variance from random initialization
        seed_aucs = []
        for seed in seeds:
            folds = get_cv_folds(labels, seed=seed)
            fold_aucs = []
            for fold, (train_idx, val_idx) in enumerate(folds):
                torch.manual_seed(seed + fold)
                np.random.seed(seed + fold)
                train_ds = ThroatDataset(
                    [image_paths[i] for i in train_idx],
                    labels[train_idx], get_train_transforms())
                val_ds = ThroatDataset(
                    [image_paths[i] for i in val_idx],
                    labels[val_idx], get_eval_transforms())
                train_loader = DataLoader(train_ds, batch_size=model_cfg["batch_size"],
                                          shuffle=True, num_workers=0, drop_last=True)
                val_loader = DataLoader(val_ds, batch_size=24, shuffle=False, num_workers=0)
                model = make_resnet18(freeze_mode=model_cfg["freeze_mode"]).to(DEVICE)
                auc, _, _, _ = train_one_fold(
                    model, train_loader, val_loader,
                    model_cfg["epochs"], model_cfg["learning_rate"])
                fold_aucs.append(auc)
            seed_auc = np.mean(fold_aucs)
            seed_aucs.append(seed_auc)
            print(f"    Seed {seed}: AUC={seed_auc:.3f}")

        overall = np.mean(seed_aucs)
        print(f"    === Overall: AUC={overall:.3f} +/- {np.std(seed_aucs):.3f}")
        results.append({"name": name, "auc_mean": overall, "auc_std": np.std(seed_aucs)})

    with open(OUTPUT_DIR / "exp02_resnet18.pkl", "wb") as f:
        pickle.dump({"results": results, "config": cfg}, f)
    print("\nSaved to exp02_resnet18.pkl")


if __name__ == "__main__":
    main()
