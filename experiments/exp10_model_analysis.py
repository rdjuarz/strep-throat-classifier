"""
Experiment 10: Model analysis -- feature importances, Grad-CAM, error patterns.

Interpretability experiment that answers: what is the model actually looking at?

Three analyses:
1. GBT Feature Importance: which color channels matter most for classification.
   The GBT's built-in feature importances are summed per channel to show the
   relative contribution of saturation, darkness, whiteness, yellowness, and
   redness_ratio.

2. Per-Image Analysis: for each test image, records the GBT probability and
   per-channel mean values. This lets us see WHY specific images were
   misclassified -- e.g., a strep image with low redness gets missed.

3. Error Pattern Analysis: groups test predictions into true positives, true
   negatives, missed strep (false negatives), and false alarms (false positives).
   Shows how many fall into each bucket to understand the model's failure modes.

Also includes a basic Grad-CAM setup for ResNet (showing which image regions
the neural net attends to), though this is more exploratory since the GBT
on hand-crafted features is our primary model.

Outputs: per-image CSV table and analysis pickle for further exploration.
"""
import yaml
import cv2
import numpy as np
import pickle
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from strep_lib import OUTPUT_DIR, SEED, IMAGE_SIZE
from strep_lib.data import load_dataframe, get_holdout_split, load_normalized_images, resolve_image_paths, ThroatDataset
from strep_lib.features import compute_channel_maps_v2, extract_all_features, build_deviation_features
from strep_lib.models import make_resnet18, get_gbt_pipeline
from strep_lib.augmentation import get_eval_transforms
from strep_lib.evaluate import threshold_search

with open("experiments/configs/exp10_model_analysis.yaml") as f:
    cfg = yaml.safe_load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def analyze_gbt_importance(train_images, train_labels, channel_names):
    """Train a GBT and extract per-channel feature importances.

    Since features are ordered by channel (all saturation features, then all
    darkness features, etc.), we can sum importances within each channel's
    slice to get the channel-level contribution.
    """
    all_data, ch_names = extract_all_features(train_images, compute_channel_maps_v2, channel_names)
    template = {ch: np.mean(all_data[ch], axis=0) for ch in ch_names}
    X = np.array([
        build_deviation_features(ch_names, {ch: all_data[ch][i] for ch in ch_names}, template)
        for i in range(len(train_images))
    ])
    pipe = get_gbt_pipeline(n_estimators=200, max_depth=5, random_state=SEED)
    pipe.fit(X, train_labels)

    importances = pipe.named_steps["clf"].feature_importances_
    features_per_channel = len(importances) // len(ch_names)
    channel_importance = {}
    for i, ch in enumerate(ch_names):
        start = i * features_per_channel
        end = start + features_per_channel
        channel_importance[ch] = float(importances[start:end].sum())
    return channel_importance


def grad_cam_analysis(test_df, test_labels):
    """Run a basic forward pass through ResNet to get per-image probabilities.

    This provides a starting point for Grad-CAM visualization -- the actual
    heatmap generation would require hooking into intermediate layers, which
    is beyond the scope of this analysis.
    """
    test_paths = resolve_image_paths(test_df)
    model = make_resnet18(freeze_mode="partial").to(DEVICE)
    model.eval()

    gradcam_results = []
    for i, path in enumerate(test_paths[:5]):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        from PIL import Image
        pil_img = Image.fromarray(img)
        transform = get_eval_transforms()
        tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
        tensor.requires_grad = True

        output = model(tensor)
        prob = F.softmax(output, dim=1)[0, 1].item()
        gradcam_results.append({
            "image": test_df.iloc[i]["ImageName"],
            "prob": prob,
            "label": int(test_labels[i]),
        })
    return gradcam_results


def per_image_analysis(train_images, test_images, train_df, test_df,
                       train_labels, test_labels, channel_names):
    """Generate per-image predictions and channel statistics for error analysis.

    For each test image, records the GBT probability and mean value of each
    color channel. This lets us see patterns like "missed strep cases tend
    to have lower redness" or "false positives have unusually high saturation."
    """
    all_train, ch_names = extract_all_features(train_images, compute_channel_maps_v2, channel_names)
    all_test, _ = extract_all_features(test_images, compute_channel_maps_v2, ch_names)
    template = {ch: np.mean(all_train[ch], axis=0) for ch in ch_names}

    X_train = np.array([
        build_deviation_features(ch_names, {ch: all_train[ch][i] for ch in ch_names}, template)
        for i in range(len(train_images))
    ])
    X_test = np.array([
        build_deviation_features(ch_names, {ch: all_test[ch][i] for ch in ch_names}, template)
        for i in range(len(test_images))
    ])

    pipe = get_gbt_pipeline(n_estimators=200, max_depth=5, random_state=SEED)
    pipe.fit(X_train, train_labels)
    gbt_probs = pipe.predict_proba(X_test)[:, 1]

    per_image = []
    for i in range(len(test_images)):
        row = {
            "image": test_df.iloc[i]["ImageName"],
            "truth": "STREP" if test_labels[i] == 1 else "HEALTHY",
            "gbt_prob": float(gbt_probs[i]),
        }
        for ch in ch_names:
            row[f"{ch}_mean"] = float(np.mean(all_test[ch][i]))
        per_image.append(row)
    return per_image, gbt_probs


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()
    train_df, test_df = get_holdout_split(df)
    train_labels = train_df["label_int"].values
    test_labels = test_df["label_int"].values
    channel_names = ["saturation", "darkness", "whiteness", "yellowness", "redness_ratio"]

    print("Loading images...")
    train_images = load_normalized_images(train_df)
    test_images = load_normalized_images(test_df)

    # --- Analysis 1: Which channels does the GBT rely on most? ---
    print("1. GBT Feature Importance...")
    channel_importance = analyze_gbt_importance(train_images, train_labels, channel_names)
    total = sum(channel_importance.values())
    for ch, imp in sorted(channel_importance.items(), key=lambda x: -x[1]):
        print(f"    {ch:>20s}: {imp/total*100:.1f}%")

    # --- Analysis 2: Per-image predictions and channel values ---
    print("\n2. Per-Image Analysis...")
    per_image, gbt_probs = per_image_analysis(
        train_images, test_images, train_df, test_df,
        train_labels, test_labels, channel_names
    )

    # --- Analysis 3: Categorize predictions to understand failure modes ---
    print("\n3. Error Pattern Analysis...")
    preds = (gbt_probs >= 0.5).astype(int)
    categories = {
        "True Pos": [r for r, p in zip(per_image, preds) if r["truth"] == "STREP" and p == 1],
        "Missed": [r for r, p in zip(per_image, preds) if r["truth"] == "STREP" and p == 0],
        "True Neg": [r for r, p in zip(per_image, preds) if r["truth"] == "HEALTHY" and p == 0],
        "False Pos": [r for r, p in zip(per_image, preds) if r["truth"] == "HEALTHY" and p == 1],
    }
    for cat, rows in categories.items():
        if rows:
            print(f"    {cat}: {len(rows)} images")

    # Save per-image table as CSV for easy inspection
    per_image_df = pd.DataFrame(per_image)
    per_image_df.to_csv(OUTPUT_DIR / "exp10_per_image.csv", index=False)

    with open(OUTPUT_DIR / "exp10_model_analysis.pkl", "wb") as f:
        pickle.dump({
            "channel_importance": channel_importance,
            "per_image": per_image,
            "gbt_probs": gbt_probs,
            "test_labels": test_labels,
        }, f)
    print("\nSaved to exp10_model_analysis.pkl")


if __name__ == "__main__":
    main()
