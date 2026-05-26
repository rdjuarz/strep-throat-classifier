"""Generate example augmented images for documentation."""
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

from strep_lib import IMAGE_DIR, IMAGE_SIZE
from strep_lib.data import load_dataframe
from strep_lib.augmentation import get_train_transforms, get_eval_transforms, IMAGENET_MEAN, IMAGENET_STD

OUTPUT = Path("/app/augmented/examples")


def denormalize(tensor):
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)
    img = tensor.permute(1, 2, 0).numpy()
    img = img * std + mean
    return np.clip(img, 0, 1)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    df = load_dataframe()

    pos = df[df["label_int"] == 1].iloc[0]
    neg = df[df["label_int"] == 0].iloc[0]

    train_transform = get_train_transforms()
    eval_transform = get_eval_transforms()

    for label_name, row in [("strep", pos), ("healthy", neg)]:
        img_path = str(IMAGE_DIR / row["ImageName"])
        pil_img = Image.open(img_path).convert("RGB")

        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        fig.suptitle(f"Augmentation Examples: {label_name.upper()}", fontsize=16)

        original = denormalize(eval_transform(pil_img))
        axes[0, 0].imshow(original)
        axes[0, 0].set_title("Original")
        axes[0, 0].axis("off")

        for i in range(1, 10):
            row_idx = i // 5
            col_idx = i % 5
            augmented = denormalize(train_transform(pil_img))
            axes[row_idx, col_idx].imshow(augmented)
            axes[row_idx, col_idx].set_title(f"Aug #{i}")
            axes[row_idx, col_idx].axis("off")

        fig.tight_layout()
        fig.savefig(OUTPUT / f"augmentation_{label_name}.png", dpi=150)
        plt.close(fig)
        print(f"Saved augmentation_{label_name}.png")


if __name__ == "__main__":
    main()
