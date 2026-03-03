"""
============================================================
 Water Surface Waste Detection — Visualization Utilities
============================================================
Helpers for:
  - Drawing labeled bounding boxes
  - Displaying dataset samples
  - Plotting training metrics
  - Generating detection summary images
"""

import cv2
import numpy as np
import os
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# ── Config ────────────────────────────────────────────────────

CLASS_COLORS_BGR = {
    0: (0,   165, 255),   # plastic_bottle — orange
    1: (0,   255, 255),   # plastic_bag    — yellow
    2: (255, 255,   0),   # foam           — cyan
    3: (0,   200,   0),   # organic_waste  — green
    4: (255,   0, 180),   # oil_spill      — pink/purple
    5: (0,     0, 255),   # mixed_waste    — red
}

CLASS_COLORS_RGB = {k: (v[2], v[1], v[0]) for k, v in CLASS_COLORS_BGR.items()}

DEFAULT_NAMES = {
    0: "plastic_bottle",
    1: "plastic_bag",
    2: "foam",
    3: "organic_waste",
    4: "oil_spill",
    5: "mixed_waste",
}


# ── OpenCV drawing ────────────────────────────────────────────

def draw_yolo_boxes(image: np.ndarray, labels_path: str,
                    names: dict = None, thickness: int = 2) -> np.ndarray:
    """
    Draw YOLO-format labels on an image (from a .txt file).

    Args:
        image       : BGR numpy array
        labels_path : path to .txt label file
        names       : {class_id: class_name} dict
        thickness   : line thickness

    Returns:
        Annotated BGR image
    """
    if names is None:
        names = DEFAULT_NAMES

    h, w = image.shape[:2]
    out  = image.copy()

    if not os.path.exists(labels_path):
        print(f"[WARN] Label file not found: {labels_path}")
        return out

    with open(labels_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = [float(v) for v in parts[1:]]

            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            color = CLASS_COLORS_BGR.get(cls_id, (200, 200, 200))
            label = names.get(cls_id, f"class_{cls_id}")

            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(out, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return out


# ── Dataset visualization ─────────────────────────────────────

def show_dataset_samples(dataset_dir: str, num_samples: int = 16,
                          split: str = "train", names: dict = None,
                          save_path: str = None):
    """
    Display a grid of dataset images with their labels.

    Args:
        dataset_dir : Root dataset directory
        num_samples : Number of samples to display
        split       : 'train' / 'val' / 'test'
        names       : Class name dictionary
        save_path   : If given, save grid image instead of displaying
    """
    if not MATPLOTLIB_AVAILABLE:
        print("[WARN] matplotlib not installed. Install: pip install matplotlib")
        return

    if names is None:
        names = DEFAULT_NAMES

    img_dir = Path(dataset_dir) / "images" / split
    lbl_dir = Path(dataset_dir) / "labels" / split

    img_files = sorted(img_dir.glob("*"))
    img_files = [f for f in img_files
                 if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]

    if len(img_files) == 0:
        print(f"[WARN] No images found in {img_dir}")
        return

    img_files = img_files[:num_samples]
    cols      = 4
    rows      = (len(img_files) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    fig.suptitle(f"Dataset Samples — {split} split", fontsize=14, fontweight="bold")
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes.flatten()

    for i, img_path in enumerate(img_files):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        img_ann  = draw_yolo_boxes(img, str(lbl_path), names)
        img_rgb  = cv2.cvtColor(img_ann, cv2.COLOR_BGR2RGB)

        axes[i].imshow(img_rgb)
        axes[i].set_title(img_path.stem[:20], fontsize=7)
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[INFO] Grid saved: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_class_distribution(dataset_dir: str, names: dict = None,
                             save_path: str = None):
    """Bar chart of class instance counts across all splits."""
    if not MATPLOTLIB_AVAILABLE:
        return

    if names is None:
        names = DEFAULT_NAMES

    from collections import Counter
    counter = Counter()
    for lbl_file in Path(dataset_dir).rglob("*.txt"):
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    counter[int(parts[0])] += 1

    if not counter:
        print("[WARN] No labels found")
        return

    cls_ids = sorted(counter.keys())
    counts  = [counter[c] for c in cls_ids]
    labels  = [names.get(c, f"class_{c}") for c in cls_ids]
    colors  = [
        "#{:02x}{:02x}{:02x}".format(*CLASS_COLORS_RGB.get(c, (128, 128, 128)))
        for c in cls_ids
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_title("Class Distribution in Dataset", fontsize=13, fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Instances")
    ax.tick_params(axis="x", rotation=25)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(counts) * 0.01,
                str(count), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"[INFO] Distribution chart saved: {save_path}")
    else:
        plt.show()

    plt.close()


# ── Quick test ────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        dataset_dir = sys.argv[1]
        print(f"[INFO] Visualizing dataset: {dataset_dir}")
        show_dataset_samples(dataset_dir, num_samples=16,
                             save_path="dataset_samples.jpg")
        plot_class_distribution(dataset_dir,
                                save_path="class_distribution.png")
    else:
        print("Usage: python utils/visualize.py <dataset_dir>")
