"""
============================================================
 Water Surface Waste Detection
 Dataset Preparation & Merging Script
============================================================
Merges multiple datasets (4+) into a single YOLOv11-ready
folder with train / val / test splits.

Usage:
  python prepare_dataset.py \
      --datasets /path/to/ds1 /path/to/ds2 /path/to/ds3 /path/to/ds4 \
      --output   dataset \
      --train    0.7 \
      --val      0.2 \
      --verify \
      --nc       6
"""

import os
import shutil
import random
import argparse
from pathlib import Path


# ── Helpers ──────────────────────────────────────────────────

def collect_pairs(source_dirs: list) -> list:
    """
    Walk each source directory and collect (image, label) path pairs.
    Supports both flat structure and images/ + labels/ sub-folders.
    """
    pairs = []
    valid_img_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for src in source_dirs:
        src = Path(src)
        if not src.exists():
            print(f"[WARN] Directory not found, skipping: {src}")
            continue

        # Detect layout
        if (src / "images").exists():
            img_root = src / "images"
            lbl_root = src / "labels"
        else:
            img_root = src
            lbl_root = src

        found = 0
        for img_file in img_root.rglob("*"):
            if img_file.suffix.lower() not in valid_img_ext:
                continue
            lbl_file = lbl_root / (img_file.stem + ".txt")
            if not lbl_file.exists():
                # Try same folder as image
                lbl_file = img_file.parent / (img_file.stem + ".txt")
            if lbl_file.exists():
                pairs.append((img_file, lbl_file))
                found += 1
            else:
                print(f"  [WARN] No label for: {img_file.name}")

        print(f"  [INFO] {src.name}: {found} labeled images found")

    return pairs


def split_and_copy(pairs: list, output_dir: str,
                   train_ratio: float, val_ratio: float):
    """Split pairs into train/val/test and copy to output directory."""
    out = Path(output_dir)
    for split in ["train", "val", "test"]:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    random.shuffle(pairs)
    n      = len(pairs)
    n_tr   = int(n * train_ratio)
    n_val  = int(n * val_ratio)

    splits = {
        "train": pairs[:n_tr],
        "val":   pairs[n_tr : n_tr + n_val],
        "test":  pairs[n_tr + n_val :],
    }

    for split, split_pairs in splits.items():
        for img_path, lbl_path in split_pairs:
            # Avoid name collisions by prefixing with parent folder name
            prefix = img_path.parent.name + "_"
            dst_img = out / "images" / split / (prefix + img_path.name)
            dst_lbl = out / "labels" / split / (prefix + img_path.stem + ".txt")
            shutil.copy2(img_path, dst_img)
            shutil.copy2(lbl_path, dst_lbl)
        print(f"  {split:5s} : {len(split_pairs):4d} samples")

    print(f"\n  Total  : {n} samples")
    print(f"  Output : {output_dir}/")


def verify_labels(dataset_dir: str, num_classes: int) -> bool:
    """Validate all YOLO label files in the dataset."""
    dataset = Path(dataset_dir)
    errors  = 0
    checked = 0

    for lbl_file in dataset.rglob("*.txt"):
        with open(lbl_file) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    print(f"  [ERROR] Wrong number of fields at {lbl_file.name}:{i+1}")
                    errors += 1
                    continue
                try:
                    cls  = int(parts[0])
                    vals = [float(v) for v in parts[1:]]
                except ValueError:
                    print(f"  [ERROR] Non-numeric values at {lbl_file.name}:{i+1}")
                    errors += 1
                    continue
                if cls >= num_classes or cls < 0:
                    print(f"  [ERROR] Class {cls} out of range [0,{num_classes-1}] "
                          f"at {lbl_file.name}:{i+1}")
                    errors += 1
                for v in vals:
                    if not (0.0 <= v <= 1.0):
                        print(f"  [ERROR] Value {v} not in [0,1] at {lbl_file.name}:{i+1}")
                        errors += 1
                checked += 1

    if errors == 0:
        print(f"  [OK] All {checked} label entries are valid!")
        return True
    else:
        print(f"  [FAIL] {errors} errors in labels — fix before training!")
        return False


def print_class_distribution(dataset_dir: str, names: list = None):
    """Print how many instances of each class exist."""
    from collections import Counter
    dataset = Path(dataset_dir)
    counter = Counter()

    for lbl_file in dataset.rglob("*.txt"):
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    counter[int(parts[0])] += 1

    print("\n  Class distribution:")
    for cls_id, count in sorted(counter.items()):
        name = names[cls_id] if names and cls_id < len(names) else f"class_{cls_id}"
        bar  = "█" * min(40, count // max(1, max(counter.values()) // 40))
        print(f"    [{cls_id}] {name:20s} {count:5d}  {bar}")


# ── Main ─────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge & prepare water waste datasets for YOLOv11 training"
    )
    parser.add_argument("--datasets", nargs="+", required=True,
                        help="One or more dataset directory paths")
    parser.add_argument("--output",   default="dataset",
                        help="Output directory (default: dataset)")
    parser.add_argument("--train",    type=float, default=0.70,
                        help="Train split ratio (default: 0.70)")
    parser.add_argument("--val",      type=float, default=0.20,
                        help="Val split ratio   (default: 0.20)")
    parser.add_argument("--seed",     type=int,   default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--verify",   action="store_true",
                        help="Validate labels after organizing")
    parser.add_argument("--nc",       type=int,   default=6,
                        help="Number of classes (for verification)")
    args = parser.parse_args()

    random.seed(args.seed)

    print("\n" + "="*55)
    print("  Water Waste Dataset Preparation")
    print("="*55)

    print(f"\n[STEP 1] Collecting images from {len(args.datasets)} dataset(s)...")
    all_pairs = collect_pairs(args.datasets)

    if len(all_pairs) == 0:
        print("\n[ERROR] No valid image-label pairs found. Check your dataset paths.")
        exit(1)

    print(f"\n[STEP 2] Splitting and copying ({args.train:.0%}/{args.val:.0%}/"
          f"{1-args.train-args.val:.0%})...")
    split_and_copy(all_pairs, args.output, args.train, args.val)

    if args.verify:
        print(f"\n[STEP 3] Verifying label integrity (nc={args.nc})...")
        verify_labels(args.output, args.nc)

    print_class_distribution(args.output)

    print("\n" + "="*55)
    print("  Dataset ready! Next step:")
    print(f"  python train.py --data configs/dataset.yaml --size s")
    print("="*55 + "\n")
