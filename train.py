"""
============================================================
 Water Surface Waste Detection — Training Script
 Model : YOLOv11 (latest Ultralytics)
 Author: Water Waste AI Project
============================================================

Usage examples:
  # Train on GPU (recommended):
  python train.py --size s --epochs 150 --device 0

  # Train on CPU (slow but works):
  python train.py --size n --epochs 100 --device cpu --batch 8

  # Train large model for maximum accuracy:
  python train.py --size m --epochs 200 --device 0 --batch 8

  # Resume interrupted training:
  python train.py --resume runs/train/water_waste_yolo11s/weights/last.pt

Model size guide:
  n = nano   (~2.6M params)  — Fastest, use on RPi
  s = small  (~9.4M params)  — Best balance for RPi5 ✓ RECOMMENDED
  m = medium (~20M  params)  — Higher accuracy, GPU needed
  l = large  (~25M  params)  — High accuracy
  x = xlarge (~56M  params)  — Maximum accuracy
"""

import argparse
import os
from pathlib import Path
from ultralytics import YOLO


# ── Training ─────────────────────────────────────────────────

def train(
    data_yaml : str   = "configs/dataset.yaml",
    size      : str   = "s",
    epochs    : int   = 150,
    imgsz     : int   = 640,
    batch     : int   = 16,
    device    : str   = "0",
    resume    : str   = None,
):
    """Train YOLOv11 on the water waste dataset."""

    if resume:
        print(f"[INFO] Resuming training from: {resume}")
        model = YOLO(resume)
    else:
        model_name = f"yolo11{size}.pt"
        print(f"[INFO] Loading pretrained base: {model_name}")
        model = YOLO(model_name)

    print(f"[INFO] Dataset  : {data_yaml}")
    print(f"[INFO] Epochs   : {epochs}")
    print(f"[INFO] Img size : {imgsz}px")
    print(f"[INFO] Batch    : {batch}")
    print(f"[INFO] Device   : {device}")
    print("-" * 50)

    results = model.train(
        data    = data_yaml,
        epochs  = epochs,
        imgsz   = imgsz,
        batch   = batch,
        device  = device,
        project = "runs/train",
        name    = f"water_waste_yolo11{size}",

        # ── Convergence settings ──────────────────────────
        patience       = 25,        # Early stop after N epochs without improvement
        cos_lr         = True,      # Cosine LR schedule (better than step)
        optimizer      = "AdamW",
        lr0            = 0.01,      # Initial learning rate
        lrf            = 0.01,      # Final LR = lr0 * lrf
        warmup_epochs  = 3,
        weight_decay   = 0.0005,
        label_smoothing= 0.0,
        cache          = "ram",     # Cache images to RAM — faster training

        # ── Augmentation (tuned for outdoor water scenes) ─
        augment        = True,
        mosaic         = 1.0,       # 4-image mosaic — excellent for small objects
        mixup          = 0.15,      # Blends two training images
        copy_paste     = 0.1,       # Copy-paste augmentation
        degrees        = 20.0,      # Rotation ±20° — handles camera tilt
        flipud         = 0.5,       # Vertical flip
        fliplr         = 0.5,       # Horizontal flip
        hsv_h          = 0.02,      # Hue jitter — water color variation
        hsv_s          = 0.75,      # Saturation — sunny vs overcast water
        hsv_v          = 0.45,      # Brightness — sun glare / shadow
        translate      = 0.1,
        scale          = 0.5,       # Scale ±50%
        shear          = 2.0,
        perspective    = 0.0002,    # Slight perspective warp

        # ── Output & logging ──────────────────────────────
        plots          = True,      # Save confusion matrix, PR curve, etc.
        save           = True,
        save_period    = 10,        # Save checkpoint every N epochs
        verbose        = True,
        workers        = 4,
        val            = True,
    )

    save_dir   = Path(results.save_dir)
    best_pt    = save_dir / "weights" / "best.pt"

    print("\n" + "="*55)
    print("  Training Complete!")
    print(f"  Best weights : {best_pt}")
    print("="*55)

    # ── Auto-export ───────────────────────────────────────────
    print("\n[EXPORT] Exporting to ONNX (laptop / desktop)...")
    m = YOLO(str(best_pt))
    m.export(format="onnx", imgsz=imgsz, simplify=True, opset=12)
    print("  ✓ ONNX export done")

    print("[EXPORT] Exporting to NCNN (optimized for Raspberry Pi)...")
    m.export(format="ncnn", imgsz=imgsz)
    print("  ✓ NCNN export done")

    print("\n[DONE] All exports complete!")
    print(f"  .pt   model : {best_pt}")
    print(f"  .onnx model : {best_pt.with_suffix('.onnx')}")
    print(f"  ncnn  model : {save_dir}/weights/best_ncnn_model/")

    return results


# ── Validation ────────────────────────────────────────────────

def validate(weights: str, data_yaml: str, imgsz: int = 640):
    """Run validation and print metrics."""
    print(f"\n[VALIDATE] weights={weights}")
    model   = YOLO(weights)
    metrics = model.val(data=data_yaml, imgsz=imgsz, conf=0.25, iou=0.6, verbose=True)

    print("\n" + "="*55)
    print("  Validation Results")
    print("="*55)
    print(f"  mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"  Precision    : {metrics.box.mp:.4f}")
    print(f"  Recall       : {metrics.box.mr:.4f}")
    print("="*55)
    return metrics


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train YOLOv11 Water Waste Detection Model"
    )
    parser.add_argument("--data",     default="configs/dataset.yaml",
                        help="Path to dataset YAML")
    parser.add_argument("--size",     default="s",
                        choices=["n", "s", "m", "l", "x"],
                        help="YOLOv11 model size (n/s/m/l/x)")
    parser.add_argument("--epochs",   type=int,   default=150)
    parser.add_argument("--imgsz",    type=int,   default=640)
    parser.add_argument("--batch",    type=int,   default=16)
    parser.add_argument("--device",   default="0",
                        help="'0' for first GPU, 'cpu' for CPU")
    parser.add_argument("--resume",   default=None,
                        help="Path to last.pt to resume training")
    parser.add_argument("--validate", action="store_true",
                        help="Run validation after training")
    args = parser.parse_args()

    results = train(
        data_yaml = args.data,
        size      = args.size,
        epochs    = args.epochs,
        imgsz     = args.imgsz,
        batch     = args.batch,
        device    = args.device,
        resume    = args.resume,
    )

    if args.validate:
        best = str(Path(results.save_dir) / "weights" / "best.pt")
        validate(best, args.data, args.imgsz)
