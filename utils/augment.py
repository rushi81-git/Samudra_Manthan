"""
============================================================
 Water Surface Waste Detection — Custom Augmentation
 Tuned for outdoor water scenes: glare, reflections,
 colour shifts, perspective distortion
============================================================
"""

import numpy as np
import cv2

try:
    import albumentations as A
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False
    print("[WARN] albumentations not installed — using OpenCV-only augmentations")


# ── Albumentations pipeline ───────────────────────────────────

def get_water_augmentation_pipeline(imgsz: int = 640):
    """
    Full augmentation pipeline using albumentations.
    Designed specifically for:
      - Water colour variation (clear/murky/green/brown)
      - Sun glare and reflections
      - Camera angle variation (pole-mounted, drone, handheld)
      - Floating debris at varying scales
      - Motion blur (waves, moving camera)
    """
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("Install albumentations: pip install albumentations")

    return A.Compose([

        # ── Geometric ──────────────────────────────────────
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=30, border_mode=cv2.BORDER_REFLECT_101, p=0.4),
        A.Perspective(scale=(0.02, 0.06), p=0.3),
        A.RandomScale(scale_limit=0.35, p=0.4),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.2,
            rotate_limit=15, p=0.4
        ),

        # ── Water colour simulation ───────────────────────
        A.OneOf([
            # Clear blue/green water
            A.ColorJitter(
                brightness=0.3, contrast=0.3,
                saturation=0.5, hue=0.06, p=1.0
            ),
            # Murky / turbid water
            A.HueSaturationValue(
                hue_shift_limit=15,
                sat_shift_limit=40,
                val_shift_limit=30, p=1.0
            ),
            # CLAHE — enhance contrast (simulate overcast flat light)
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
        ], p=0.7),

        # ── Sun glare / brightness variation ─────────────
        A.RandomBrightnessContrast(
            brightness_limit=0.35,
            contrast_limit=0.35, p=0.6
        ),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),

        # ── Water surface blur effects ────────────────────
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),    # Camera out-of-focus
            A.MotionBlur(blur_limit=(3, 9), p=1.0),      # Moving camera / waves
            A.MedianBlur(blur_limit=5, p=1.0),           # Smooth water reflection
        ], p=0.25),

        # ── Sensor noise (RPi camera noise) ──────────────
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 60.0), p=1.0),
            A.ISONoise(
                color_shift=(0.01, 0.05),
                intensity=(0.1, 0.5), p=1.0
            ),
        ], p=0.25),

        # ── Simulate partial occlusion by debris ─────────
        A.CoarseDropout(
            max_holes=8, max_height=40, max_width=40,
            min_holes=1, min_height=10, min_width=10,
            fill_value=0, p=0.2
        ),

        # ── Simulate water spray / mist on lens ──────────
        A.RandomFog(fog_coef_lower=0.05, fog_coef_upper=0.2, p=0.1),

        # ── Final resize ──────────────────────────────────
        A.Resize(imgsz, imgsz),

    ], bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.3,         # Drop box if <30% visible after aug
        filter_invalid_bboxes=True,
    ))


def augment_sample(
    image        : np.ndarray,
    bboxes       : list,
    class_labels : list,
    pipeline,
) -> tuple:
    """
    Apply pipeline to one image + YOLO bounding boxes.

    Args:
        image        : np.ndarray (H, W, 3) BGR
        bboxes       : list of [cx, cy, w, h] normalized [0, 1]
        class_labels : list of int class ids
        pipeline     : albumentations Compose object

    Returns:
        aug_image     : np.ndarray
        aug_bboxes    : list of [cx, cy, w, h]
        aug_labels    : list of int
    """
    result = pipeline(
        image=image,
        bboxes=bboxes,
        class_labels=class_labels,
    )
    return result["image"], result["bboxes"], result["class_labels"]


# ── OpenCV-only fallback (no albumentations required) ────────

def basic_augment(image: np.ndarray) -> np.ndarray:
    """
    Lightweight augmentation using only OpenCV.
    Useful when albumentations is not installed.
    """
    # Random horizontal flip
    if np.random.rand() < 0.5:
        image = cv2.flip(image, 1)

    # Random brightness / contrast
    alpha = np.random.uniform(0.7, 1.3)    # Contrast
    beta  = np.random.randint(-30, 30)     # Brightness
    image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    # Random blur
    if np.random.rand() < 0.2:
        k = np.random.choice([3, 5])
        image = cv2.GaussianBlur(image, (k, k), 0)

    # Random Gaussian noise
    if np.random.rand() < 0.2:
        noise = np.random.normal(0, 15, image.shape).astype(np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return image


# ── Quick test ────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("[TEST] Augmentation pipeline test")

    # Create dummy image
    dummy_img    = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dummy_bboxes = [[0.5, 0.5, 0.3, 0.3], [0.2, 0.8, 0.1, 0.1]]
    dummy_labels = [0, 2]

    if ALBUMENTATIONS_AVAILABLE:
        pipeline = get_water_augmentation_pipeline(imgsz=640)
        aug_img, aug_boxes, aug_lbls = augment_sample(
            dummy_img, dummy_bboxes, dummy_labels, pipeline)
        print(f"  Input  shape: {dummy_img.shape}")
        print(f"  Output shape: {aug_img.shape}")
        print(f"  Boxes in: {len(dummy_bboxes)}  Boxes out: {len(aug_boxes)}")
        print("  [OK] Albumentations pipeline working!")
    else:
        aug_img = basic_augment(dummy_img)
        print(f"  Basic augmentation output shape: {aug_img.shape}")
        print("  [OK] Basic augmentation working!")
