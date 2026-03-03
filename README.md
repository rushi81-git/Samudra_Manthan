# 🌊 Water Surface Waste Detection — YOLOv11

Real-time detection of **solid and liquid waste** on water surfaces.  
Supports **Laptop webcam**, **USB cameras**, and **Raspberry Pi 5** (Camera Module v2/v3).

---

## 📁 Project Structure

```
water_waste_detection/
├── train.py                  ← Train YOLOv11 on your dataset
├── detect.py                 ← Real-time detection (laptop / USB cam)
├── prepare_dataset.py        ← Merge & organize your 4+ datasets
├── requirements.txt          ← Python dependencies
├── configs/
│   └── dataset.yaml          ← Dataset config (edit class names here!)
├── utils/
│   ├── augment.py            ← Water-tuned augmentation pipeline
│   └── visualize.py          ← Dataset visualization helpers
├── raspberry_pi/
│   ├── rpi_detect.py         ← Optimized RPi 5 detection script
│   └── install_rpi.sh        ← One-click RPi 5 setup
└── dataset/                  ← Your dataset goes here (auto-created)
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

---

## ⚡ Quick Start

### Step 1 — Install dependencies (PC / Linux / Mac)
```bash
pip install -r requirements.txt
```

### Step 2 — Prepare your datasets
```bash
python prepare_dataset.py \
    --datasets /path/to/dataset1 /path/to/dataset2 /path/to/dataset3 /path/to/dataset4 \
    --output dataset \
    --verify \
    --nc 6
```
> **IMPORTANT:** Edit `configs/dataset.yaml` and update the `names:` field  
> to match your actual class label names before training!

### Step 3 — Train
```bash
# Recommended (GPU):
python train.py --size s --epochs 150 --device 0

# CPU only:
python train.py --size n --epochs 100 --device cpu --batch 8
```
Output: `runs/train/water_waste_yolo11s/weights/best.pt`  
Auto-exports: `best.onnx` and `best_ncnn_model/` (for RPi)

### Step 4 — Detect on Laptop
```bash
# Webcam:
python detect.py --weights runs/train/water_waste_yolo11s/weights/best.pt --source 0

# External USB camera:
python detect.py --weights best.pt --source 1

# Video file:
python detect.py --weights best.pt --source myvideo.mp4 --save

# IP / RTSP Camera:
python detect.py --weights best.pt --source "rtsp://192.168.1.100/stream"
```

### Step 5 — Raspberry Pi 5
```bash
# 1. Copy these files to your RPi:
#    - raspberry_pi/rpi_detect.py
#    - raspberry_pi/install_rpi.sh
#    - best_ncnn_model/  (entire folder from training output)

# 2. Run setup (once):
chmod +x install_rpi.sh && ./install_rpi.sh

# 3. Activate environment:
source ~/water_waste_env/bin/activate

# 4. Run detection:
python rpi_detect.py --weights best_ncnn_model --picamera --imgsz 320
```

---

## 🏗️ Model Architecture

| Component      | Detail                               |
|----------------|--------------------------------------|
| Base Model     | YOLOv11 (Ultralytics, Nov 2024)     |
| Recommended    | YOLOv11s for RPi, YOLOv11m for GPU  |
| Input Size     | 640×640 train · 320×320 RPi runtime |
| Export Formats | PyTorch .pt → ONNX → NCNN           |

---

## 🍓 Raspberry Pi 5 Performance

| Model + Format | Image Size | FPS (RPi 5) | Accuracy |
|----------------|-----------|-------------|----------|
| YOLOv11n NCNN  | 320px     | 10–14 FPS   | Good     |
| YOLOv11n NCNN  | 640px     | 4–6 FPS     | Better   |
| YOLOv11s NCNN  | 320px     | 4–6 FPS     | Great ✓  |
| YOLOv11s ONNX  | 320px     | 3–5 FPS     | Great    |

**Recommended for RPi 5:** `YOLOv11n NCNN` at `320px` for real-time (~12 FPS)

---

## 📦 Dataset Format (YOLO)

Each label `.txt` file contains one row per object:
```
class_id  center_x  center_y  width  height
```
All values normalized to `[0.0, 1.0]`.

Example:
```
0  0.512  0.334  0.145  0.098
2  0.788  0.612  0.231  0.175
```

---

## 🎯 Tips for Maximum Accuracy

1. **More data = better results** — aim for 300–500+ images per class
2. **Balance your classes** — use equal samples per waste type
3. **Good labels** — tight bounding boxes around each object
4. **Use `--size m` or `l`** when training on GPU
5. **Adjust conf threshold** — try `0.35–0.50` based on validation results
6. **Water augmentations** are pre-configured for glare, reflections, colour shifts

---

## ⌨️ detect.py Keyboard Shortcuts

| Key   | Action                        |
|-------|-------------------------------|
| `q`   | Quit                          |
| `s`   | Save screenshot               |
| `p`   | Pause / Resume                |
| `+`   | Increase confidence threshold |
| `-`   | Decrease confidence threshold |

---

## 📝 License
MIT License — free to use for research and commercial applications.
