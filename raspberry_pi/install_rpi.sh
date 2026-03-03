#!/bin/bash
# ============================================================
#  Raspberry Pi 5 — One-Click Setup Script
#  Water Surface Waste Detection (YOLOv11)
# ============================================================
# Run once on your RPi:
#   chmod +x install_rpi.sh && ./install_rpi.sh

set -e

echo ""
echo "=============================================="
echo "  RPi5 Water Waste Detection — Setup"
echo "=============================================="
echo ""

# ── System packages ───────────────────────────────────────────
echo "[1/5] Updating system packages..."
sudo apt-get update -y -q
sudo apt-get install -y -q \
    python3-pip python3-dev python3-venv \
    libopencv-dev python3-opencv \
    libatlas-base-dev \
    libjpeg-dev libpng-dev \
    libavcodec-dev libavformat-dev libswscale-dev \
    cmake build-essential git wget

# ── PiCamera2 ─────────────────────────────────────────────────
echo "[2/5] Installing picamera2..."
sudo apt-get install -y -q python3-picamera2 2>/dev/null \
    || pip3 install picamera2 --break-system-packages 2>/dev/null \
    || echo "  [WARN] picamera2 not available — USB camera will still work"

# ── Python virtual env ────────────────────────────────────────
echo "[3/5] Creating Python virtual environment..."
python3 -m venv ~/water_waste_env --system-site-packages

# ── Python packages ───────────────────────────────────────────
echo "[4/5] Installing Python packages..."
source ~/water_waste_env/bin/activate

pip install --upgrade pip -q
pip install ultralytics         -q   # YOLOv11
pip install opencv-python-headless -q
pip install numpy Pillow PyYAML -q
pip install onnxruntime         -q   # For .onnx model inference

# NCNN Python bindings (optional - ultralytics handles ncnn export)
pip install ncnn 2>/dev/null || true

echo "[5/5] Done!"

# ── Activation helper ─────────────────────────────────────────
ACTIVATE_LINE="alias water_ai='source ~/water_waste_env/bin/activate'"
if ! grep -q "water_ai" ~/.bashrc; then
    echo "$ACTIVATE_LINE" >> ~/.bashrc
    echo "  Added 'water_ai' alias to ~/.bashrc"
fi

echo ""
echo "=============================================="
echo "  Setup Complete!"
echo "=============================================="
echo ""
echo "  To activate environment:"
echo "    source ~/water_waste_env/bin/activate"
echo ""
echo "  Run detection (RPi Camera):"
echo "    python rpi_detect.py --weights best_ncnn_model --picamera --imgsz 320"
echo ""
echo "  Run detection (USB Camera):"
echo "    python rpi_detect.py --weights best_ncnn_model --imgsz 320"
echo ""
echo "  Run headless (no screen):"
echo "    python rpi_detect.py --weights best_ncnn_model --picamera --headless"
echo ""
echo "  NOTE: Copy best_ncnn_model/ folder from training PC to this RPi"
echo "=============================================="
echo ""
