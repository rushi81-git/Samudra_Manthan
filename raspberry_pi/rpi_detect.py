"""
============================================================
 Water Surface Waste Detection — Raspberry Pi 5
 Optimized for RPi Camera Module v2/v3 and USB cameras
 Uses NCNN model for maximum ARM CPU performance
============================================================

Usage examples:
  # RPi Camera Module (fastest):
  python rpi_detect.py --weights best_ncnn_model --picamera --imgsz 320

  # USB camera:
  python rpi_detect.py --weights best_ncnn_model --imgsz 320

  # Headless mode (no screen connected):
  python rpi_detect.py --weights best_ncnn_model --picamera --headless

  # Higher accuracy (slower):
  python rpi_detect.py --weights best_ncnn_model --picamera --imgsz 640

  # Save detections log to file:
  python rpi_detect.py --weights best_ncnn_model --picamera --log detections.csv

Performance guide (RPi 5):
  NCNN  + 320px  → ~10–14 FPS   ← RECOMMENDED
  NCNN  + 640px  → ~4–6  FPS
  ONNX  + 320px  → ~6–8  FPS
  .pt   + 320px  → ~3–4  FPS (requires more RAM)
"""

import cv2
import time
import argparse
import csv
from datetime import datetime
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] Ultralytics not installed. Run: pip install ultralytics")
    exit(1)


# ── Class colors ──────────────────────────────────────────────
CLASS_COLORS = {
    0: (0,   165, 255),
    1: (0,   255, 255),
    2: (255, 255,   0),
    3: (0,   200,   0),
    4: (255,   0, 180),
    5: (0,     0, 255),
}


# ── Camera abstraction ────────────────────────────────────────

class PiCameraSource:
    """Picamera2 wrapper (RPi Camera Module v2/v3)."""
    def __init__(self, width=640, height=480, fps=30):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},
            controls={"FrameRate": fps}
        )
        self.cam.configure(cfg)
        self.cam.start()
        time.sleep(0.5)          # Warm-up
        print(f"[INFO] PiCamera2 started ({width}x{height} @ {fps}fps)")

    def read(self):
        import numpy as np
        frame = self.cam.capture_array()
        return True, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def release(self):
        self.cam.stop()


class OpenCVCameraSource:
    """OpenCV camera (USB webcam or any V4L2 device)."""
    def __init__(self, device=0, width=640, height=480):
        self.cap = cv2.VideoCapture(device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera device: {device}")
        print(f"[INFO] USB/V4L2 camera opened (device {device})")

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()


def get_camera(use_picamera: bool, width=640, height=480):
    """Return appropriate camera source."""
    if use_picamera:
        try:
            return PiCameraSource(width, height)
        except Exception as e:
            print(f"[WARN] PiCamera2 failed: {e}")
            print("[INFO] Falling back to USB camera (device 0)")
    return OpenCVCameraSource(0, width, height)


# ── Detection loop ────────────────────────────────────────────

def run(
    weights      : str   = "best_ncnn_model",
    conf         : float = 0.45,
    imgsz        : int   = 320,
    use_picamera : bool  = False,
    headless     : bool  = False,
    log_path     : str   = None,
    cam_width    : int   = 640,
    cam_height   : int   = 480,
):
    print(f"[INFO] Model  : {weights}")
    print(f"[INFO] ImgSz  : {imgsz}px")
    print(f"[INFO] Conf   : {conf}")
    print(f"[INFO] Camera : {'RPi Module' if use_picamera else 'USB/V4L2'}")
    print(f"[INFO] Display: {'OFF (headless)' if headless else 'ON'}")

    model = YOLO(weights)
    names = model.names

    camera = get_camera(use_picamera, cam_width, cam_height)

    log_writer = None
    log_file   = None
    if log_path:
        log_file   = open(log_path, "w", newline="")
        log_writer = csv.writer(log_file)
        log_writer.writerow(["timestamp", "fps", "class", "confidence", "x1", "y1", "x2", "y2"])
        print(f"[INFO] Logging to: {log_path}")

    prev_time = time.time()
    frame_count = 0

    print("\n[RUNNING] Press Ctrl+C to stop.\n")

    try:
        while True:
            ret, frame = camera.read()
            if not ret:
                print("[ERROR] Frame read failed")
                break

            # ── Inference ──────────────────────────────────
            results = model(frame, conf=conf, imgsz=imgsz, verbose=False)

            # ── Draw ───────────────────────────────────────
            annotated = frame.copy()
            detections = []

            if results[0].boxes is not None:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls_id = int(box.cls[0])
                    conf_  = float(box.conf[0])
                    label  = names.get(cls_id, f"cls{cls_id}")
                    color  = CLASS_COLORS.get(cls_id, (200, 200, 200))

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    text = f"{label} {conf_:.2f}"
                    cv2.putText(annotated, text, (x1, max(y1 - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    detections.append((label, conf_, x1, y1, x2, y2))

            # ── FPS overlay ────────────────────────────────
            now = time.time()
            fps = 1.0 / (now - prev_time + 1e-9)
            prev_time = now
            frame_count += 1

            cv2.putText(annotated,
                        f"FPS:{fps:.1f}  Obj:{len(detections)}",
                        (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2)

            # ── Log to CSV ─────────────────────────────────
            if log_writer and detections:
                ts = datetime.now().isoformat()
                for (lbl, cf, x1, y1, x2, y2) in detections:
                    log_writer.writerow([ts, f"{fps:.2f}", lbl, f"{cf:.4f}",
                                         x1, y1, x2, y2])

            # ── Display ────────────────────────────────────
            if not headless:
                cv2.imshow("RPi5 — Water Waste Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                # Print to terminal every 30 frames
                if frame_count % 30 == 0:
                    if detections:
                        classes = [d[0] for d in detections]
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                              f"FPS:{fps:.1f}  Detected: {', '.join(classes)}")
                    else:
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                              f"FPS:{fps:.1f}  No objects")

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")

    finally:
        camera.release()
        cv2.destroyAllWindows()
        if log_file:
            log_file.close()
            print(f"[INFO] Log saved: {log_path}")
        print(f"[INFO] Processed {frame_count} frames. Goodbye!")


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RPi5 Water Waste Detection — YOLOv11"
    )
    parser.add_argument("--weights",   default="best_ncnn_model",
                        help="Model path (.pt / .onnx / ncnn directory)")
    parser.add_argument("--conf",      type=float, default=0.45,
                        help="Confidence threshold")
    parser.add_argument("--imgsz",     type=int,   default=320,
                        help="Inference size (320=fast, 640=accurate)")
    parser.add_argument("--picamera",  action="store_true",
                        help="Use RPi Camera Module (picamera2)")
    parser.add_argument("--headless",  action="store_true",
                        help="Run without display")
    parser.add_argument("--log",       default=None,
                        help="Save detections to CSV file")
    parser.add_argument("--width",     type=int, default=640,
                        help="Camera capture width")
    parser.add_argument("--height",    type=int, default=480,
                        help="Camera capture height")
    args = parser.parse_args()

    run(
        weights      = args.weights,
        conf         = args.conf,
        imgsz        = args.imgsz,
        use_picamera = args.picamera,
        headless     = args.headless,
        log_path     = args.log,
        cam_width    = args.width,
        cam_height   = args.height,
    )
