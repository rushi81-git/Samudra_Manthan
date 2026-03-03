"""
============================================================
 Water Surface Waste Detection — Real-Time Inference
 Works with: Laptop webcam · USB camera · Video file · RTSP
 Model: YOLOv11 (.pt / .onnx / ncnn)
============================================================

Usage examples:
  # Laptop webcam (default):
  python detect.py --weights best.pt --source 0

  # External USB camera:
  python detect.py --weights best.pt --source 1

  # Video file:
  python detect.py --weights best.pt --source video.mp4 --save

  # IP / RTSP camera:
  python detect.py --weights best.pt --source "rtsp://192.168.1.100/stream"

  # Use ONNX model (faster on CPU):
  python detect.py --weights best.onnx --source 0

  # Lower confidence for more detections:
  python detect.py --weights best.pt --source 0 --conf 0.35

Keyboard shortcuts during detection:
  q         — Quit
  s         — Save screenshot
  p         — Pause / Resume
  +/-       — Increase / Decrease confidence threshold
"""

import cv2
import time
import argparse
from pathlib import Path
from ultralytics import YOLO


# ── Class colors (BGR format) ─────────────────────────────────
CLASS_COLORS = {
    0: (0,   165, 255),   # plastic_bottle — orange
    1: (0,   255, 255),   # plastic_bag    — yellow
    2: (255, 255,   0),   # foam           — cyan
    3: (0,   200,   0),   # organic_waste  — green
    4: (255,   0, 180),   # oil_spill      — pink/purple
    5: (0,     0, 255),   # mixed_waste    — red
}
DEFAULT_COLOR = (200, 200, 200)


# ── Drawing ───────────────────────────────────────────────────

def draw_detections(frame, results, names, conf_threshold):
    """Draw bounding boxes and labels on frame."""
    total = 0
    class_counts = {}

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id  = int(box.cls[0])
            label   = names.get(cls_id, f"class_{cls_id}")
            color   = CLASS_COLORS.get(cls_id, DEFAULT_COLOR)

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            text = f"{label}  {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame,
                          (x1, y1 - th - baseline - 6),
                          (x1 + tw + 4, y1),
                          color, -1)
            cv2.putText(frame, text,
                        (x1 + 2, y1 - baseline - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            class_counts[label] = class_counts.get(label, 0) + 1
            total += 1

    return frame, total, class_counts


def draw_overlay(frame, fps, total, conf_threshold, paused):
    """Draw info overlay (FPS, object count, conf)."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    status = "PAUSED" if paused else f"FPS: {fps:5.1f}"
    cv2.putText(frame, status,
                (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (0, 255, 0) if not paused else (0, 100, 255), 2)

    cv2.putText(frame, f"Objects: {total}",
                (170, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (255, 255, 255), 2)

    cv2.putText(frame, f"Conf: {conf_threshold:.2f}  [+/-]",
                (w - 240, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (180, 180, 180), 1)

    cv2.putText(frame, "Q=Quit  S=Screenshot  P=Pause",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (150, 150, 150), 1)
    return frame


# ── Main detection loop ───────────────────────────────────────

def run_detection(
    weights       : str   = "best.pt",
    source        : str   = "0",
    conf          : float = 0.45,
    iou           : float = 0.50,
    imgsz         : int   = 640,
    save_video    : bool  = False,
    output_path   : str   = "output_detection.mp4",
    show_display  : bool  = True,
):
    print(f"[INFO] Loading model : {weights}")
    model = YOLO(weights)
    names = model.names
    print(f"[INFO] Classes       : {list(names.values())}")

    # Open source
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    # Camera settings for better quality
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[INFO] Resolution    : {width}x{height} @ {fps_in:.0f}fps")

    writer = None
    if save_video:
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps_in, (width, height)
        )
        print(f"[INFO] Saving video  : {output_path}")

    # State
    conf_threshold  = conf
    paused          = False
    prev_time       = time.time()
    session_total   = {}
    screenshot_idx  = 0

    print("\n[RUNNING] Detection active. Press 'q' to quit.\n")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of stream.")
                break

            # Inference
            results = model(
                frame, conf=conf_threshold, iou=iou,
                imgsz=imgsz, verbose=False
            )

            frame, total, counts = draw_detections(
                frame, results, names, conf_threshold)

            # Update session totals
            for cls, cnt in counts.items():
                session_total[cls] = session_total.get(cls, 0) + cnt

            # FPS
            now  = time.time()
            fps  = 1.0 / (now - prev_time + 1e-9)
            prev_time = now

            frame = draw_overlay(frame, fps, total, conf_threshold, paused)

            if writer:
                writer.write(frame)

        if show_display:
            cv2.imshow("Water Surface Waste Detection — YOLOv11", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            screenshot_idx += 1
            fname = f"screenshot_{screenshot_idx:03d}.jpg"
            cv2.imwrite(fname, frame)
            print(f"[SCREENSHOT] Saved: {fname}")
        elif key == ord("p"):
            paused = not paused
            print(f"[INFO] {'Paused' if paused else 'Resumed'}")
        elif key == ord("+") or key == ord("="):
            conf_threshold = min(0.95, conf_threshold + 0.05)
            print(f"[CONF] {conf_threshold:.2f}")
        elif key == ord("-"):
            conf_threshold = max(0.05, conf_threshold - 0.05)
            print(f"[CONF] {conf_threshold:.2f}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Session summary
    if session_total:
        print("\n[SESSION SUMMARY]")
        for cls, count in sorted(session_total.items(), key=lambda x: -x[1]):
            print(f"  {cls:20s}: {count:6d} detections")
    print("\n[DONE] Detection ended.")


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Real-Time Water Waste Detection — YOLOv11"
    )
    parser.add_argument("--weights", default="best.pt",
                        help="Path to model (.pt / .onnx / ncnn dir)")
    parser.add_argument("--source",  default="0",
                        help="0=webcam, 1=USB cam, path/to/video, rtsp://...")
    parser.add_argument("--conf",    type=float, default=0.45,
                        help="Confidence threshold (0.0–1.0)")
    parser.add_argument("--iou",     type=float, default=0.50,
                        help="NMS IOU threshold")
    parser.add_argument("--imgsz",   type=int,   default=640,
                        help="Inference image size")
    parser.add_argument("--save",    action="store_true",
                        help="Save output video")
    parser.add_argument("--output",  default="output_detection.mp4")
    parser.add_argument("--no-display", action="store_true",
                        help="Run without GUI (headless)")
    args = parser.parse_args()

    run_detection(
        weights      = args.weights,
        source       = args.source,
        conf         = args.conf,
        iou          = args.iou,
        imgsz        = args.imgsz,
        save_video   = args.save,
        output_path  = args.output,
        show_display = not args.no_display,
    )
