"""CLI argument parser and model directory resolution for the RPi5 tracking runtime."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACKER_DIR = ROOT / "tracker"

APP_DOC = (
    "High-FPS Multi-Core YOLO26 Occlusion-Aware + Natural 79° FOV + Silent Pan-Tilt PID (RPi5)."
)


def resolve_default_model() -> str:
    """Use occlusion-aware 16:9 `model_occ_320x576` (P=0.889, 576x320, async @ 56 FPS) by default."""
    for candidate in ("model_occ_320x576", "model_occ_256x416", "model_occ_192x320", "model_192x320", "model", "model_320x320"):
        p = ROOT / candidate
        if (p / "model.ncnn.param").is_file() and (p / "model.ncnn.bin").is_file():
            return str(p)
    return str(ROOT / "model")


def parse_args():
    default_ncnn_threads = 2
    default_sem_threads = 2 if (os.cpu_count() or 4) > 4 else 1

    p = argparse.ArgumentParser(description=APP_DOC)
    p.add_argument("--model", default=resolve_default_model(), help="NCNN model directory (default: model_occ_320x576)")
    p.add_argument("--camera-backend", choices=("auto", "picamera2", "rpicam", "opencv"), default="auto")
    p.add_argument("--camera-index", type=int, default=0, help="OpenCV camera device index for local webcam testing")
    p.add_argument("--video-source", default=None, help="Optional video file path for offline OpenCV testing")
    p.add_argument("--camera-exposure", type=float, default=None, help="Optional manual OpenCV exposure (Windows defaults to -6 + gain for full 30 FPS)")
    p.add_argument("--mirror", action="store_true", help="Horizontally flip camera frames (mirror mode for local webcam)")
    p.add_argument(
        "--fov-mode",
        choices=("natural", "wide"),
        default="natural",
        help="Sensor FOV mode: 'natural' (1536x864, 78.9°x49.7° matches COCO & boosts far pixels 2.3x) or 'wide' (2304x1296, 102°x67°)",
    )
    p.add_argument("--width", type=int, default=1280, help="Camera main HD capture width (enables lossless auto-zoom)")
    p.add_argument("--height", type=int, default=720, help="Camera main HD capture height")
    p.add_argument("--stream-width", type=int, default=640, help="Output MJPEG stream width")
    p.add_argument("--stream-height", type=int, default=360, help="Output MJPEG stream height")
    p.add_argument("--fps", type=int, default=56, help="Target camera & tracking FPS (default: 56 preserves live Wide FOV 120 deg switch)")
    p.add_argument("--frame-skip", type=int, default=1, help="Base YOLO interval k (default: 1 continuous with GIL-free process); FastTracker predicts on every frame")
    p.add_argument("--no-adaptive-skip", action="store_false", dest="adaptive_skip", help="Disable smart k=1..3 pacing")
    p.add_argument(
        "--framing-mode",
        choices=("group", "speaker"),
        default="group",
        help="Connect all tracked head anchors to frame max people (default: group) or lock single speaker",
    )
    p.add_argument("--no-auto-zoom", action="store_false", dest="auto_zoom", help="Disable smart lossless 720p digital zoom")
    p.add_argument("--max-zoom", type=float, default=1.45, help="Gentle lossless digital zoom factor on stream (default: 1.45x)")
    p.add_argument("--hide-boxes", action="store_false", dest="show_boxes", help="Hide bounding boxes & HUD overlays on stream")
    p.add_argument("--enable-fovea", action="store_true", dest="enable_fovea", help="Force 720p Fovea + SAHI scan ON (default: OFF in GROUP Turbo mode; auto-ON in SPEAKER mode when det <= 20ms)")
    p.add_argument("--no-fovea", action="store_false", dest="enable_fovea", help="Disable 720p Fovea + SAHI scan")
    p.set_defaults(enable_fovea=None)
    p.add_argument("--no-clahe", action="store_false", dest="enable_clahe", help="Disable automatic dim/backlight CLAHE")
    p.add_argument("--conf", type=float, default=0.18, help="Low detector collection floor for Stage-2 continuation of confirmed tracks")
    p.add_argument("--det-thresh", type=float, default=0.35, help="High-confidence threshold to reject non-person objects")
    p.add_argument("--nms-iou", type=float, default=0.60)
    p.add_argument("--ncnn-threads", type=int, default=default_ncnn_threads, help="NCNN inference threads (2 on RPi5, 4 on desktop)")
    p.add_argument("--in-process-detector", action="store_true", dest="in_process_detector", help="Run NCNN in-process thread instead of GIL-free child process")
    p.set_defaults(in_process_detector=(os.name == "nt"))
    p.add_argument("--enable-semantic", action="store_true", dest="enable_semantic", help="Enable MediaPipe Gesture (3.0s Lock/Unlock + 2.0s Peace-Sign Capture) + Lazy Hybrid Face/OSNet Re-ID")
    p.add_argument("--no-semantic", action="store_false", dest="enable_semantic", help="Disable MediaPipe Gesture + Re-ID worker")
    p.set_defaults(enable_semantic=(ROOT / "models_semantic").is_dir())
    p.add_argument("--semantic-dir", default=str(ROOT / "models_semantic"), help="Directory containing MediaPipe, YuNet, SFace, and OSNet ONNX models")
    p.add_argument("--gesture-hold-sec", type=float, default=3.0, help="Seconds a hand gesture must be held steadily before triggering Lock/Unlock (default: 3.0s)")
    p.add_argument("--capture-hold-sec", type=float, default=2.0, help="Seconds a Peace-Sign (2 fingers) gesture must be held to capture a photo (default: 2.0s)")
    p.add_argument("--gesture-grace-sec", type=float, default=1.0, help="Pause buffer seconds before resetting an interrupted gesture hold (default: 1.0s)")
    p.add_argument("--gesture-cooldown-sec", type=float, default=2.5, help="Cooldown seconds after a gesture triggers (default: 2.5s)")
    p.add_argument("--group-hand-hz", type=float, default=3.0, help="Idle gesture wakeup scan rate in GROUP mode (Hz, default: 3.0; bursts to 13 Hz when a hand appears)")
    p.add_argument("--semantic-threads", type=int, default=default_sem_threads, help="ONNXRuntime intra-op threads for MediaPipe + OSNet")
    p.add_argument("--no-pin-cores", action="store_false", dest="pin_cores", help="Disable per-thread CPU core affinity")
    p.add_argument("--show", action="store_true", help="Display annotated preview on the Pi desktop")
    p.add_argument("--stream", action="store_true", help="Serve live annotated MJPEG + telemetry web UI")
    p.add_argument("--stream-host", default="0.0.0.0")
    p.add_argument("--stream-port", type=int, default=(8090 if os.name == "nt" else 8080), help="HTTP stream port (8080 on RPi5, 8090 on Windows)")
    p.add_argument("--open-browser", action="store_true", dest="open_browser", help="Auto-open live stream URL in browser when --stream starts (default: ON on Windows, OFF on Linux/Pi)")
    p.add_argument("--no-open-browser", action="store_false", dest="open_browser", help="Disable auto-opening browser when --stream starts")
    p.set_defaults(open_browser=(os.name == "nt"))
    p.add_argument("--stream-fps", type=float, default=24, help="Maximum annotated JPEG stream FPS")
    p.add_argument("--stream-quality", type=int, default=70)
    p.add_argument("--capture-dir", default=str(ROOT / "captures"), help="Directory to save debug captures (_hud.jpg, _raw.jpg, .json)")
    p.add_argument("--enable-servo", action="store_true", help="Drive PCA9685 Pan-Tilt HAT")
    p.add_argument("--i2c-bus", type=int, default=1)
    p.add_argument("--i2c-address", type=lambda s: int(s, 0), default=0x40)
    p.add_argument("--pan-channel", type=int, default=0)
    p.add_argument("--tilt-channel", type=int, default=1)
    p.add_argument("--pan-center", type=float, default=90.0)
    p.add_argument("--tilt-center", type=float, default=93.0)
    p.add_argument("--pan-min", type=float, default=25.0)
    p.add_argument("--pan-max", type=float, default=155.0)
    p.add_argument("--tilt-min", type=float, default=35.0)
    p.add_argument("--tilt-max", type=float, default=125.0)
    p.add_argument("--pan-sign", type=float, default=-1.0)
    p.add_argument("--tilt-sign", type=float, default=1.0)
    p.add_argument("--pulse-min-us", type=int, default=700)
    p.add_argument("--pulse-max-us", type=int, default=2300)
    p.add_argument("--hfov", type=float, default=None, help="Override horizontal FOV deg (auto: 78.9 natural / 102.0 wide)")
    p.add_argument("--vfov", type=float, default=None, help="Override vertical FOV deg (auto: 49.7 natural / 67.0 wide)")
    p.add_argument("--kp", type=float, default=2.30, help="SIMC delay-safe IBVS proportional velocity gain (s^-1)")
    p.add_argument("--ki", type=float, default=0.17, help="Conditional integral gain (s^-2)")
    p.add_argument("--kd", type=float, default=0.07, help="Optical error derivative damping gain")
    p.add_argument("--integral-limit", type=float, default=2.5)
    p.add_argument("--servo-hz", type=float, default=50.0)
    p.add_argument("--servo-max-rate", type=float, default=82.0, help="Max pan/tilt speed in deg/s (supports >4-6 m/s motion)")
    p.add_argument("--servo-max-accel", type=float, default=210.0, help="S-curve acceleration limit in deg/s^2")
    p.add_argument("--servo-deadband", type=float, default=4.8, help="Outer comfort-zone wake threshold in degrees")
    p.add_argument("--deadband-enter", type=float, default=1.3, help="Inner convergence settle threshold in degrees")
    p.add_argument("--euro-min-cutoff", type=float, default=1.1)
    p.add_argument("--euro-beta", type=float, default=0.12)
    p.add_argument("--relax-on-rest", action="store_true", dest="relax_on_rest", help="Auto-cut PCA9685 PWM when settled to silence servo buzz (default: ON)")
    p.add_argument("--no-relax-on-rest", action="store_false", dest="relax_on_rest", help="Keep 50 Hz servo PWM energized continuously while resting")
    p.set_defaults(relax_on_rest=True)
    p.add_argument("--relax-after", type=float, default=0.35, help="Seconds after axis settles before cutting PCA9685 PWM (default: 0.35s)")
    p.add_argument("--error-filter-alpha", type=float, default=0.20, help=argparse.SUPPRESS)
    p.add_argument("--jump-threshold", type=float, default=55.0, help=argparse.SUPPRESS)
    p.add_argument("--jump-confirm-frames", type=int, default=3, help=argparse.SUPPRESS)
    p.add_argument("--return-home-after", type=float, default=10.0)
    p.add_argument("--max-seconds", type=float, default=0.0)
    return p.parse_args()
