"""Modular Raspberry Pi 5 active speaker tracking pipeline package."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Bind GNU OpenMP worker pool for NCNN to Cores 2-3 BEFORE importing cv2/ncnn so libgomp inherits cleanly.
os.environ.setdefault("OMP_DYNAMIC", "FALSE")
os.environ.setdefault("OMP_PROC_BIND", "true")
os.environ.setdefault("GOMP_CPU_AFFINITY", "2 3")

if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")

ROOT = Path(__file__).resolve().parent.parent
TRACKER_DIR = ROOT / "tracker"
if str(TRACKER_DIR) not in sys.path:
    sys.path.insert(0, str(TRACKER_DIR))

from stabilizer_pid import ServoPoseHistory

from .app import main
from .camera import CameraCaptureThread
from .config import parse_args, resolve_default_model
from .detector import DetectorWorkerProcess, DetectorWorkerThread, YoloNcnnFast, select_fovea_target
from .semantic import SemanticSnapshot, SemanticWorkerThread
from .servo import Pca9685, ServoThread
from .stream import MjpegStream
from .system import LatestSlot, parse_model_imgsz, pin_current_thread, read_cpu_temp_c

__all__ = [
    "CameraCaptureThread",
    "DetectorWorkerProcess",
    "DetectorWorkerThread",
    "LatestSlot",
    "MjpegStream",
    "Pca9685",
    "SemanticSnapshot",
    "SemanticWorkerThread",
    "ServoPoseHistory",
    "ServoThread",
    "YoloNcnnFast",
    "main",
    "parse_args",
    "parse_model_imgsz",
    "pin_current_thread",
    "read_cpu_temp_c",
    "resolve_default_model",
    "select_fovea_target",
]
