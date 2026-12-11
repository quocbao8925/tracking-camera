#!/usr/bin/env python3
"""Thin CLI entrypoint for the modular `pipeline` Raspberry Pi 5 speaker tracking runtime."""

from __future__ import annotations

import os
import sys

# Bind GNU OpenMP worker pool for NCNN to Cores 2-3 BEFORE importing cv2/ncnn so libgomp inherits cleanly.
os.environ.setdefault("OMP_DYNAMIC", "FALSE")
os.environ.setdefault("OMP_PROC_BIND", "true")
os.environ.setdefault("GOMP_CPU_AFFINITY", "2 3")

if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")

from pipeline import (
    CameraCaptureThread,
    DetectorWorkerProcess,
    DetectorWorkerThread,
    LatestSlot,
    MjpegStream,
    Pca9685,
    SemanticSnapshot,
    SemanticWorkerThread,
    ServoPoseHistory,
    ServoThread,
    YoloNcnnFast,
    main,
    parse_args,
    parse_model_imgsz,
    pin_current_thread,
    read_cpu_temp_c,
    resolve_default_model,
    select_fovea_target,
)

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

if __name__ == "__main__":
    main()
