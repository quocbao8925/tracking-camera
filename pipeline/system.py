"""Core thread affinity, sysfs thermal telemetry, model metadata parsing, and mailbox helpers."""

from __future__ import annotations

import os
import threading
from pathlib import Path


def pin_current_thread(cores: set[int], name: str, enabled: bool = True) -> None:
    """Pin the calling Linux native thread (TID) to specific Cortex-A76 CPU cores."""
    if not enabled or not hasattr(os, "sched_setaffinity"):
        return
    try:
        tid = threading.get_native_id()
        os.sched_setaffinity(tid, cores)
        print(f"[Affinity] Thread '{name}' (TID {tid}) pinned to cores {sorted(cores)}", flush=True)
    except OSError as exc:
        print(f"[Affinity] Warning: could not pin '{name}' to {sorted(cores)}: {exc}", flush=True)


def read_cpu_temp_c() -> float:
    temp_path = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        if temp_path.exists():
            return int(temp_path.read_text(encoding="utf-8").strip()) / 1000.0
    except OSError:
        pass
    return 0.0


def parse_model_imgsz(model_dir: Path, default_hw: tuple[int, int] = (320, 576)) -> tuple[int, int]:
    """Read (input_h, input_w) from Ultralytics metadata.yaml without requiring PyYAML."""
    meta = model_dir / "metadata.yaml"
    if not meta.is_file():
        return default_hw
    try:
        lines = meta.read_text(encoding="utf-8").splitlines()
        dims: list[int] = []
        in_imgsz = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("imgsz:"):
                in_imgsz = True
                inline = stripped.split(":", 1)[1].strip().strip("[]")
                if inline:
                    dims = [int(x.strip()) for x in inline.split(",") if x.strip().isdigit()]
                    break
                continue
            if in_imgsz:
                if stripped.startswith("-"):
                    val = stripped.lstrip("-").strip()
                    if val.isdigit():
                        dims.append(int(val))
                else:
                    break
        if len(dims) == 1:
            return dims[0], dims[0]
        if len(dims) >= 2:
            return dims[0], dims[1]
    except Exception:
        pass
    return default_hw


class LatestSlot:
    """Low-contention single-item mailbox that always overwrites stale items."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._item = None
        self._seq = 0
        self.stop = threading.Event()

    def put(self, item) -> None:
        with self._cond:
            self._item = item
            self._seq += 1
            self._cond.notify_all()

    def get(self, last_seq: int, timeout: float = 0.5):
        with self._cond:
            ok = self._cond.wait_for(
                lambda: self.stop.is_set() or (self._seq != last_seq and self._item is not None),
                timeout=timeout,
            )
            if not ok or self.stop.is_set() or self._item is None:
                return last_seq, None
            return self._seq, self._item

    def close(self) -> None:
        self.stop.set()
        with self._cond:
            self._cond.notify_all()
