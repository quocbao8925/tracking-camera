"""Picamera2 PiSP dual-stream DMA capture thread with live FOV switching (Raspberry Pi 5)."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .system import LatestSlot, pin_current_thread


class CameraCaptureThread(threading.Thread):
    """Hardware PiSP dual-stream DMA (`main` 1280x720 HD + `lores`) with Natural 78.9° or Wide 102° sensor mode."""

    def __init__(
        self,
        slot: LatestSlot,
        width: int,
        height: int,
        lores_wh: tuple[int, int],
        fps: int,
        fov_mode: str = "natural",
        pin_cores: bool = True,
    ) -> None:
        super().__init__(name="camera-capture", daemon=True)
        self.slot = slot
        self.width = int(width)
        self.height = int(height)
        self.lores_w, self.lores_h = int(lores_wh[0]), int(lores_wh[1])
        self.fps = int(fps)
        self.fov_mode = fov_mode
        self._fov_req = fov_mode
        self.pin_cores = pin_cores
        self.active_backend = "init"
        self.error: Exception | None = None

    def run(self) -> None:
        pin_current_thread({0}, "camera-capture", self.pin_cores)
        try:
            from libcamera import Transform, controls  # type: ignore[import-not-found]
            from picamera2 import Picamera2  # type: ignore[import-not-found]

            self._run_picamera2(Picamera2, Transform, controls)
        except Exception as exc:
            if not self.slot.stop.is_set():
                self.error = exc
                self.slot.close()

    def request_fov(self, mode: str) -> bool:
        """Ask the capture loop to reconfigure the sensor to 'natural' (~80°) or 'wide' (~120°) on the fly."""
        if mode not in ("natural", "wide"):
            return False
        if not self.active_backend.startswith("picamera2"):
            return False
        if mode == "wide" and self.fps > 56:
            return False  # 2304x1296 mode is limited to ~56 FPS
        self._fov_req = mode
        return True

    def _run_picamera2(self, Picamera2, Transform, controls) -> None:
        picam2 = Picamera2()
        self._fov_req = self.fov_mode
        seq = 0
        try:
            while not self.slot.stop.is_set():
                self.fov_mode = self._fov_req
                seq = self._picamera2_session(picam2, Transform, controls, seq)
                try:
                    picam2.stop()
                except Exception:
                    pass
        except Exception as exc:
            if not self.slot.stop.is_set():
                self.error = exc
                self.slot.close()
        finally:
            try:
                picam2.stop()
            except Exception:
                pass
            try:
                picam2.close()
            except Exception:
                pass

    def _picamera2_session(self, picam2, Transform, controls, seq: int) -> int:
        """Configure + stream one sensor mode until stop or until a different FOV mode is requested."""
        # 1536x864 native IMX708 center-crop mode gives 78.9° x 49.7° natural rectilinear FOV:
        # eliminates 120° fisheye/edge distortion (matching COCO training domain) & boosts far pixel area 2.31x!
        use_natural_crop = (self.fov_mode == "natural") or (self.fps > 56)
        sensor_size = (1536, 864) if use_natural_crop else (2304, 1296)
        cur_mode = "natural" if use_natural_crop else "wide"
        ctrl = {
            "FrameRate": float(self.fps),
            "AfMode": controls.AfModeEnum.Continuous,
        }
        if hasattr(controls, "AfSpeedEnum"):
            ctrl["AfSpeed"] = controls.AfSpeedEnum.Fast
        if hasattr(controls, "AfRangeEnum"):
            ctrl["AfRange"] = controls.AfRangeEnum.Normal
        # CentreWeighted metering protects speaker faces from ceiling/projector backlight underexposure
        if hasattr(controls, "AeMeteringModeEnum"):
            ctrl["AeMeteringMode"] = controls.AeMeteringModeEnum.CentreWeighted
        avail_ctrls = getattr(picam2, "camera_controls", {}) or {}
        if "Sharpness" in avail_ctrls or hasattr(controls, "Sharpness"):
            ctrl["Sharpness"] = 1.5
        if (
            ("NoiseReductionMode" in avail_ctrls)
            and hasattr(controls, "draft")
            and hasattr(controls.draft, "NoiseReductionModeEnum")
        ):
            ctrl["NoiseReductionMode"] = controls.draft.NoiseReductionModeEnum.Minimal

        lores_fmt = "RGB888"
        try:
            cfg = picam2.create_video_configuration(
                sensor={"output_size": sensor_size, "bit_depth": 10},
                main={"size": (self.width, self.height), "format": "RGB888"},
                lores={"size": (self.lores_w, self.lores_h), "format": lores_fmt},
                transform=Transform(),
                controls=ctrl,
                buffer_count=4,
            )
            picam2.configure(cfg)
        except Exception:
            lores_fmt = "YUV420"
            cfg = picam2.create_video_configuration(
                sensor={"output_size": sensor_size, "bit_depth": 10},
                main={"size": (self.width, self.height), "format": "RGB888"},
                lores={"size": (self.lores_w, self.lores_h), "format": lores_fmt},
                transform=Transform(),
                controls=ctrl,
                buffer_count=4,
            )
            picam2.configure(cfg)

        actual_lores = picam2.camera_configuration()["lores"]["size"]
        lw, lh = int(actual_lores[0]), int(actual_lores[1])
        picam2.start()
        self.active_backend = f"picamera2-pisp({sensor_size[0]}x{sensor_size[1]}->main:{self.width}x{self.height}+lores:{lw}x{lh})"
        print(f"[Camera] Started {self.active_backend} @ {self.fps} FPS ({cur_mode} FOV)", flush=True)

        sensor_to_mono_offset: float | None = None
        while not self.slot.stop.is_set():
            if self._fov_req != self.fov_mode:
                print(f"[Camera] Switching FOV {self.fov_mode} -> {self._fov_req}", flush=True)
                return seq
            with picam2.captured_request() as req:
                now_mono = time.monotonic()
                meta = req.get_metadata()
                sensor_ns = meta.get("SensorTimestamp")
                exp_us = float(meta.get("ExposureTime", 15000.0))
                lux = float(meta.get("Lux", 80.0))
                if sensor_ns is not None:
                    cur_sensor_ns = int(sensor_ns)

                    t_cap = None
                    if hasattr(time, "CLOCK_BOOTTIME"):
                        readout_s = (time.clock_gettime_ns(time.CLOCK_BOOTTIME) - cur_sensor_ns) * 1e-9
                        if -0.005 <= readout_s <= 0.50:
                            t_cap = now_mono - max(0.0, readout_s) - 0.5 * exp_us * 1e-6
                    if t_cap is None:
                        sensor_s = cur_sensor_ns * 1e-9
                        if sensor_to_mono_offset is None:
                            sensor_to_mono_offset = now_mono - sensor_s
                        t_cap = sensor_s + sensor_to_mono_offset - 0.5 * exp_us * 1e-6
                else:
                    t_cap = now_mono - 0.012

                main_arr = req.make_array("main")
                lores_arr = req.make_array("lores")

            if (
                main_arr.shape[0] == self.height
                and main_arr.shape[1] == self.width
                and main_arr.shape[2] == 3
                and main_arr.flags["C_CONTIGUOUS"]
            ):
                main_bgr = main_arr
            else:
                main_bgr = np.ascontiguousarray(main_arr[: self.height, : self.width, :3])
            if lores_fmt == "RGB888":
                if (
                    lores_arr.shape[0] == lh
                    and lores_arr.shape[1] == lw
                    and lores_arr.shape[2] == 3
                    and lores_arr.flags["C_CONTIGUOUS"]
                ):
                    lores_bgr = lores_arr
                else:
                    lores_bgr = np.ascontiguousarray(lores_arr[:lh, :lw, :3])
            else:
                lores_bgr = cv2.cvtColor(lores_arr[:, :lw], cv2.COLOR_YUV2BGR_I420)

            seq += 1
            self.slot.put((seq, t_cap, main_bgr, lores_bgr, lux, cur_mode))
        return seq
