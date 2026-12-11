"""Picamera2 PiSP dual-stream DMA capture thread with live FOV switching and rpicam-vid fallback."""

from __future__ import annotations

import os
import shutil
import subprocess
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
        backend: str = "auto",
        fov_mode: str = "natural",
        pin_cores: bool = True,
        camera_index: int = 0,
        video_source: str | None = None,
        mirror: bool = False,
        camera_exposure: float | None = None,
    ) -> None:
        super().__init__(name="camera-capture", daemon=True)
        self.slot = slot
        self.width = int(width)
        self.height = int(height)
        self.lores_w, self.lores_h = int(lores_wh[0]), int(lores_wh[1])
        self.fps = int(fps)
        self.backend_pref = backend
        self.fov_mode = fov_mode
        self._fov_req = fov_mode
        self.pin_cores = pin_cores
        self.camera_index = int(camera_index)
        self.video_source = video_source
        self.mirror = bool(mirror)
        self.camera_exposure = camera_exposure
        self.active_backend = "init"
        self.error: Exception | None = None

    def run(self) -> None:
        pin_current_thread({0}, "camera-capture", self.pin_cores)
        if self.backend_pref == "opencv" or self.video_source:
            self._run_opencv()
            return
        if self.backend_pref in ("auto", "picamera2"):
            try:
                from libcamera import Transform, controls  # type: ignore[import-not-found]
                from picamera2 import Picamera2  # type: ignore[import-not-found]

                self._run_picamera2(Picamera2, Transform, controls)
                return
            except Exception as exc:
                if self.backend_pref == "picamera2":
                    self.error = exc
                    self.slot.close()
                    return
                if shutil.which("rpicam-vid"):
                    print(f"[Camera] Picamera2 unavailable ({exc}); falling back to rpicam-vid.", flush=True)
                    self._run_rpicam_vid()
                    return
                print(f"[Camera] Picamera2 & rpicam-vid unavailable ({exc}); using OpenCV backend.", flush=True)
                self._run_opencv()
                return
        self._run_rpicam_vid()

    def request_fov(self, mode: str) -> bool:
        """Ask the capture loop to reconfigure the sensor to 'natural' (~80°) or 'wide' (~120°) on the fly."""
        if mode not in ("natural", "wide"):
            return False
        if not self.active_backend.startswith("picamera2"):
            return False  # rpicam-vid fallback cannot be reconfigured live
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

    def _run_rpicam_vid(self) -> None:
        self.active_backend = f"rpicam-vid({self.width}x{self.height})"
        size = self.width * self.height * 3 // 2
        command = [
            "rpicam-vid", "--nopreview", "--timeout", "0", "--codec", "yuv420",
            "--denoise", "cdn_off", "--metering", "centre", "--flush",
            "--width", str(self.width), "--height", str(self.height),
            "--framerate", str(self.fps), "--output", "-",
        ]
        rpicam_mode = "natural" if (self.fov_mode == "natural" or self.fps > 56) else "wide"
        if rpicam_mode == "natural":
            command.extend(["--mode", "1536:864:10:P"])
        else:
            command.extend(["--mode", "2304:1296:10:P"])
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        buf = bytearray(size)
        view = memoryview(buf)
        seq = 0
        try:
            print(f"[Camera] Started {self.active_backend} @ {self.fps} FPS", flush=True)
            while not self.slot.stop.is_set():
                offset = 0
                while offset < size and not self.slot.stop.is_set():
                    n_read = proc.stdout.readinto(view[offset:])  # type: ignore[union-attr]
                    if not n_read:
                        raise RuntimeError("rpicam-vid stopped before producing a full frame")
                    offset += n_read
                if offset == size:
                    t_cap = time.monotonic() - 0.015
                    yuv = np.frombuffer(buf, dtype=np.uint8).reshape(self.height * 3 // 2, self.width)
                    main_bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                    seq += 1
                    self.slot.put((seq, t_cap, main_bgr, None, 80.0, rpicam_mode))
        except Exception as exc:
            if not self.slot.stop.is_set():
                self.error = exc
                self.slot.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _run_opencv(self) -> None:
        cap = None
        try:
            if self.video_source:
                cap = cv2.VideoCapture(str(self.video_source))
                src_label = f"opencv-file({self.video_source})"
            else:
                if os.name == "nt":
                    cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                    if not cap.isOpened():
                        cap.release()
                        cap = cv2.VideoCapture(self.camera_index)
                    src_label = f"opencv-dshow({self.camera_index})"
                else:
                    cap = cv2.VideoCapture(self.camera_index)
                    src_label = f"opencv-v4l2({self.camera_index})"
                # Set MJPG FOURCC BEFORE width/height/fps so DirectShow/UVC honors 30/60 FPS HD streams!
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
                cap.set(cv2.CAP_PROP_FPS, float(self.fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            lowlight_lut_enabled = False
            cur_exp = -6.0
            lut_table: np.ndarray | None = None
            if not self.video_source and os.name == "nt":
                # Keep hardware UVC GAIN=0 so sensor ISP never washes out color saturation
                cap.set(cv2.CAP_PROP_GAIN, 0.0)
                if self.camera_exposure is not None:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                    cap.set(cv2.CAP_PROP_EXPOSURE, float(self.camera_exposure))
                elif self.fps >= 25:
                    # Fast base shutter (-6.0) avoids DSHOW 19 FPS stall; adapts to both bright & dim rooms
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                    cap.set(cv2.CAP_PROP_EXPOSURE, cur_exp)
                    lowlight_lut_enabled = True

            if cap is None or not cap.isOpened():
                raise RuntimeError(f"Unable to open OpenCV video source ({self.video_source or self.camera_index})")

            act_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))) or self.width
            act_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) or self.height
            act_fps = float(cap.get(cv2.CAP_PROP_FPS) or self.fps)
            self.active_backend = f"{src_label}:{act_w}x{act_h}@{act_fps:.0f}->lores:{self.lores_w}x{self.lores_h}"
            print(f"[Camera] Started {self.active_backend} (mirror={int(self.mirror)})", flush=True)

            seq = 0
            file_frame_dt = (1.0 / max(1.0, float(self.fps))) if self.video_source else 0.0
            next_file_t = time.monotonic()
            x_ramp = np.arange(256, dtype=np.float32)
            while not self.slot.stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self.video_source:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    raise RuntimeError("OpenCV camera failed to read frame")

                if self.mirror:
                    frame = cv2.flip(frame, 1)
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    main_bgr = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                elif not frame.flags["C_CONTIGUOUS"]:
                    main_bgr = np.ascontiguousarray(frame)
                else:
                    main_bgr = frame

                if lowlight_lut_enabled:
                    if seq % 15 == 1:
                        raw_luma = float(main_bgr[::16, ::16, 1].mean())
                        if raw_luma > 185.0 and cur_exp > -9.0:
                            cur_exp = max(-9.0, cur_exp - 1.0)
                            cap.set(cv2.CAP_PROP_EXPOSURE, cur_exp)
                            lut_table = None
                        elif raw_luma >= 72.0:
                            lut_table = None
                            if raw_luma < 120.0 and cur_exp < -6.0:
                                cur_exp = min(-6.0, cur_exp + 1.0)
                                cap.set(cv2.CAP_PROP_EXPOSURE, cur_exp)
                        elif raw_luma < 68.0:
                            gain_mul = min(2.15, max(1.15, 82.0 / max(28.0, raw_luma)))
                            lut_table = np.clip((x_ramp - 14.0) * gain_mul + 8.0, 0.0, 255.0).astype(np.uint8)
                    if lut_table is not None:
                        main_bgr = cv2.LUT(main_bgr, lut_table)

                lores_bgr = cv2.resize(main_bgr, (self.lores_w, self.lores_h), interpolation=cv2.INTER_LINEAR)
                seq += 1
                self.slot.put((seq, time.monotonic() - 0.012, main_bgr, lores_bgr, 80.0, self.fov_mode))

                if file_frame_dt > 0.0:
                    next_file_t += file_frame_dt
                    rem = next_file_t - time.monotonic()
                    if rem > 0.0:
                        time.sleep(min(0.05, rem))
        except Exception as exc:
            if not self.slot.stop.is_set():
                self.error = exc
                self.slot.close()
        finally:
            if cap is not None:
                cap.release()
