"""NCNN FP16 SIMD detector and GIL-free Cores {2, 3} SharedMemory worker process."""

from __future__ import annotations

import multiprocessing
import os
import signal
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path

import cv2
import ncnn
import numpy as np

from .system import parse_model_imgsz, pin_current_thread


class YoloNcnnFast:
    """ARMv8.2 FP16 SIMD NCNN detector with adaptive low-light/backlight CLAHE & ROI offset mapping."""

    def __init__(
        self,
        model_dir: str | Path,
        threads: int = 2,
        conf: float = 0.16,
        nms_iou: float = 0.60,
        enable_clahe: bool = True,
    ):
        model_path = Path(model_dir)
        self.in_h, self.in_w = parse_model_imgsz(model_path, default_hw=(320, 576))
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.lightmode = True
        self.net.opt.num_threads = int(threads)
        self.net.opt.use_fp16_packed = True
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_arithmetic = True
        if self.net.load_param(str(model_path / "model.ncnn.param")) != 0:
            raise RuntimeError(f"Cannot load NCNN param: {model_path}")
        if self.net.load_model(str(model_path / "model.ncnn.bin")) != 0:
            raise RuntimeError(f"Cannot load NCNN weights: {model_path}")
        self.conf = float(conf)
        self.nms_iou = float(nms_iou)
        self.enable_clahe = bool(enable_clahe)
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 4))
        self._norm_vals = [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0]
        self.clahe_active = False

    def maybe_enhance_lighting(self, img_bgr: np.ndarray, lux: float = 80.0) -> np.ndarray:
        """Apply fast luminance CLAHE when image is actually dark (<72 luma), very dim (<8 lux), or strongly backlit."""
        if not self.enable_clahe:
            self.clahe_active = False
            return img_bgr
        sample_g = img_bgr[::8, ::8, 1]
        mean_luma = float(np.mean(sample_g))
        bright_ratio = float(np.mean(sample_g > 235))
        dark_ratio = float(np.mean(sample_g < 45))
        needs_clahe = (lux < 8.0) or (mean_luma < 72.0) or (bright_ratio > 0.14 and dark_ratio > 0.25)
        self.clahe_active = needs_clahe
        if not needs_clahe:
            return img_bgr
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = self._clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def detect(
        self,
        src_bgr: np.ndarray,
        out_w: int,
        out_h: int,
        lux: float = 80.0,
    ) -> list[tuple[list[float], float]]:
        """Run NCNN detection on `src_bgr`, mapping boxes to `(out_w, out_h)`."""
        proc_bgr = self.maybe_enhance_lighting(src_bgr, lux=lux)
        sh, sw = proc_bgr.shape[:2]
        scale = min(self.in_w / sw, self.in_h / sh)
        nw, nh = int(round(sw * scale)), int(round(sh * scale))
        dw, dh = self.in_w - nw, self.in_h - nh
        left, top = dw // 2, dh // 2
        right, bottom = dw - left, dh - top

        if nw == sw and nh == sh:
            mat_in = ncnn.Mat.from_pixels(proc_bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, sw, sh)
        else:
            mat_in = ncnn.Mat.from_pixels_resize(proc_bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, sw, sh, nw, nh)

        if top or bottom or left or right:
            mat_pad = ncnn.Mat()
            ncnn.copy_make_border(
                mat_in, mat_pad, top, bottom, left, right, ncnn.BorderType.BORDER_CONSTANT, 114.0
            )
        else:
            mat_pad = mat_in
        mat_pad.substract_mean_normalize([], self._norm_vals)

        with self.net.create_extractor() as ex:
            if ex.input("in0", mat_pad) != 0:
                raise RuntimeError("NCNN input rejected")
            code, output = ex.extract("out0")
            if code != 0:
                raise RuntimeError("NCNN output extraction failed")

        pred = np.asarray(output, dtype=np.float32)
        if pred.ndim != 2 or pred.shape[0] != 5:
            raise RuntimeError(f"Expected YOLO26 output [5, N], got {pred.shape}")

        scores = pred[4]
        mask = scores >= self.conf
        if not np.any(mask):
            return []

        sub = pred[:, mask]
        cx, cy, bw, bh, sc = sub[0], sub[1], sub[2], sub[3], sub[4]
        sx = float(out_w) / float(nw)
        sy = float(out_h) / float(nh)

        x1 = np.clip((cx - 0.5 * bw - left) * sx, 0.0, float(out_w))
        y1 = np.clip((cy - 0.5 * bh - top) * sy, 0.0, float(out_h))
        x2 = np.clip((cx + 0.5 * bw - left) * sx, 0.0, float(out_w))
        y2 = np.clip((cy + 0.5 * bh - top) * sy, 0.0, float(out_h))
        vw = x2 - x1
        vh = y2 - y1
        valid = (vw > 3.0) & (vh > 5.0)
        if not np.any(valid):
            return []

        boxes_xywh = np.column_stack([x1[valid], y1[valid], vw[valid], vh[valid]]).tolist()
        sc_list = sc[valid].tolist()
        keep = cv2.dnn.NMSBoxes(boxes_xywh, sc_list, self.conf, self.nms_iou)
        if len(keep) == 0:
            return []
        return [(boxes_xywh[int(i)], float(sc_list[int(i)])) for i in np.asarray(keep).reshape(-1)]


def _detector_process_main(
    shm_name: str,
    slot_bytes: int,
    model_dir_str: str,
    fast_model_dir_str: str | None,
    threads: int,
    conf: float,
    nms_iou: float,
    out_w: int,
    out_h: int,
    enable_clahe: bool,
    pin_cores: bool,
    req_recv,
    res_send,
    child_reading_slot,
    stop_ev,
) -> None:
    """Isolated NCNN child process entry point (eliminates Python GIL contention with Core 0/1)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cores = {2, 3} if threads <= 2 else {1, 2, 3} if threads == 3 else {0, 1, 2, 3}
    pin_current_thread(cores, "detector-worker", pin_cores)
    shm: shared_memory.SharedMemory | None = None
    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        hi_detector = YoloNcnnFast(model_dir_str, threads, conf, nms_iou, enable_clahe=enable_clahe)
        dummy_hi = np.full((hi_detector.in_h, hi_detector.in_w, 3), 114, dtype=np.uint8)
        hi_detector.detect(dummy_hi, out_w, out_h)

        lo_detector: YoloNcnnFast | None = None
        if fast_model_dir_str:
            lo_detector = YoloNcnnFast(fast_model_dir_str, threads, conf, nms_iou, enable_clahe=enable_clahe)
            dummy_lo = np.full((lo_detector.in_h, lo_detector.in_w, 3), 114, dtype=np.uint8)
            lo_detector.detect(dummy_lo, out_w, out_h)

        res_send.send(
            (
                "READY",
                int(hi_detector.in_h),
                int(hi_detector.in_w),
                int(lo_detector.in_h) if lo_detector is not None else 0,
                int(lo_detector.in_w) if lo_detector is not None else 0,
            )
        )

        while not stop_ev.is_set():
            if not req_recv.poll(0.25):
                continue
            msg = req_recv.recv()
            while req_recv.poll():
                nxt = req_recv.recv()
                if nxt is None:
                    msg = None
                    break
                msg = nxt
            if msg is None or stop_ev.is_set():
                break

            slot_idx, frame_seq, t_cap, sh, sw, lux, use_fast = msg
            child_reading_slot.value = int(slot_idx)
            src_view = np.ndarray(
                (int(sh), int(sw), 3),
                dtype=np.uint8,
                buffer=shm.buf,
                offset=int(slot_idx) * int(slot_bytes),
            )

            active_det = lo_detector if (use_fast and lo_detector is not None) else hi_detector
            t0 = time.perf_counter()
            dets = active_det.detect(src_view, out_w, out_h, lux=float(lux))

            child_reading_slot.value = -1
            det_ms = (time.perf_counter() - t0) * 1000.0
            try:
                res_send.send(
                    (
                        "RES",
                        int(frame_seq),
                        float(t_cap),
                        dets,
                        float(det_ms),
                        bool(active_det.clahe_active),
                        int(active_det.in_h),
                        int(active_det.in_w),
                    )
                )
            except (BrokenPipeError, EOFError, OSError):
                break
    except Exception as exc:
        try:
            res_send.send(("ERR", str(exc)))
        except Exception:
            pass
    finally:
        child_reading_slot.value = -1
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
        for conn in (req_recv, res_send):
            try:
                conn.close()
            except Exception:
                pass


class DetectorWorkerProcess:
    """GIL-free NCNN worker process using triple-buffered SharedMemory for tear-free zero-queue inference."""

    def __init__(
        self,
        model_dir: str | Path,
        threads: int,
        conf: float,
        nms_iou: float,
        out_w: int,
        out_h: int,
        enable_clahe: bool,
        stop: threading.Event,
        pin_cores: bool = True,
        fast_model_dir: str | Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.fast_model_dir = Path(fast_model_dir) if fast_model_dir else None
        self.threads = int(threads)
        self.conf = float(conf)
        self.nms_iou = float(nms_iou)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.enable_clahe = bool(enable_clahe)
        self.stop = stop
        self.pin_cores = bool(pin_cores)

        self.in_hw = parse_model_imgsz(self.model_dir, default_hw=(320, 576))
        self.active_in_hw = self.in_hw
        self.fast_in_hw: tuple[int, int] | None = (
            parse_model_imgsz(self.fast_model_dir, default_hw=(256, 416)) if self.fast_model_dir else None
        )
        self.has_fast_model = self.fast_model_dir is not None
        self._slot_bytes = (int(self.in_hw[0]) + 16) * (int(self.in_hw[1]) + 16) * 3
        self._ctx = multiprocessing.get_context("spawn")
        self._shm = shared_memory.SharedMemory(create=True, size=3 * self._slot_bytes)
        self._req_recv, self._req_send = self._ctx.Pipe(duplex=False)
        self._res_recv, self._res_send = self._ctx.Pipe(duplex=False)
        self._child_reading_slot = self._ctx.Value("i", -1)
        self._proc_stop = self._ctx.Event()
        self._proc = None

        self._latest_sent_slot = -1
        self._last_submitted_seq = 0
        self._last_done_seq = 0
        self._res_item: tuple | None = None
        self._res_seq = 0

        self.ready = threading.Event()
        self.busy = False
        self.is_gil_free = True
        self.clahe_active = False
        self.error: Exception | None = None
        self._closed = False

    def start(self) -> None:
        affinity_str = "2 3" if self.threads <= 2 else ("1 2 3" if self.threads == 3 else "0 1 2 3")
        saved_env = {k: os.environ.get(k) for k in ("OMP_DYNAMIC", "OMP_PROC_BIND", "GOMP_CPU_AFFINITY")}
        try:
            os.environ["OMP_DYNAMIC"] = "FALSE"
            os.environ["OMP_PROC_BIND"] = "true"
            os.environ["GOMP_CPU_AFFINITY"] = affinity_str
            self._proc = self._ctx.Process(
                target=_detector_process_main,
                args=(
                    self._shm.name,
                    self._slot_bytes,
                    str(self.model_dir),
                    str(self.fast_model_dir) if self.fast_model_dir else None,
                    self.threads,
                    self.conf,
                    self.nms_iou,
                    self.out_w,
                    self.out_h,
                    self.enable_clahe,
                    self.pin_cores,
                    self._req_recv,
                    self._res_send,
                    self._child_reading_slot,
                    self._proc_stop,
                ),
                name="detector-process",
                daemon=True,
            )
            self._proc.start()
        finally:
            for k, val in saved_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
            # Close child-side ends in parent so EOF propagates cleanly
            for conn in (self._req_recv, self._res_send):
                try:
                    conn.close()
                except Exception:
                    pass

        threading.Thread(target=self._wait_ready_once, name="det-proc-ready", daemon=True).start()

    def _wait_ready_once(self) -> None:
        try:
            if self._res_recv.poll(12.0):
                msg = self._res_recv.recv()
                if msg and msg[0] == "READY":
                    self.in_hw = (int(msg[1]), int(msg[2]))
                    self.active_in_hw = self.in_hw
                    if len(msg) >= 5 and int(msg[3]) > 0 and int(msg[4]) > 0:
                        self.fast_in_hw = (int(msg[3]), int(msg[4]))
                        self.has_fast_model = True
                    else:
                        self.fast_in_hw = None
                        self.has_fast_model = False
                elif msg and msg[0] == "ERR":
                    self.error = RuntimeError(msg[1])
                    self.stop.set()
            else:
                self.error = TimeoutError("DetectorWorkerProcess failed to become ready within 12s")
                self.stop.set()
        except Exception as exc:
            self.error = exc
            self.stop.set()
        finally:
            self.ready.set()

    def submit(
        self,
        frame_seq: int,
        t_cap: float,
        lores_bgr: np.ndarray,
        lux: float = 80.0,
        use_fast_scale: bool = False,
    ) -> int:
        if self._closed or self.stop.is_set():
            return self._last_submitted_seq

        in_h, in_w = int(self.in_hw[0]), int(self.in_hw[1])
        src_arr = lores_bgr
        if src_arr.nbytes > self._slot_bytes:
            src_arr = cv2.resize(src_arr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)

        sh, sw = int(src_arr.shape[0]), int(src_arr.shape[1])
        busy_slot = int(self._child_reading_slot.value)
        write_slot = 0 if (0 != busy_slot and 0 != self._latest_sent_slot) else (1 if (1 != busy_slot and 1 != self._latest_sent_slot) else 2)
        dst_view = np.ndarray((sh, sw, 3), dtype=np.uint8, buffer=self._shm.buf, offset=write_slot * self._slot_bytes)
        dst_view[...] = src_arr

        self._latest_sent_slot = write_slot
        self._last_submitted_seq = int(frame_seq)
        self.busy = True
        try:
            self._req_send.send((write_slot, int(frame_seq), float(t_cap), sh, sw, float(lux), bool(use_fast_scale and self.has_fast_model)))
        except (BrokenPipeError, OSError):
            pass
        return self._last_submitted_seq

    def _drain_results(self) -> None:
        if self._closed:
            return
        try:
            while self._res_recv.poll():
                msg = self._res_recv.recv()
                if not msg:
                    continue
                tag = msg[0]
                if tag == "RES":
                    _, frame_seq, t_cap, dets, det_ms, clahe_active = msg[:6]
                    if len(msg) >= 8:
                        self.active_in_hw = (int(msg[6]), int(msg[7]))
                    self._res_item = (int(frame_seq), float(t_cap), dets, float(det_ms))
                    self._res_seq += 1
                    self.clahe_active = bool(clahe_active)
                    self._last_done_seq = int(frame_seq)
                elif tag == "ERR":
                    self.error = RuntimeError(msg[1])
                    self.stop.set()
            self.busy = self._last_submitted_seq > self._last_done_seq
        except (EOFError, BrokenPipeError, OSError):
            pass

    def poll_result(self, last_res_seq: int):
        self._drain_results()
        if self._res_seq != last_res_seq and self._res_item is not None:
            return self._res_seq, self._res_item
        return last_res_seq, None

    def close(self) -> None:
        self.join(timeout=3.0)

    def join(self, timeout: float | None = 3.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._proc_stop.set()
        try:
            self._req_send.send(None)
        except Exception:
            pass
        if self._proc is not None:
            try:
                self._proc.join(timeout=timeout if timeout is not None else 3.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=1.5)
                    if self._proc.is_alive():
                        self._proc.kill()
                        self._proc.join(timeout=1.0)
            except Exception:
                pass
        for conn in (self._req_send, self._res_recv):
            try:
                conn.close()
            except Exception:
                pass
        try:
            self._shm.close()
        except Exception:
            pass
        try:
            self._shm.unlink()
        except Exception:
            pass
