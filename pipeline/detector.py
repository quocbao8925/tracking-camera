"""NCNN FP16 SIMD detector, async Cores {2, 3} worker thread, and 720p foveated ROI selector."""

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
        offset_xy: tuple[float, float] = (0.0, 0.0),
    ) -> list[tuple[list[float], float]]:
        """Run NCNN detection on `src_bgr`, mapping boxes to `(out_w, out_h)` + `offset_xy`."""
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
        ox, oy = float(offset_xy[0]), float(offset_xy[1])

        x1 = np.clip((cx - 0.5 * bw - left) * sx + ox, ox, ox + float(out_w))
        y1 = np.clip((cy - 0.5 * bh - top) * sy + oy, oy, oy + float(out_h))
        x2 = np.clip((cx + 0.5 * bw - left) * sx + ox, ox, ox + float(out_w))
        y2 = np.clip((cy + 0.5 * bh - top) * sy + oy, oy, oy + float(out_h))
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


class DetectorWorkerThread(threading.Thread):
    """Dedicated NCNN Worker on Cores {2, 3} supporting full-frame `lores` + 720p Foveated Far-Crop."""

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
    ) -> None:
        super().__init__(name="detector-worker", daemon=True)
        self.model_dir = model_dir
        self.threads = threads
        self.conf = conf
        self.nms_iou = nms_iou
        self.out_w = out_w
        self.out_h = out_h
        self.enable_clahe = enable_clahe
        self.stop = stop
        self.pin_cores = pin_cores

        self._req_cond = threading.Condition()
        self._req_item: tuple | None = None
        self._req_seq = 0

        self._res_cond = threading.Condition()
        self._res_item: tuple | None = None
        self._res_seq = 0

        self.ready = threading.Event()
        self.in_hw = (320, 576)
        self.busy = False
        self.is_gil_free = False
        self.clahe_active = False
        self.error: Exception | None = None

    def submit(
        self,
        frame_seq: int,
        t_cap: float,
        lores_bgr: np.ndarray,
        main_bgr: np.ndarray,
        lux: float = 80.0,
        fovea_xy: tuple[float, float] | None = None,
    ) -> int:
        with self._req_cond:
            self._req_item = (frame_seq, t_cap, lores_bgr, main_bgr, lux, fovea_xy)
            self._req_seq += 1
            req_id = self._req_seq
            self._req_cond.notify()
            return req_id

    def wait_result(self, last_res_seq: int, timeout: float = 0.012):
        with self._res_cond:
            ok = self._res_cond.wait_for(
                lambda: self.stop.is_set() or (self._res_seq != last_res_seq and self._res_item is not None),
                timeout=timeout,
            )
            if not ok or self._res_item is None:
                return last_res_seq, None
            return self._res_seq, self._res_item

    def poll_result(self, last_res_seq: int):
        with self._res_cond:
            if self._res_seq != last_res_seq and self._res_item is not None:
                return self._res_seq, self._res_item
            return last_res_seq, None

    def run(self) -> None:
        cores = {2, 3} if self.threads <= 2 else {1, 2, 3} if self.threads == 3 else {0, 1, 2, 3}
        pin_current_thread(cores, "detector-worker", self.pin_cores)
        try:
            detector = YoloNcnnFast(
                self.model_dir, self.threads, self.conf, self.nms_iou, enable_clahe=self.enable_clahe
            )
            self.in_hw = (detector.in_h, detector.in_w)
            dummy = np.full((detector.in_h, detector.in_w, 3), 114, dtype=np.uint8)
            detector.detect(dummy, self.out_w, self.out_h)
            self.ready.set()

            seen_req = 0
            last_full_dets: list[tuple[list[float], float]] = []
            while not self.stop.is_set():
                with self._req_cond:
                    ok = self._req_cond.wait_for(
                        lambda: self.stop.is_set() or (self._req_seq != seen_req and self._req_item is not None),
                        timeout=0.5,
                    )
                    if not ok or self.stop.is_set() or self._req_item is None:
                        continue
                    seen_req = self._req_seq
                    frame_seq, t_cap, lores_bgr, main_bgr, lux, fovea_xy = self._req_item
                    self.busy = True

                t0 = time.perf_counter()
                if fovea_xy is not None and main_bgr.shape[1] > detector.in_w and main_bgr.shape[0] > detector.in_h:
                    # Foveated 720p HD ROI crop: 1:1 native pixels (2.22x magnification!) around distant person
                    cw, ch = detector.in_w, detector.in_h
                    fx, fy = fovea_xy
                    x0 = max(0, min(self.out_w - cw, int(round(fx - 0.5 * cw))))
                    y0 = max(0, min(self.out_h - ch, int(round(fy - 0.5 * ch))))
                    crop = np.ascontiguousarray(main_bgr[y0 : y0 + ch, x0 : x0 + cw])
                    crop_dets = detector.detect(crop, cw, ch, lux=lux, offset_xy=(x0, y0))
                    # Retain full-frame detections outside the fovea patch so nearby people never drop
                    outside = [
                        (b, s)
                        for b, s in last_full_dets
                        if (b[0] + 0.5 * b[2] < x0 + 20)
                        or (b[0] + 0.5 * b[2] > x0 + cw - 20)
                        or (b[1] + 0.5 * b[3] < y0 + 20)
                        or (b[1] + 0.5 * b[3] > y0 + ch - 20)
                    ]
                    dets = crop_dets + outside
                    used_fovea = True
                else:
                    dets = detector.detect(lores_bgr, self.out_w, self.out_h, lux=lux)
                    last_full_dets = dets
                    used_fovea = False

                det_ms = (time.perf_counter() - t0) * 1000.0
                self.clahe_active = detector.clahe_active

                with self._res_cond:
                    self._res_item = (frame_seq, t_cap, dets, det_ms, used_fovea)
                    self._res_seq += 1
                    self.busy = False
                    self._res_cond.notify_all()
        except Exception as exc:
            self.error = exc
            self.ready.set()
            self.stop.set()
            with self._res_cond:
                self._res_cond.notify_all()


def _detector_process_main(
    shm_name: str,
    slot_bytes: int,
    model_dir_str: str,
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
        detector = YoloNcnnFast(model_dir_str, threads, conf, nms_iou, enable_clahe=enable_clahe)
        dummy = np.full((detector.in_h, detector.in_w, 3), 114, dtype=np.uint8)
        detector.detect(dummy, out_w, out_h)
        res_send.send(("READY", int(detector.in_h), int(detector.in_w)))

        last_full_dets: list[tuple[list[float], float]] = []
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

            slot_idx, frame_seq, t_cap, sh, sw, lux, fovea_rect = msg
            child_reading_slot.value = int(slot_idx)
            src_view = np.ndarray(
                (int(sh), int(sw), 3),
                dtype=np.uint8,
                buffer=shm.buf,
                offset=int(slot_idx) * int(slot_bytes),
            )

            t0 = time.perf_counter()
            if fovea_rect is not None:
                x0, y0, cw, ch = fovea_rect
                crop_dets = detector.detect(src_view, int(cw), int(ch), lux=float(lux), offset_xy=(float(x0), float(y0)))
                outside = [
                    (b, s)
                    for b, s in last_full_dets
                    if (b[0] + 0.5 * b[2] < x0 + 20)
                    or (b[0] + 0.5 * b[2] > x0 + cw - 20)
                    or (b[1] + 0.5 * b[3] < y0 + 20)
                    or (b[1] + 0.5 * b[3] > y0 + ch - 20)
                ]
                dets = crop_dets + outside
                used_fovea = True
            else:
                dets = detector.detect(src_view, out_w, out_h, lux=float(lux))
                last_full_dets = dets
                used_fovea = False

            child_reading_slot.value = -1
            det_ms = (time.perf_counter() - t0) * 1000.0
            try:
                res_send.send(("RES", int(frame_seq), float(t_cap), dets, float(det_ms), used_fovea, bool(detector.clahe_active)))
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
    ) -> None:
        self.model_dir = Path(model_dir)
        self.threads = int(threads)
        self.conf = float(conf)
        self.nms_iou = float(nms_iou)
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.enable_clahe = bool(enable_clahe)
        self.stop = stop
        self.pin_cores = bool(pin_cores)

        self.in_hw = parse_model_imgsz(self.model_dir, default_hw=(320, 576))
        self._slot_bytes = max(int(self.in_hw[0]) * int(self.in_hw[1]) * 3, int(self.out_h) * int(self.out_w) * 3)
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
        main_bgr: np.ndarray,
        lux: float = 80.0,
        fovea_xy: tuple[float, float] | None = None,
    ) -> int:
        if self._closed or self.stop.is_set():
            return self._last_submitted_seq

        in_h, in_w = int(self.in_hw[0]), int(self.in_hw[1])
        if fovea_xy is not None and main_bgr.shape[1] > in_w and main_bgr.shape[0] > in_h:
            cw, ch = in_w, in_h
            fx, fy = fovea_xy
            x0 = max(0, min(self.out_w - cw, int(round(fx - 0.5 * cw))))
            y0 = max(0, min(self.out_h - ch, int(round(fy - 0.5 * ch))))
            src_arr = main_bgr[y0 : y0 + ch, x0 : x0 + cw]
            fovea_rect: tuple[int, int, int, int] | None = (x0, y0, cw, ch)
        else:
            src_arr = lores_bgr
            fovea_rect = None

        sh, sw = int(src_arr.shape[0]), int(src_arr.shape[1])
        if sh * sw * 3 > self._slot_bytes:
            raise ValueError(f"Frame {sw}x{sh} exceeds shared slot size {self._slot_bytes} bytes")

        busy_slot = int(self._child_reading_slot.value)
        write_slot = 0 if (0 != busy_slot and 0 != self._latest_sent_slot) else (1 if (1 != busy_slot and 1 != self._latest_sent_slot) else 2)
        dst_view = np.ndarray((sh, sw, 3), dtype=np.uint8, buffer=self._shm.buf, offset=write_slot * self._slot_bytes)
        dst_view[...] = src_arr

        self._latest_sent_slot = write_slot
        self._last_submitted_seq = int(frame_seq)
        self.busy = True
        try:
            self._req_send.send((write_slot, int(frame_seq), float(t_cap), sh, sw, float(lux), fovea_rect))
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
                    _, frame_seq, t_cap, dets, det_ms, used_fovea, clahe_active = msg
                    self._res_item = (int(frame_seq), float(t_cap), dets, float(det_ms), bool(used_fovea))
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

    def wait_result(self, last_res_seq: int, timeout: float = 0.012):
        seq, item = self.poll_result(last_res_seq)
        if item is not None:
            return seq, item
        try:
            if self._res_recv.poll(timeout):
                return self.poll_result(last_res_seq)
        except (EOFError, BrokenPipeError, OSError):
            pass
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


def select_fovea_target(
    tracks_internal: list,
    frame_w: int,
    frame_h: int,
    allow_proactive: bool = True,
    empty_scan: bool = False,
) -> tuple[tuple[float, float] | None, bool]:
    """Select 720p 1:1 HD crop center `(fovea_xy, is_urgent)` for far (~11m+) & partially occluded subjects.

    Priority 1 (Urgent reactive recovery): Confirmed track (`hits >= 3` or established `hits >= 5`)
      that is small (`bh <= 0.32*H`) or upper-body occluded (`bh/bw <= 1.45`) and dropped for 1..6 cycles.
    Priority 2 (Proactive 720p lock): Confirmed distant track (`bh <= 0.25*H`, ~7.5-15m range) stays
      alternately refreshed at 1:1 HD resolution instead of waiting until the full-frame model loses it.
    Priority 3 (SAHI center-horizon scan): When no targets exist, periodically probe center horizon in
      1:1 720p resolution so a person entering at 11-15m can initialize cleanly.
    """
    urgent: list[tuple[int, int, float, float]] = []
    proactive: list[tuple[float, int, float, float]] = []

    for t in tracks_internal:
        if t.hits < 3:
            continue
        if t.is_lost and (t.hits < 5 or t.time_since_update > 6):
            continue
        bx = t.bbox
        bw = max(1.0, float(bx[2] - bx[0]))
        bh = max(1.0, float(bx[3] - bx[1]))
        cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
        is_far_or_upper_occ = (bh <= 0.32 * frame_h) or (bh / bw <= 1.45)

        if is_far_or_upper_occ and 1 <= t.time_since_update <= 6:
            urgent.append((t.time_since_update, -t.hits, cx, cy))
        elif allow_proactive and not t.is_lost and bh <= 0.25 * frame_h:
            proactive.append((bh / float(max(1, frame_h)), -t.hits, cx, cy))

    if urgent:
        urgent.sort(reverse=True)
        _, _, cx, cy = urgent[0]
        return (float(cx), float(cy)), True

    if proactive:
        proactive.sort()  # smallest (farthest) confirmed target first
        _, _, cx, cy = proactive[0]
        return (float(cx), float(cy)), False

    if empty_scan and not tracks_internal:
        return (0.5 * float(frame_w), 0.48 * float(frame_h)), False

    return None, False
