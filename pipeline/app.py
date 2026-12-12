"""Main 4-core tracking coordinator loop (pinned to Core 1) driving camera, detector, stream, and servo."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import math
import os
import signal
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from fasttracker_constant_gain import (
    SpeakerFastTracker,
    adaptive_head_anchor,
    compute_group_hub_target,
    merge_same_person_boxes,
)
from stabilizer_pid import OneEuroFilter, PinholeCameraModel, ServoPoseHistory

from .camera import CameraCaptureThread
from .config import parse_args
from .detector import DetectorWorkerProcess
from .semantic import SemanticSnapshot, SemanticWorkerThread, _bbox_iou
from .servo import ServoThread
from .stream import MjpegStream, write_capture_files
from .system import LatestSlot, parse_model_imgsz, pin_current_thread, read_cpu_temp_c


def _step_reid_crossover_latch(
    now_sub: float,
    active_boxes: list[tuple[int, list[float], float, bool]],
    locked_id: int | None,
    overlap_armed: bool,
    prev_live_count: int,
    audit_pending_until: float,
) -> tuple[bool, bool, int, float]:
    """Track pre-occlusion proximity, overlap arming, and Merge->Split events across frames without dead-bands."""
    live_boxes = [(tid, bx) for tid, bx, _, lost in active_boxes if not lost]
    live_count = len(live_boxes)
    lbox = next((bx for tid, bx, _, _ in active_boxes if tid == locked_id), None)
    others = [(tid, bx) for tid, bx in live_boxes if tid != locked_id]

    max_iou = 0.0
    near_edge = False
    if lbox is not None and others:
        lw = max(1.0, float(lbox[2] - lbox[0]))
        lh = max(1.0, float(lbox[3] - lbox[1]))
        max_iou = max((_bbox_iou(lbox, ob) for _, ob in others), default=0.0)
        for _, ob in others:
            ow = max(1.0, float(ob[2] - ob[0]))
            oh = max(1.0, float(ob[3] - ob[1]))
            gap_x = max(0.0, float(ob[0]) - float(lbox[2]), float(lbox[0]) - float(ob[2]))
            iv_y = max(0.0, min(float(lbox[3]), float(ob[3])) - max(float(lbox[1]), float(ob[1])))
            if gap_x <= 0.08 * min(lw, ow) and (iv_y / max(1.0, min(lh, oh))) >= 0.50:
                near_edge = True
                break

    if (prev_live_count >= 2 and live_count == 1) or (max_iou >= 0.15) or near_edge:
        overlap_armed = True

    separated = overlap_armed and (max_iou < 0.08) and (not near_edge) and (live_count >= 2)
    reemerged = prev_live_count == 1 and live_count >= 2
    if separated or reemerged:
        overlap_armed = False
        audit_pending_until = max(audit_pending_until, now_sub + 0.90)

    reid_urgent = now_sub < audit_pending_until
    return reid_urgent, overlap_armed, live_count, audit_pending_until


def _sliding_window_rate(ts_q: deque[float], now: float, window_s: float = 2.0) -> float:
    """Return event rate (Hz) over a true sliding time window, decaying cleanly on stalls."""
    while ts_q and (now - ts_q[0]) > window_s:
        ts_q.popleft()
    n = len(ts_q)
    if n >= 2:
        span = ts_q[-1] - ts_q[0]
        if span > 1e-3:
            avg_dt = span / (n - 1)
            if (now - ts_q[-1]) > 1.5 * avg_dt:
                return (n - 1) / max(1e-3, now - ts_q[0])
            return (n - 1) / span
    return 0.0


def main() -> None:
    args = parse_args()
    if args.kp < 0.6:
        args.kp = max(1.5, args.kp * 6.0)

    show_preview = args.show and bool(os.environ.get("DISPLAY"))
    if args.show and not show_preview:
        print("No display is available; continuing without OpenCV desktop preview.", flush=True)

    cv2.setNumThreads(1)
    pin_current_thread({1}, "main-tracker", args.pin_cores)

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    model_path = Path(args.model)
    model_name = model_path.name
    model_hw = parse_model_imgsz(model_path, default_hw=(320, 576))
    # Request exact-aspect 16:9 PiSP `lores` fitting inside model dimensions (e.g. 568x320 for 320x576) -> zero CPU resize!
    scale_lores = min(model_hw[1] / max(1, args.width), model_hw[0] / max(1, args.height))
    lores_w = max(64, int(round(args.width * scale_lores)) // 2 * 2)
    lores_h = max(64, int(round(args.height * scale_lores)) // 2 * 2)

    # Per-mode lens geometry (switchable live from the web UI: natural ~80 deg <-> wide ~120 deg diagonal)
    def build_geometry(mode: str, allow_override: bool):
        nat = (mode == "natural") or (args.fps > 56)
        hf = float(args.hfov) if (allow_override and args.hfov is not None) else (78.9 if nat else 102.0)
        vf = float(args.vfov) if (allow_override and args.vfov is not None) else (49.7 if nat else 67.0)
        cm = PinholeCameraModel(args.width, args.height, hfov_deg=hf, vfov_deg=vf, framing_y_ratio=0.50)
        dxc = int(round(cm.fx * math.tan(math.radians(args.servo_deadband))))
        dyc = int(round(cm.fy * math.tan(math.radians(max(1.8, args.servo_deadband * 0.88)))))
        rect = (
            max(0, int(cm.cx) - dxc),
            max(0, int(cm.cy) - dyc),
            min(args.width - 1, int(cm.cx) + dxc),
            min(args.height - 1, int(cm.cy) + dyc),
        )
        return ("natural" if nat else "wide"), hf, vf, cm, rect

    active_fov, eff_hfov, eff_vfov, cam_model, comfort_rect = build_geometry(args.fov_mode, True)
    use_natural_fov = active_fov == "natural"

    pose_history = ServoPoseHistory(args.pan_center, args.tilt_center)
    euro_pan = OneEuroFilter(min_cutoff=args.euro_min_cutoff, beta=args.euro_beta, d_cutoff=2.5)
    euro_tilt = OneEuroFilter(min_cutoff=args.euro_min_cutoff, beta=args.euro_beta, d_cutoff=2.5)

    framing_mode = args.framing_mode
    is_group_mode = framing_mode == "group"
    min_area_px = max(64, int(round(0.00025 * args.width * args.height)))
    tracker = SpeakerFastTracker(
        det_thresh=args.det_thresh,
        new_track_thresh=max(args.det_thresh + 0.05, 0.40 if is_group_mode else 0.38),
        track_buffer=max(40, int(args.fps * 1.5)),
        min_box_area=min_area_px,
        min_hits=3 if is_group_mode else 2,
        frame_center=(cam_model.cx, cam_model.cy),
        frame_size=(args.width, args.height),
        kf_mode="constant_gain",
        multi_target=is_group_mode,
        coast_hold_frames=8,
    )

    # AdaScale companion fast model auto-discovery (e.g. model_occ_256x416 paired with model_occ_320x576)
    fast_model_path: Path | None = None
    if args.adaptive_scale:
        if args.fast_model:
            cand = Path(args.fast_model)
            if (cand / "model.ncnn.param").is_file() and (cand / "model.ncnn.bin").is_file() and cand.resolve() != model_path.resolve():
                fast_model_path = cand
        elif model_hw[0] >= 300 and model_hw[1] >= 500:
            sibling = model_path.parent / "model_occ_256x416"
            if (sibling / "model.ncnn.param").is_file() and (sibling / "model.ncnn.bin").is_file() and sibling.resolve() != model_path.resolve():
                fast_model_path = sibling

    det_worker = DetectorWorkerProcess(
        model_path, args.ncnn_threads, args.conf, args.nms_iou,
        args.width, args.height, args.enable_clahe, stop, args.pin_cores,
        fast_model_dir=fast_model_path,
    )
    det_worker.start()
    det_worker.ready.wait(timeout=15.0)
    if det_worker.error:
        det_worker.join(timeout=2.0)
        raise det_worker.error
    ai_res_str = f"{det_worker.in_hw[1]}x{det_worker.in_hw[0]}"
    cam_res_str = f"{args.width}x{args.height}"
    if det_worker.has_fast_model and det_worker.fast_in_hw is not None:
        fast_res_str = f"{det_worker.fast_in_hw[1]}x{det_worker.fast_in_hw[0]}"
        print(
            f"[Model] Loaded NCNN FP16 '{model_name}' AdaScale={ai_res_str}<->{fast_res_str} (process-shm, {args.ncnn_threads}T)",
            flush=True,
        )
    else:
        print(f"[Model] Loaded NCNN FP16 '{model_name}' input={ai_res_str} (process-shm, {args.ncnn_threads}T)", flush=True)

    sem_worker: SemanticWorkerThread | None = None
    sem_dir = Path(args.semantic_dir)
    if args.enable_semantic:
        if (sem_dir / "palm_detection_mediapipe_2023feb.onnx").is_file():
            sem_worker = SemanticWorkerThread(
                sem_dir, stop,
                hold_sec=args.gesture_hold_sec,
                capture_hold_sec=args.capture_hold_sec,
                grace_sec=args.gesture_grace_sec,
                cooldown_sec=args.gesture_cooldown_sec,
                group_hand_hz=args.group_hand_hz,
                num_threads=args.semantic_threads,
                pin_cores=args.pin_cores,
            )
            sem_worker.start()
            sem_worker.ready.wait(timeout=15.0)
            if sem_worker.error:
                print(f"[Semantic] Warning: disabled due to init error ({sem_worker.error})", flush=True)
                sem_worker = None
        else:
            print(f"[Semantic] Models not found in {sem_dir}; continuing without gesture/Re-ID.", flush=True)
    frame_slot = LatestSlot()
    camera = CameraCaptureThread(
        frame_slot, args.width, args.height, (lores_w, lores_h), args.fps,
        args.fov_mode, args.pin_cores,
    )
    camera.start()

    stream = (
        MjpegStream(
            args.stream_host, args.stream_port, args.stream_width, args.stream_height,
            args.stream_fps, args.stream_quality, args.auto_zoom, args.max_zoom, args.show_boxes, args.pin_cores,
            capture_dir=args.capture_dir,
        )
        if args.stream
        else None
    )
    mode_req_lock = threading.Lock()
    mode_req_state: dict = {"seq": 0, "action": None, "tid": None}
    cur_mode_state = {"framing_mode": framing_mode, "locked_id": None}

    def request_framing_mode(params: dict | None = None) -> dict:
        params = params or {}

        def _q(key: str, default: str = "") -> str:
            val = params.get(key, default)
            if isinstance(val, (list, tuple)):
                return str(val[0]) if val else default
            return str(val)

        want = _q("mode", "toggle").strip().lower()
        action = _q("action", "").strip().lower()
        tid_raw = _q("tid", "").strip()
        target_tid: int | None = None
        if tid_raw:
            try:
                target_tid = int(tid_raw)
            except ValueError:
                target_tid = None

        with mode_req_lock:
            cur_mode = cur_mode_state["framing_mode"]
            if action == "next":
                next_mode = "speaker"
            elif want in ("group", "speaker"):
                next_mode = want
            else:
                next_mode = "speaker" if cur_mode == "group" else "group"

            if sem_worker is not None:
                if next_mode == "group":
                    sem_worker.request_unlock_group()
                elif action == "next":
                    sem_worker.request_speaker_lock(action="next")
                else:
                    sem_worker.request_speaker_lock(
                        target_tid=target_tid,
                        action="tid" if target_tid is not None else "center",
                    )
            else:
                mode_req_state["seq"] += 1
                mode_req_state["action"] = "next" if action == "next" else next_mode
                mode_req_state["tid"] = target_tid

            cur_mode_state["framing_mode"] = next_mode
            return {
                "ok": True,
                "framing_mode": next_mode,
                "requested_mode": next_mode,
                "action": action or next_mode,
                "semantic_enabled": sem_worker is not None,
                "locked_id": cur_mode_state["locked_id"],
            }

    if stream:
        stream.fov_mode = active_fov
        stream.fov_toggle_cb = camera.request_fov
        stream.mode_toggle_cb = request_framing_mode
        if sem_worker is not None:
            stream.unlock_group_cb = sem_worker.request_unlock_group
        else:
            stream.unlock_group_cb = lambda: request_framing_mode({"mode": "group"})
        stream.start()
        disp_host = "<pi-ip>" if args.stream_host in ("0.0.0.0", "", "::") else args.stream_host
        print(f"[Stream] Live HD Auto-Zoom UI: http://{disp_host}:{args.stream_port}/", flush=True)

    servo = ServoThread(args, pose_history, stop) if args.enable_servo else None
    if servo:
        servo.start()
        if stream:
            stream.ptz_cb = servo.handle_manual_command

    boot_t = time.monotonic()
    started = boot_t
    last_log = started
    first_frame_received = False
    total_frames = 0
    det_ms_ema = 0.0
    pipeline_fps = 0.0
    ai_fps = 0.0
    prev_manual_mode = False
    last_manual_mode_seq = 0
    track_ts: deque[float] = deque()
    ai_ts: deque[float] = deque()

    cam_seq = 0
    res_seq = 0
    frames_since_det = 999
    empty_det_streak = 0
    use_fast_scale = False
    fast_scale_streak = 0
    last_det_t_cap = boot_t
    ff_pan_deg_s = 0.0
    ff_tilt_deg_s = 0.0
    prev_frame_servo: tuple[float, float] | None = None
    last_locked_id: int | None = None
    cached_detections: list = []
    discard_det_before_seq = 0
    last_sem_cmd_seq = 0
    last_sem_reid_seq = 0
    last_sem_audit_seq = 0
    last_sem_submit_t = 0.0
    overlap_armed = False
    prev_live_count = 0
    audit_pending_until = 0.0
    prev_reid_urgent = False
    cap_banner_text = ""
    cap_banner_until = 0.0
    headless_cap_count = 0
    empty_snap = SemanticSnapshot(enabled=False, hold_target=args.gesture_hold_sec, grace_sec=args.gesture_grace_sec)
    cached_temp_c = read_cpu_temp_c()
    last_temp_t = boot_t
    last_stream_push_t = 0.0
    stream_push_interval = min(0.015, 0.45 / max(1.0, float(args.stream_fps)))

    try:
        while not stop.is_set():
            if args.max_seconds > 0:
                if first_frame_received and (time.monotonic() - started) >= args.max_seconds:
                    break
                if (not first_frame_received) and (time.monotonic() - boot_t) >= args.max_seconds + 15.0:
                    break

            cam_seq, item = frame_slot.get(cam_seq, timeout=0.5)
            if item is None:
                if camera.error:
                    raise camera.error
                if det_worker.error:
                    raise det_worker.error
                continue

            if not first_frame_received:
                started = time.monotonic()
                last_log = started
                first_frame_received = True

            f_seq, t_cap, main_bgr, lores_bgr, lux, frame_fov = item[:6]

            # 0. Live FOV switch (web UI): rebuild lens geometry & reset image-space state
            if frame_fov != active_fov:
                active_fov, eff_hfov, eff_vfov, cam_model, comfort_rect = build_geometry(frame_fov, False)
                use_natural_fov = active_fov == "natural"
                tracker.tracks = []
                tracker.locked_id = None
                euro_pan.reset()
                euro_tilt.reset()
                ff_pan_deg_s = 0.0
                ff_tilt_deg_s = 0.0
                use_fast_scale = False
                fast_scale_streak = 0
                last_locked_id = None
                prev_frame_servo = None
                cached_detections = []
                frames_since_det = 999
                discard_det_before_seq = f_seq
                track_ts.clear()
                ai_ts.clear()
                overlap_armed = False
                prev_live_count = 0
                audit_pending_until = 0.0
                prev_reid_urgent = False
                if sem_worker is not None:
                    sem_worker.reset_hand_cache()
                if servo:
                    servo.hold_position()
                if stream:
                    stream.fov_mode = active_fov
                print(f"[FOV] Now {active_fov}: hfov={eff_hfov:.1f} vfov={eff_vfov:.1f}", flush=True)

            # 1. Ego-motion shift on all Kalman states from physical servo rotation
            cur_pan_cap, cur_tilt_cap = pose_history.lookup(t_cap)
            if prev_frame_servo is not None:
                d_pan = cur_pan_cap - prev_frame_servo[0]
                d_tilt = cur_tilt_cap - prev_frame_servo[1]
                if abs(d_pan) > 1e-3 or abs(d_tilt) > 1e-3:
                    dx_ego, dy_ego = cam_model.angle_delta_to_pixel_shift(d_pan, d_tilt, args.pan_sign, args.tilt_sign)
                    tracker.compensate_ego_motion(dx_ego, dy_ego)
            prev_frame_servo = (cur_pan_cap, cur_tilt_cap)

            # 2. Poll any finished async NCNN result FIRST (0.00ms wait -> guarantees full 35+ FPS throughput!)
            res_seq, fresh_det = det_worker.poll_result(res_seq)
            if fresh_det is not None and fresh_det[0] < discard_det_before_seq:
                fresh_det = None  # detection computed on the previous FOV geometry

            # 3. Adaptive detector pacing (GIL-free continuous k=1 by default)
            base_k = max(1, args.frame_skip)
            has_targets = bool(tracker.tracks) if framing_mode == "group" else (tracker.locked_id is not None)
            if (not args.adaptive_skip) or base_k == 1:
                eff_k = base_k
            elif not has_targets:
                eff_k = 1 if empty_det_streak < 8 else (2 if empty_det_streak < 24 else max(3, base_k))
            else:
                servo_resting = (servo is None) or servo.state_label.startswith("REST")
                fast_motion = abs(euro_pan.velocity) > 10.0 or abs(euro_tilt.velocity) > 8.0
                if fast_motion:
                    eff_k = 1
                elif servo_resting and abs(euro_pan.velocity) < 3.5:
                    eff_k = max(base_k, 3)
                else:
                    eff_k = base_k

            can_submit = (frames_since_det >= eff_k) and ((eff_k == 1) or (not det_worker.busy))
            if can_submit:
                det_lores = lores_bgr if lores_bgr is not None else main_bgr
                det_worker.submit(f_seq, t_cap, det_lores, lux=lux, use_fast_scale=use_fast_scale)
                frames_since_det = 0

            frames_since_det += 1

            # 4. Update SpeakerFastTracker (ego-aligning 1-frame async detections) OR predict_only()
            if fresh_det is not None:
                _, det_t_cap, dets_xywh, det_ms = fresh_det
                last_det_t_cap = det_t_cap
                det_ms_ema = det_ms if det_ms_ema <= 0 else (0.85 * det_ms_ema + 0.15 * det_ms)
                ai_ts.append(time.monotonic())
                cached_detections = dets_xywh

                if dets_xywh:
                    empty_det_streak = 0
                    lag_dx, lag_dy = 0.0, 0.0
                    if abs(t_cap - det_t_cap) > 1e-3:
                        p_det, tl_det = pose_history.lookup(det_t_cap)
                        lag_dx, lag_dy = cam_model.angle_delta_to_pixel_shift(
                            cur_pan_cap - p_det, cur_tilt_cap - tl_det, args.pan_sign, args.tilt_sign
                        )
                    raw_arr = np.asarray(
                        [[b[0] + lag_dx, b[1] + lag_dy, b[0] + b[2] + lag_dx, b[1] + b[3] + lag_dy, sc, 0.0] for b, sc in dets_xywh],
                        dtype=np.float64,
                    )
                    tracker_in = merge_same_person_boxes(raw_arr)
                else:
                    empty_det_streak += 1
                    tracker_in = np.empty((0, 6), dtype=np.float64)

                tracks = tracker.update(tracker_in)

                # AdaScale dual-resolution hysteresis controller (416x256 close/medium <-> 576x320 far/dim/crowd)
                if det_worker.has_fast_model:
                    live_boxes_h = [float(t[3] - t[1]) for t in tracks if not t[5]]
                    n_live_as = len(live_boxes_h)
                    min_h_ratio = (min(live_boxes_h) / max(1.0, float(args.height))) if n_live_as > 0 else 0.0
                    if (
                        empty_det_streak >= 2
                        or n_live_as == 0
                        or n_live_as >= 4
                        or min_h_ratio <= 0.25
                        or det_worker.clahe_active
                    ):
                        use_fast_scale = False
                        fast_scale_streak = 0
                    elif min_h_ratio >= 0.34:
                        fast_scale_streak += 1
                        if fast_scale_streak >= 15:
                            use_fast_scale = True
                    else:
                        fast_scale_streak = 0
            else:
                tracks = tracker.predict_only()

            # 5. Apply Semantic Gesture & Re-ID Decisions, then Compute Framing Target
            sem_snap = sem_worker.get_snapshot() if sem_worker is not None else empty_snap
            if sem_snap.command_seq != last_sem_cmd_seq:
                last_sem_cmd_seq = sem_snap.command_seq
                if sem_snap.command_type == "CAPTURE_PHOTO":
                    if stream is not None:
                        res = stream.save_capture_async(fallback_bgr=main_bgr)
                        if res.get("ok"):
                            cap_banner_text = f"PHOTO CAPTURED #{res['count']}: {res['stem']}"
                            cap_banner_until = time.monotonic() + 2.8
                    else:
                        headless_cap_count += 1
                        now_dt = datetime.now()
                        stem = now_dt.strftime("cap_%Y%m%d_%H%M%S_") + f"{now_dt.microsecond // 1000:03d}"
                        raw_snap = main_bgr.copy()
                        meta_snap = {
                            "framing_mode": framing_mode,
                            "locked_id": tracker.locked_id,
                            "active_boxes": tracker.get_active_track_boxes(),
                        }
                        metrics_snap = {
                            "fps": round(pipeline_fps, 1),
                            "pipeline_fps": round(pipeline_fps, 1),
                            "ai_fps": round(ai_fps, 1),
                            "model": model_name,
                            "framing_mode": framing_mode,
                            "locked_id": tracker.locked_id,
                            "capture_count": headless_cap_count,
                        }
                        threading.Thread(
                            target=write_capture_files,
                            args=(Path(args.capture_dir), stem, None, raw_snap, meta_snap, metrics_snap, now_dt),
                            name="capture-writer",
                            daemon=True,
                        ).start()
                        cap_banner_text = f"PHOTO CAPTURED #{headless_cap_count}: {stem}"
                        cap_banner_until = time.monotonic() + 2.8
                elif sem_snap.command_type == "ENROLL_LOCK" and sem_snap.command_tid is not None:
                    last_sem_audit_seq = sem_snap.audit_seq
                    overlap_armed = False
                    prev_live_count = 0
                    audit_pending_until = 0.0
                    prev_reid_urgent = False
                    tracker.set_speaker_lock(sem_snap.command_tid, reid_enrolled=True)
                    framing_mode = "speaker"
                    euro_pan.reset()
                    euro_tilt.reset()
                    last_locked_id = sem_snap.command_tid
                elif sem_snap.command_type == "UNLOCK_GROUP":
                    last_sem_audit_seq = sem_snap.audit_seq
                    overlap_armed = False
                    prev_live_count = 0
                    audit_pending_until = 0.0
                    prev_reid_urgent = False
                    tracker.set_group_mode()
                    framing_mode = "group"
                    euro_pan.reset()
                    euro_tilt.reset()
                    last_locked_id = None
                elif sem_snap.command_type == "SPEAKER_STANDBY":
                    last_sem_audit_seq = sem_snap.audit_seq
                    overlap_armed = False
                    prev_live_count = 0
                    audit_pending_until = 0.0
                    prev_reid_urgent = False
                    tracker.set_speaker_standby()
                    framing_mode = "speaker"
                    euro_pan.reset()
                    euro_tilt.reset()
                    last_locked_id = None

            with mode_req_lock:
                if mode_req_state["seq"] != last_manual_mode_seq:
                    last_manual_mode_seq = mode_req_state["seq"]
                    req_act = mode_req_state["action"]
                    req_tid = mode_req_state["tid"]
                else:
                    req_act = None
                    req_tid = None
            if req_act is not None:
                if req_act == "group":
                    tracker.set_group_mode()
                    framing_mode = "group"
                    last_locked_id = None
                else:
                    cand_tracks = [t for t in tracker.tracks if t.hits >= 1]
                    chosen_tid: int | None = None
                    if req_tid is not None and any(int(t.track_id) == req_tid for t in cand_tracks):
                        chosen_tid = req_tid
                    elif req_act == "next" and len(cand_tracks) >= 2:
                        ids = sorted(int(t.track_id) for t in cand_tracks)
                        chosen_tid = next((i for i in ids if tracker.locked_id is None or i > tracker.locked_id), ids[0])
                    elif cand_tracks:
                        live_c = [t for t in cand_tracks if not (t.is_lost or t.is_occluded or t.time_since_update > 0)] or cand_tracks
                        cx_ref, cy_ref = 0.5 * args.width, 0.5 * args.height
                        chosen_tid = int(
                            min(
                                live_c,
                                key=lambda t: ((0.5 * (t.bbox[0] + t.bbox[2]) - cx_ref) ** 2 + (0.5 * (t.bbox[1] + t.bbox[3]) - cy_ref) ** 2),
                            ).track_id
                        )
                    if chosen_tid is not None:
                        tracker.set_speaker_lock(chosen_tid, reid_enrolled=False)
                        last_locked_id = chosen_tid
                    else:
                        tracker.set_speaker_standby()
                        last_locked_id = None
                    framing_mode = "speaker"
                euro_pan.reset()
                euro_tilt.reset()

            if sem_snap.audit_seq != last_sem_audit_seq:
                last_sem_audit_seq = sem_snap.audit_seq
                audit_pending_until = 0.0

            if sem_snap.reid_seq != last_sem_reid_seq:
                last_sem_reid_seq = sem_snap.reid_seq
                if framing_mode == "speaker" and tracker.reid_enrolled and sem_snap.reid_target_tid is not None:
                    if sem_snap.reid_target_tid < 0:
                        tracker.release_reid_lock()
                        euro_pan.reset()
                        euro_tilt.reset()
                        last_locked_id = None
                        overlap_armed = False
                        audit_pending_until = 0.0
                    else:
                        new_lid = tracker.apply_reid_lock(sem_snap.reid_target_tid)
                        if new_lid is not None:
                            euro_pan.reset()
                            euro_tilt.reset()
                            last_locked_id = new_lid

            with mode_req_lock:
                cur_mode_state["framing_mode"] = framing_mode
                cur_mode_state["locked_id"] = tracker.locked_id

            active_boxes = tracker.get_active_track_boxes()
            now_sub = time.monotonic()
            if framing_mode == "speaker" and tracker.reid_enrolled and tracker.locked_id is not None:
                reid_urgent, overlap_armed, prev_live_count, audit_pending_until = _step_reid_crossover_latch(
                    now_sub, active_boxes, tracker.locked_id, overlap_armed, prev_live_count, audit_pending_until
                )
            else:
                reid_urgent = False
                overlap_armed = False
                prev_live_count = 0
                audit_pending_until = 0.0

            urgent_edge = reid_urgent and not prev_reid_urgent
            prev_reid_urgent = reid_urgent
            sem_submit_dt = (
                0.28
                if (framing_mode == "group" and sem_snap.hold_action is None and sem_snap.gesture_raw == "NONE")
                else 0.065
            )
            sem_manual_due = bool(sem_worker is not None and sem_worker.has_manual_request)
            if sem_worker is not None and (urgent_edge or sem_manual_due or (now_sub - last_sem_submit_t) >= sem_submit_dt):
                sem_worker.submit(main_bgr, active_boxes, framing_mode, tracker.locked_id, reid_urgent=reid_urgent)
                last_sem_submit_t = now_sub

            head_targets: list[tuple[list[float], tuple[float, float], float]] = []
            hub_anchor: tuple[float, float] | None = None
            border_crowded = False

            if framing_mode == "group":
                live_group_tracks = [t for t in tracks if not t[5]]
                if live_group_tracks:
                    weighted_anchors: list[tuple[float, float, float]] = []
                    person_boxes: list[list[float]] = []
                    for trk in live_group_tracks:
                        bx = [float(trk[0]), float(trk[1]), float(trk[2]), float(trk[3])]
                        w_i = float(trk[7]) if len(trk) > 7 else 1.0
                        pt, hbox = adaptive_head_anchor(bx, args.width, args.height)
                        head_targets.append((hbox, pt, w_i))
                        weighted_anchors.append((pt[0], pt[1], w_i))
                        person_boxes.append(bx)
                    hub_anchor, border_crowded = compute_group_hub_target(
                        weighted_anchors, person_boxes, args.width, args.height
                    )
                    if last_locked_id is None:
                        euro_pan.reset()
                        euro_tilt.reset()
                        last_locked_id = 1
                elif not tracks:
                    last_locked_id = None
            else:
                live_tracks = [t for t in tracks if not t[5]]
                if live_tracks and tracker.locked_id is not None:
                    primary = next((t for t in live_tracks if t[4] == tracker.locked_id), live_tracks[0])
                    if last_locked_id != primary[4]:
                        euro_pan.reset()
                        euro_tilt.reset()
                        last_locked_id = primary[4]
                    pt, hbox = adaptive_head_anchor(primary[:4], args.width, args.height)
                    head_targets.append((hbox, pt, 1.0))
                    hub_anchor = pt
                else:
                    last_locked_id = None

            cur_manual_mode = bool(servo and servo.manual_mode)
            if prev_manual_mode and not cur_manual_mode:
                euro_pan.reset()
                euro_tilt.reset()
                ff_pan_deg_s = 0.0
                ff_tilt_deg_s = 0.0
            prev_manual_mode = cur_manual_mode
            if cur_manual_mode:
                ff_pan_deg_s = 0.0
                ff_tilt_deg_s = 0.0
            elif hub_anchor is not None:
                # Smith-like vision+servo delay extrapolation + velocity feedforward on live primary track
                ctrl_u, ctrl_v = float(hub_anchor[0]), float(hub_anchor[1])
                raw_ff_x, raw_ff_y = 0.0, 0.0
                primary_tid: int | None = None
                if framing_mode == "speaker" and tracker.locked_id is not None:
                    primary_tid = int(tracker.locked_id)
                elif framing_mode == "group":
                    live_g = [t for t in tracks if not t[5]]
                    if len(live_g) == 1:
                        primary_tid = int(live_g[0][4])
                if primary_tid is not None:
                    p_trk = next((t for t in tracker.tracks if int(t.track_id) == primary_tid), None)
                    if p_trk is not None and p_trk.hits >= 3 and p_trk.time_since_update == 0 and not p_trk.is_occluded:
                        step_rate = max(12.0, min(60.0, pipeline_fps if pipeline_fps > 10.0 else float(args.fps)))
                        vx_s = float(p_trk.kf.x[4, 0]) * step_rate
                        vy_s = float(p_trk.kf.x[5, 0]) * step_rate
                        if math.hypot(vx_s, vy_s) >= 25.0:
                            tau_pred = min(0.065, max(0.0, (time.monotonic() - last_det_t_cap) + 0.020))
                            ctrl_u += max(-24.0, min(24.0, vx_s * tau_pred))
                            ctrl_v += max(-14.0, min(14.0, vy_s * tau_pred))
                            cand_ff_x = math.degrees(vx_s / max(1.0, cam_model.fx))
                            cand_ff_y = math.degrees(vy_s / max(1.0, cam_model.fy))
                            raw_ff_x = cand_ff_x if abs(cand_ff_x) >= 2.5 else 0.0
                            raw_ff_y = cand_ff_y if abs(cand_ff_y) >= 2.5 else 0.0
                ff_pan_deg_s = 0.70 * ff_pan_deg_s + 0.30 * raw_ff_x if raw_ff_x != 0.0 else (0.50 * ff_pan_deg_s)
                ff_tilt_deg_s = 0.70 * ff_tilt_deg_s + 0.30 * raw_ff_y if raw_ff_y != 0.0 else (0.50 * ff_tilt_deg_s)
                if abs(ff_pan_deg_s) < 0.5:
                    ff_pan_deg_s = 0.0
                if abs(ff_tilt_deg_s) < 0.5:
                    ff_tilt_deg_s = 0.0

                opt_x_deg, opt_y_deg = cam_model.pixel_to_angle_deg(ctrl_u, ctrl_v)
                filt_ex, dex = euro_pan.filter(opt_x_deg, t_cap)
                filt_ey, dey = euro_tilt.filter(opt_y_deg, t_cap)
                if servo:
                    servo.publish_optical_error(
                        filt_ex, dex, filt_ey, dey, time.monotonic(),
                        force_wake=border_crowded, ff_x=ff_pan_deg_s, ff_y=ff_tilt_deg_s,
                    )
            else:
                ff_pan_deg_s = 0.0
                ff_tilt_deg_s = 0.0
                if servo:
                    servo.hold_position()

            total_frames += 1
            now = time.monotonic()
            track_ts.append(now)
            pipeline_fps = _sliding_window_rate(track_ts, now, 2.0)
            ai_fps = _sliding_window_rate(ai_ts, now, 2.0)

            servo_state = servo.state_label if servo else "DISABLED"
            pan_d = round(servo.pan_deg, 1) if servo else args.pan_center
            tilt_d = round(servo.tilt_deg, 1) if servo else args.tilt_center
            duty_d = round(servo.duty_pct, 1) if servo else 0.0
            n_people = len(active_boxes)

            if (now - last_temp_t) >= 1.0:
                cached_temp_c = read_cpu_temp_c()
                last_temp_t = now

            cur_ai_res_str = f"{det_worker.active_in_hw[1]}x{det_worker.active_in_hw[0]}"
            need_stream_push = bool(stream) and ((now - last_stream_push_t) >= stream_push_interval)
            if show_preview or need_stream_push:
                cur_tracker_label = (
                    "FastTracker-CG+OC+OSNet"
                    if (framing_mode == "speaker" and sem_worker is not None)
                    else "FastTracker-CG+OC (Group)"
                )
                hud_prefix = f"Pipeline:{pipeline_fps:4.1f} FPS | AI:{ai_fps:4.1f} FPS | People:{n_people}"
                use_cap_banner = bool(cap_banner_text and now < cap_banner_until and cap_banner_until >= sem_snap.banner_until)
                eff_banner_text = cap_banner_text if use_cap_banner else sem_snap.banner_text
                eff_banner_until = cap_banner_until if use_cap_banner else sem_snap.banner_until
                hud_meta = {
                    "fps": pipeline_fps,
                    "pipeline_fps": pipeline_fps,
                    "ai_fps": ai_fps,
                    "effective_k": eff_k,
                    "model": model_name,
                    "ai_res": cur_ai_res_str,
                    "cam_res": cam_res_str,
                    "tracker": cur_tracker_label,
                    "framing_mode": framing_mode,
                    "locked_id": tracker.locked_id,
                    "reid_enrolled": tracker.reid_enrolled,
                    "reid_state": sem_snap.reid_state,
                    "reid_sim": sem_snap.reid_sim,
                    "semantic_enabled": sem_worker is not None,
                    "n_people": n_people,
                    "active_boxes": active_boxes,
                    "gesture_raw": sem_snap.gesture_raw,
                    "hold_gesture": sem_snap.hold_gesture,
                    "hold_action": sem_snap.hold_action,
                    "hold_elapsed": sem_snap.hold_elapsed,
                    "hold_target": sem_snap.hold_target,
                    "hold_progress": sem_snap.hold_progress,
                    "hold_paused": sem_snap.hold_paused,
                    "grace_rem": sem_snap.grace_rem,
                    "grace_sec": sem_snap.grace_sec,
                    "owner_tid": sem_snap.owner_tid,
                    "palm_center": sem_snap.palm_center,
                    "palm_size": sem_snap.palm_size,
                    "manual_mode": cur_manual_mode,
                    "banner_text": eff_banner_text,
                    "banner_until": eff_banner_until,
                }
                packet = (main_bgr, cached_detections, tracks, head_targets, hub_anchor, comfort_rect, hud_prefix, hud_meta)
                if need_stream_push:
                    last_stream_push_t = now
                    metrics = {
                        "fps": round(pipeline_fps, 1),
                        "pipeline_fps": round(pipeline_fps, 1),
                        "ai_fps": round(ai_fps, 1),
                        "model": model_name,
                        "ai_res": cur_ai_res_str,
                        "cam_res": cam_res_str,
                        "tracker": cur_tracker_label,
                        "fov_mode": "natural" if use_natural_fov else "wide",
                        "hfov_deg": round(eff_hfov, 1),
                        "vfov_deg": round(eff_vfov, 1),
                        "effective_k": eff_k,
                        "camera_backend": camera.active_backend,
                        "framing_mode": framing_mode,
                        "locked_id": tracker.locked_id,
                        "tracked_people": n_people,
                        "clahe": det_worker.clahe_active,
                        "lux": round(lux, 1),
                        "semantic_enabled": sem_worker is not None,
                        "reid_active": bool(framing_mode == "speaker" and tracker.reid_enrolled),
                        "reid_loaded": bool(sem_snap.reid_loaded),
                        "reid_enrolled": tracker.reid_enrolled,
                        "reid_state": sem_snap.reid_state,
                        "occ_state": sem_snap.occ_state,
                        "reid_sim": round(sem_snap.reid_sim, 3),
                        "reid_body_sim": round(sem_snap.reid_body_sim, 3),
                        "gesture_raw": sem_snap.gesture_raw,
                        "hold_gesture": sem_snap.hold_gesture,
                        "hold_action": sem_snap.hold_action,
                        "hold_elapsed": round(sem_snap.hold_elapsed, 2),
                        "hold_target": round(sem_snap.hold_target, 1),
                        "hold_progress": round(sem_snap.hold_progress, 3),
                        "hold_paused": sem_snap.hold_paused,
                        "grace_rem": round(sem_snap.grace_rem, 2),
                        "grace_sec": round(sem_snap.grace_sec, 1),
                        "banner_text": eff_banner_text,
                        "servo_enabled": bool(servo is not None),
                        "manual_mode": cur_manual_mode,
                        "servo_state": servo_state,
                        "pwm_relaxed": bool(servo.pwm_relaxed_pan and servo.pwm_relaxed_tilt) if servo else False,
                        "tilt_silent": bool(servo.pwm_relaxed_tilt) if servo else False,
                        "pan_deg": pan_d,
                        "tilt_deg": tilt_d,
                        "pan_min": round(float(args.pan_min), 1),
                        "pan_max": round(float(args.pan_max), 1),
                        "tilt_min": round(float(args.tilt_min), 1),
                        "tilt_max": round(float(args.tilt_max), 1),
                        "err_pan_deg": round(servo.err_pan, 2) if servo else 0.0,
                        "err_tilt_deg": round(servo.err_tilt, 2) if servo else 0.0,
                        "servo_duty_pct": duty_d,
                        "temp_c": round(cached_temp_c, 1),
                    }
                    stream.submit(packet, metrics)
                if show_preview:
                    vis = MjpegStream.draw_hud(
                        main_bgr, cached_detections, tracks, head_targets, hub_anchor, comfort_rect, hud_prefix,
                        out_wh=(args.stream_width, args.stream_height),
                        show_boxes=args.show_boxes,
                        hud_meta=hud_meta,
                    )
                    cv2.imshow("YOLO26 Active Tracking", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        break
                    if key == ord("c") and stream:
                        stream.save_capture()

            if (now - last_log) >= 2.0:
                temp_c = cached_temp_c
                z_val = stream.current_zoom if stream else 1.0
                print(
                    f"frames={total_frames} pipeline_fps={pipeline_fps:.1f} ai_fps={ai_fps:.1f} scale={cur_ai_res_str} k={eff_k} "
                    f"mode={framing_mode} lock={tracker.locked_id} reid={sem_snap.reid_state}({sem_snap.reid_sim:.2f}) "
                    f"people={n_people} zoom={z_val:.2f}x hand={sem_snap.gesture_raw} "
                    f"servo={servo_state}({pan_d:.1f},{tilt_d:.1f}) duty={duty_d:.0f}% temp={temp_c:.1f}C",
                    flush=True,
                )
                last_log = now

    finally:
        stop.set()
        frame_slot.close()
        if sem_worker is not None:
            sem_worker.close()
        camera.join(timeout=3)
        det_worker.join(timeout=3)
        if sem_worker is not None:
            sem_worker.join(timeout=3)
        if servo:
            servo.join(timeout=8.0)
        if stream:
            stream.close()
        if show_preview:
            cv2.destroyAllWindows()
        if camera.error:
            raise camera.error
        if det_worker.error:
            raise det_worker.error
        if servo and servo.error:
            raise servo.error
