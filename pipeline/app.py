"""Main 4-core tracking coordinator loop (pinned to Core 1) driving camera, detector, stream, and servo."""

from __future__ import annotations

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
from .detector import DetectorWorkerThread, select_fovea_target
from .servo import ServoThread
from .stream import MjpegStream
from .system import LatestSlot, parse_model_imgsz, pin_current_thread, read_cpu_temp_c


def main() -> None:
    args = parse_args()
    if args.kp < 0.6:
        args.kp = max(1.5, args.kp * 6.0)

    show_preview = args.show and bool(os.environ.get("DISPLAY"))
    if args.show and not show_preview:
        print("No X display is available; continuing without OpenCV desktop preview.", flush=True)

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

    is_group_mode = args.framing_mode == "group"
    min_area_px = max(64, int(round(0.00025 * args.width * args.height)))
    tracker = SpeakerFastTracker(
        det_thresh=args.det_thresh,
        new_track_thresh=max(args.det_thresh + 0.05, 0.40 if is_group_mode else 0.38),
        track_buffer=max(40, int(args.fps * 1.5)),
        min_box_area=min_area_px,
        min_hits=3 if is_group_mode else 2,
        frame_center=(cam_model.cx, cam_model.cy),
        kf_mode="constant_gain",
        multi_target=is_group_mode,
        coast_hold_frames=8,
    )

    det_worker = DetectorWorkerThread(
        model_path, args.ncnn_threads, args.conf, args.nms_iou,
        args.width, args.height, args.enable_clahe, stop, args.pin_cores,
    )
    det_worker.start()
    det_worker.ready.wait(timeout=12.0)
    if det_worker.error:
        raise det_worker.error
    print(f"[Model] Loaded NCNN FP16 '{model_name}' input={det_worker.in_hw[1]}x{det_worker.in_hw[0]}", flush=True)

    frame_slot = LatestSlot()
    camera = CameraCaptureThread(
        frame_slot, args.width, args.height, (lores_w, lores_h), args.fps,
        args.camera_backend, args.fov_mode, args.pin_cores,
    )
    camera.start()

    stream = (
        MjpegStream(
            args.stream_host, args.stream_port, args.stream_width, args.stream_height,
            args.stream_fps, args.stream_quality, args.auto_zoom, args.max_zoom, args.show_boxes, args.pin_cores,
        )
        if args.stream
        else None
    )
    if stream:
        stream.fov_mode = active_fov
        stream.fov_toggle_cb = camera.request_fov
        stream.start()
        print(f"[Stream] Live HD Auto-Zoom UI: http://<pi-ip>:{args.stream_port}/", flush=True)

    servo = ServoThread(args, pose_history, stop) if args.enable_servo else None
    if servo:
        servo.start()

    started = time.monotonic()
    last_log = started
    win_frames = 0
    total_frames = 0
    det_ms_ema = 0.0
    fovea_hits = 0

    cam_seq = 0
    res_seq = 0
    frames_since_det = 999
    empty_det_streak = 0
    fovea_cooldown = 0
    det_submit_count = 0
    prev_frame_servo: tuple[float, float] | None = None
    last_locked_id: int | None = None
    cached_detections: list = []
    discard_det_before_seq = 0

    try:
        while not stop.is_set():
            if args.max_seconds > 0 and (time.monotonic() - started) >= args.max_seconds:
                break

            cam_seq, item = frame_slot.get(cam_seq, timeout=0.5)
            if item is None:
                if camera.error:
                    raise camera.error
                if det_worker.error:
                    raise det_worker.error
                continue

            f_seq, t_cap, main_bgr, lores_bgr, lux, frame_fov = item

            # 0. Live FOV switch (web UI): rebuild lens geometry & reset image-space state
            if frame_fov != active_fov:
                active_fov, eff_hfov, eff_vfov, cam_model, comfort_rect = build_geometry(frame_fov, False)
                use_natural_fov = active_fov == "natural"
                tracker.tracks = []
                tracker.locked_id = None
                euro_pan.reset()
                euro_tilt.reset()
                last_locked_id = None
                prev_frame_servo = None
                cached_detections = []
                frames_since_det = 999
                discard_det_before_seq = f_seq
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

            # 3. Adaptive detector pacing + Proactive 720p Foveated Far-Range ROI & SAHI horizon scan
            base_k = max(1, args.frame_skip)
            has_targets = bool(tracker.tracks) if is_group_mode else (tracker.locked_id is not None)
            if fovea_cooldown > 0:
                fovea_cooldown -= 1
            if args.enable_fovea:
                fovea_xy, fovea_urgent = select_fovea_target(
                    tracker.tracks,
                    args.width,
                    args.height,
                    allow_proactive=(fovea_cooldown == 0),
                    empty_scan=(not has_targets and fovea_cooldown == 0 and (det_submit_count % 3 == 2)),
                )
            else:
                fovea_xy, fovea_urgent = None, False

            min_k = 2 if det_ms_ema > 22.0 else 1
            if not args.adaptive_skip:
                eff_k = base_k
            elif fovea_urgent:
                eff_k = min_k  # Immediately verify fading distant target in 720p native crop without saturating heavy models
            elif not has_targets:
                eff_k = min_k if empty_det_streak < 8 else (2 if empty_det_streak < 24 else max(3, base_k))
            else:
                servo_resting = (servo is None) or servo.state_label.startswith("REST")
                fast_motion = abs(euro_pan.velocity) > 10.0 or abs(euro_tilt.velocity) > 8.0
                if fast_motion:
                    eff_k = min_k
                elif servo_resting and abs(euro_pan.velocity) < 3.5:
                    eff_k = max(base_k, 3)
                else:
                    eff_k = base_k

            if frames_since_det >= eff_k and not det_worker.busy:
                det_lores = lores_bgr if lores_bgr is not None else main_bgr
                det_worker.submit(f_seq, t_cap, det_lores, main_bgr, lux=lux, fovea_xy=fovea_xy)
                det_submit_count += 1
                if fovea_xy is not None:
                    fovea_cooldown = 3
                frames_since_det = 0
                # Only wait inline if using a super-light <12ms model; for 320x576 (~25ms), pipeline asynchronously!
                if fresh_det is None and (0.0 < det_ms_ema <= 12.5):
                    res_seq, fresh_det = det_worker.wait_result(res_seq, timeout=0.013)
                    if fresh_det is not None and fresh_det[0] < discard_det_before_seq:
                        fresh_det = None

            frames_since_det += 1

            # 4. Update SpeakerFastTracker (ego-aligning 1-frame async detections) OR predict_only()
            if fresh_det is not None:
                _, det_t_cap, dets_xywh, det_ms, used_fovea = fresh_det
                if used_fovea and dets_xywh:
                    fovea_hits += 1
                det_ms_ema = det_ms if det_ms_ema <= 0 else (0.85 * det_ms_ema + 0.15 * det_ms)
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
            else:
                tracks = tracker.predict_only()

            # 5. Connect Yellow Head Anchors -> Group Midpoint Hub -> 1-Euro + 50 Hz SIMC IBVS PID
            head_targets: list[tuple[list[float], tuple[float, float], float]] = []
            hub_anchor: tuple[float, float] | None = None
            border_crowded = False

            if is_group_mode:
                if tracks:
                    weighted_anchors: list[tuple[float, float, float]] = []
                    person_boxes: list[list[float]] = []
                    for trk in tracks:
                        bx = [float(trk[0]), float(trk[1]), float(trk[2]), float(trk[3])]
                        w_i = float(trk[7]) if len(trk) > 7 else 1.0
                        pt, hbox = adaptive_head_anchor(bx, args.width, args.height)
                        head_targets.append((hbox, pt, w_i))
                        weighted_anchors.append((pt[0], pt[1], w_i))
                        if not trk[5]:
                            person_boxes.append(bx)
                    hub_anchor, border_crowded = compute_group_hub_target(
                        weighted_anchors, person_boxes, args.width, args.height
                    )
                    if last_locked_id is None:
                        euro_pan.reset()
                        euro_tilt.reset()
                        last_locked_id = 1
                else:
                    last_locked_id = None
            else:
                live_tracks = [t for t in tracks if not t[5]]
                if live_tracks and tracker.locked_id is not None:
                    primary = live_tracks[0]
                    if last_locked_id != primary[4]:
                        euro_pan.reset()
                        euro_tilt.reset()
                        last_locked_id = primary[4]
                    pt, hbox = adaptive_head_anchor(primary[:4], args.width, args.height)
                    head_targets.append((hbox, pt, 1.0))
                    hub_anchor = pt

            if hub_anchor is not None:
                opt_x_deg, opt_y_deg = cam_model.pixel_to_angle_deg(hub_anchor[0], hub_anchor[1])
                filt_ex, dex = euro_pan.filter(opt_x_deg, t_cap)
                filt_ey, dey = euro_tilt.filter(opt_y_deg, t_cap)
                if servo:
                    servo.publish_optical_error(filt_ex, dex, filt_ey, dey, time.monotonic(), force_wake=border_crowded)
            else:
                if servo:
                    servo.hold_position()

            total_frames += 1
            win_frames += 1
            now = time.monotonic()
            win_dt = now - last_log
            inst_fps = win_frames / max(1e-3, win_dt) if win_dt >= 0.25 else total_frames / max(1e-3, now - started)

            servo_state = servo.state_label if servo else "DISABLED"
            pan_d = round(servo.pan_deg, 1) if servo else args.pan_center
            tilt_d = round(servo.tilt_deg, 1) if servo else args.tilt_center
            duty_d = round(servo.duty_pct, 1) if servo else 0.0
            n_people = len(head_targets)

            if stream or show_preview:
                hud_prefix = (
                    f"FPS:{inst_fps:4.1f} | Det:{det_ms_ema:4.1f}ms | People:{n_people} | "
                    f"Servo:{servo_state}({pan_d:.0f},{tilt_d:.0f}) Duty:{duty_d:.0f}%"
                )
                packet = (main_bgr, cached_detections, tracks, head_targets, hub_anchor, comfort_rect, hud_prefix)
                if stream:
                    metrics = {
                        "fps": round(inst_fps, 1),
                        "avg_fps": round(total_frames / max(1e-3, now - started), 1),
                        "det_ms": round(det_ms_ema, 2),
                        "model": model_name,
                        "fov_mode": "natural" if use_natural_fov else "wide",
                        "hfov_deg": round(eff_hfov, 1),
                        "vfov_deg": round(eff_vfov, 1),
                        "effective_k": eff_k,
                        "camera_backend": camera.active_backend,
                        "framing_mode": args.framing_mode,
                        "tracked_people": n_people,
                        "fovea_recoveries": fovea_hits,
                        "clahe": det_worker.clahe_active,
                        "lux": round(lux, 1),
                        "servo_state": servo_state,
                        "pwm_relaxed": bool(servo.pwm_relaxed_pan and servo.pwm_relaxed_tilt) if servo else False,
                        "tilt_silent": bool(servo.pwm_relaxed_tilt) if servo else False,
                        "pan_deg": pan_d,
                        "tilt_deg": tilt_d,
                        "err_pan_deg": round(servo.err_pan, 2) if servo else 0.0,
                        "err_tilt_deg": round(servo.err_tilt, 2) if servo else 0.0,
                        "servo_duty_pct": duty_d,
                        "temp_c": round(read_cpu_temp_c(), 1),
                    }
                    stream.submit(packet, metrics)
                if show_preview:
                    vis = MjpegStream.draw_hud(
                        main_bgr, cached_detections, tracks, head_targets, hub_anchor, comfort_rect, hud_prefix,
                        out_wh=(args.stream_width, args.stream_height),
                        show_boxes=args.show_boxes,
                    )
                    cv2.imshow("YOLO26 RPi5 HD Active Tracking", vis)
                    if cv2.waitKey(1) == 27:
                        break

            if win_dt >= 2.0:
                temp_c = read_cpu_temp_c()
                z_val = stream.current_zoom if stream else 1.0
                print(
                    f"frames={total_frames} fps={win_frames / win_dt:.1f} (avg={total_frames / (now - started):.1f}) "
                    f"det_ms={det_ms_ema:.1f} k={eff_k} people={n_people} zoom={z_val:.2f}x "
                    f"fovea={fovea_hits} clahe={int(det_worker.clahe_active)} "
                    f"servo={servo_state}({pan_d:.1f},{tilt_d:.1f}) duty={duty_d:.0f}% temp={temp_c:.1f}C",
                    flush=True,
                )
                win_frames = 0
                last_log = now

    finally:
        stop.set()
        frame_slot.close()
        camera.join(timeout=3)
        det_worker.join(timeout=3)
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
