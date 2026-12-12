"""Async MediaPipe hand gesture recognition (5-finger Lock/Unlock, 2-finger Capture) and OSNet x0.25 body Re-ID."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)

from .system import LatestSlot, pin_current_thread

PALM_LANDMARK_IDS: tuple[int, ...] = (0, 5, 9, 13, 17, 1, 2)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _generate_mediapipe_palm_anchors() -> np.ndarray:
    """Generate the exact 2016 MediaPipe SSD palm anchor centers in normalized [0, 1] space."""
    anchors: list[np.ndarray] = []
    for grid_size, num_layers in ((24, 2), (12, 6)):
        coords = (np.arange(grid_size, dtype=np.float32) + 0.5) / float(grid_size)
        gx, gy = np.meshgrid(coords, coords)
        grid = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        anchors.append(np.repeat(grid, num_layers, axis=0))
    return np.vstack(anchors).astype(np.float32)


def _make_ort_session(model_path: Path, num_threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    avail = ort.get_available_providers()
    providers = (
        ["XnnpackExecutionProvider", "CPUExecutionProvider"]
        if "XnnpackExecutionProvider" in avail
        else ["CPUExecutionProvider"]
    )
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return interior angle ABC in degrees [0, 180]."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))


def _vec_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    """Return angle [0, 180] in degrees between two vectors."""
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm < 1e-6 or not np.isfinite(norm):
        return None
    return flat / norm


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, a[2] - a[0]) * max(1.0, a[3] - a[1])
    area_b = max(1.0, b[2] - b[0]) * max(1.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-7)


class MediaPipeHandRecognizer:
    """Pure ONNXRuntime MediaPipe Palm + 21-Keypoint Hand Pose recognizer with temporal ROI bypass."""

    PALM_INPUT_SIZE = 192
    HAND_INPUT_SIZE = 224

    def __init__(self, model_dir: Path, num_threads: int = 2) -> None:
        palm_path = model_dir / "palm_detection_mediapipe_2023feb.onnx"
        hand_path = model_dir / "handpose_estimation_mediapipe_2023feb.onnx"
        if not palm_path.is_file() or not hand_path.is_file():
            raise FileNotFoundError(f"Missing MediaPipe ONNX models in {model_dir}")

        self.palm_sess = _make_ort_session(palm_path, num_threads)
        self.hand_sess = _make_ort_session(hand_path, num_threads)
        self.palm_in_name = self.palm_sess.get_inputs()[0].name
        self.hand_in_name = self.hand_sess.get_inputs()[0].name
        self.anchors = _generate_mediapipe_palm_anchors()

        self._cached_palm: np.ndarray | None = None
        self._bypass_ticks = 0
        self.max_bypass_ticks = 12
        self._roi_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self.clahe_luma_thresh = 85.0
        self._roi_rr_idx = 0
        self._idle_scan_toggle = 0

        # Reducto-style ego-motion-invariant upper-body ROI motion gate for idle Palm SSD skipping
        self._prev_motion_patch: np.ndarray | None = None
        self._prev_motion_key: tuple[str, int] | None = None
        self._last_palm_scan_t = 0.0
        self.motion_thresh = 4.5
        self.idle_heartbeat_sec = 1.4
        self.skipped_idle_scans = 0
        self.executed_palm_scans = 0
        self.clahe_applied_count = 0

    def _maybe_clahe_small(self, img_bgr: np.ndarray) -> np.ndarray:
        """Apply mild Y-channel CLAHE on small Palm/HandPose crops (~0.10-0.18 ms) only when dim or backlit."""
        sample_g = img_bgr[::4, ::4, 1]
        nz = sample_g[sample_g > 4]
        if nz.size < 16:
            return img_bgr
        mean_luma = float(np.mean(nz))
        if mean_luma >= self.clahe_luma_thresh:
            bright_ratio = float(np.mean(nz > 235))
            dark_ratio = float(np.mean(nz < 55))
            if not (bright_ratio > 0.14 and dark_ratio > 0.25):
                return img_bgr
        yc = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        yc[:, :, 0] = self._roi_clahe.apply(yc[:, :, 0])
        self.clahe_applied_count += 1
        return cv2.cvtColor(yc, cv2.COLOR_YCrCb2BGR)

    def detect_palms(self, image_bgr: np.ndarray, score_thresh: float = 0.42, nms_thresh: float = 0.30) -> np.ndarray:
        """Detect palms via 192x192 letterboxed SSD ONNX; returns (M, 19) [x1,y1,x2,y2, 7x(x,y), score]."""
        h, w = image_bgr.shape[:2]
        if h < 8 or w < 8:
            return np.empty((0, 19), dtype=np.float32)

        # Zero-copy 2x stride view on 720p+ frames cuts resize memory traffic on Core 1 with identical 192x192 input
        if h >= 540 and w >= 960:
            src_img = image_bgr[::2, ::2]
            coord_mul = 2.0
            sh, sw = src_img.shape[:2]
        else:
            src_img = image_bgr
            coord_mul = 1.0
            sh, sw = h, w

        size = self.PALM_INPUT_SIZE
        ratio = min(float(size) / float(sh), float(size) / float(sw))
        rh = max(1, min(size, int(round(sh * ratio))))
        rw = max(1, min(size, int(round(sw * ratio))))
        resized = cv2.resize(src_img, (rw, rh), interpolation=cv2.INTER_LINEAR)
        resized = self._maybe_clahe_small(resized)

        pad_h = size - rh
        pad_w = size - rw
        left = pad_w // 2
        top = pad_h // 2
        padded = cv2.copyMakeBorder(
            resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(rgb[np.newaxis, :, :, :])

        raw_boxes, raw_scores = self.palm_sess.run(["Identity", "Identity_1"], {self.palm_in_name: blob})
        logits = np.clip(raw_scores[0, :, 0].astype(np.float64), -30.0, 30.0)
        scores = 1.0 / (1.0 + np.exp(-logits))

        valid_idx = np.where(scores >= score_thresh)[0]
        if len(valid_idx) == 0:
            return np.empty((0, 19), dtype=np.float32)

        scale = float(max(sw, sh))
        pad_x = float(left) / ratio
        pad_y = float(top) / ratio

        sub_scores = scores[valid_idx]
        sub_deltas = raw_boxes[0, valid_idx]
        sub_anchors = self.anchors[valid_idx]

        cxy = sub_deltas[:, 0:2] / float(size) + sub_anchors
        wh = sub_deltas[:, 2:4] / float(size)
        x1 = ((cxy[:, 0] - 0.5 * wh[:, 0]) * scale - pad_x) * coord_mul
        y1 = ((cxy[:, 1] - 0.5 * wh[:, 1]) * scale - pad_y) * coord_mul
        bw = np.maximum(1.0, wh[:, 0] * scale * coord_mul)
        bh = np.maximum(1.0, wh[:, 1] * scale * coord_mul)

        boxes_xywh = np.column_stack([x1, y1, bw, bh]).tolist()
        keep = cv2.dnn.NMSBoxes(boxes_xywh, sub_scores.tolist(), score_thresh, nms_thresh, top_k=20)
        if len(keep) == 0:
            return np.empty((0, 19), dtype=np.float32)

        keep_idx = np.asarray(keep, dtype=np.int64).reshape(-1)
        out_boxes = np.column_stack([x1[keep_idx], y1[keep_idx], x1[keep_idx] + bw[keep_idx], y1[keep_idx] + bh[keep_idx]])
        lm = (sub_deltas[keep_idx, 4:18].reshape(-1, 7, 2) / float(size)) + sub_anchors[keep_idx, None, :]
        lm[:, :, 0] = (lm[:, :, 0] * scale - pad_x) * coord_mul
        lm[:, :, 1] = (lm[:, :, 1] * scale - pad_y) * coord_mul
        out_scores = sub_scores[keep_idx, None].astype(np.float32)

        rows = np.concatenate([out_boxes.astype(np.float32), lm.reshape(-1, 14).astype(np.float32), out_scores], axis=1)
        order = np.argsort(-rows[:, 18])
        return rows[order]

    def _run_handpose_affine(
        self,
        image_bgr: np.ndarray,
        cx: float,
        cy: float,
        base_side: float,
        angle: float,
        shift_y: float,
        scale: float,
    ) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray] | None:
        """Warp square hand ROI directly to 224x224 and evaluate HandPose ONNX."""
        crop_side = max(16.0, float(base_side) * float(scale))
        sc = float(self.HAND_INPUT_SIZE) / crop_side
        mat = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle), 1.0)
        mat[0] *= sc
        mat[1] *= sc
        mat[0, 2] += 112.0 - sc * float(cx)
        mat[1, 2] += 112.0 - sc * (float(cy) + float(shift_y) * float(base_side))

        crop_bgr = cv2.warpAffine(
            image_bgr, mat, (self.HAND_INPUT_SIZE, self.HAND_INPUT_SIZE),
            flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0),
        )
        crop_bgr = self._maybe_clahe_small(crop_bgr)
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray((rgb.astype(np.float32) * (1.0 / 255.0))[np.newaxis, :, :, :])
        lm_raw, conf_arr, hand_arr, world_raw = self.hand_sess.run(
            ["Identity", "Identity_1", "Identity_2", "Identity_3"], {self.hand_in_name: blob}
        )
        conf = float(conf_arr[0, 0])
        if not math.isfinite(conf):
            return None
        return lm_raw, conf, float(hand_arr[0, 0]), world_raw, mat

    def estimate_hand(self, image_bgr: np.ndarray, palm_19: np.ndarray, conf_thresh: float = 0.50) -> dict | None:
        """Align square hand ROI (with wider fallback for closed fists), run HandPose ONNX, and unproject."""
        palm_bbox = palm_19[0:4].reshape(2, 2).astype(np.float32)
        palm_lm = palm_19[4:18].reshape(7, 2).astype(np.float32)
        bw = float(palm_bbox[1, 0] - palm_bbox[0, 0])
        bh = float(palm_bbox[1, 1] - palm_bbox[0, 1])
        base_side = max(12.0, bw, bh)
        cx = 0.5 * float(palm_bbox[0, 0] + palm_bbox[1, 0])
        cy = 0.5 * float(palm_bbox[0, 1] + palm_bbox[1, 1])

        p1, p2 = palm_lm[0], palm_lm[2]
        radians = (math.pi * 0.5) - math.atan2(-(float(p2[1]) - float(p1[1])), float(p2[0]) - float(p1[0]))
        radians = radians - 2.0 * math.pi * math.floor((radians + math.pi) / (2.0 * math.pi))
        angle = math.degrees(radians)

        best = self._run_handpose_affine(image_bgr, cx, cy, base_side, angle, shift_y=-0.38, scale=3.0)
        # Only run wide 3.6x retry for borderline hands [0.28..0.60); skip wasted 27ms 2nd pass on background FPs
        if best is not None and 0.28 <= best[1] < 0.60:
            wide = self._run_handpose_affine(image_bgr, cx, cy, base_side, angle, shift_y=-0.28, scale=3.6)
            if wide is not None and wide[1] > best[1]:
                best = wide

        if best is None or best[1] < conf_thresh:
            return None

        lm_raw, conf, handedness, world_raw, mat = best
        lm = lm_raw[0].reshape(21, 3).astype(np.float32)
        world = world_raw[0].reshape(21, 3).astype(np.float32)
        if not np.all(np.isfinite(lm[:, :2])) or not np.all(np.isfinite(world)):
            return None

        inv_mat = cv2.invertAffineTransform(mat)
        pts2d_h = np.c_[lm[:, :2], np.ones(21, dtype=np.float32)]
        pts2d = (pts2d_h @ inv_mat.T).astype(np.float32)

        rot2 = cv2.getRotationMatrix2D((0.0, 0.0), angle, 1.0)[:, :2]
        rot_world = np.c_[world[:, :2] @ rot2, world[:, 2]].astype(np.float32)

        bx1, by1 = np.amin(pts2d, axis=0)
        bx2, by2 = np.amax(pts2d, axis=0)
        palm_center = (float(np.mean(pts2d[[0, 5, 9, 13, 17], 0])), float(np.mean(pts2d[[0, 5, 9, 13, 17], 1])))
        palm_size = float(math.hypot(float(pts2d[9, 0] - pts2d[0, 0]), float(pts2d[9, 1] - pts2d[0, 1])))
        return {
            "bbox": [float(bx1), float(by1), float(bx2), float(by2)],
            "landmarks_2d": pts2d,
            "world_3d": rot_world,
            "handedness": handedness,
            "conf": conf,
            "palm_center": palm_center,
            "palm_size": palm_size,
        }

    @staticmethod
    def _hand_to_palm_row(hand: dict) -> np.ndarray:
        lm2d = hand["landmarks_2d"]
        palm_pts = lm2d[list(PALM_LANDMARK_IDS)]
        p_cx = float(np.mean(palm_pts[:, 0]))
        p_cy = float(np.mean(palm_pts[:, 1]))
        h_span = np.amax(lm2d, axis=0) - np.amin(lm2d, axis=0)
        p_span = np.amax(palm_pts, axis=0) - np.amin(palm_pts, axis=0)
        side = max(24.0, float(p_span[0]), float(p_span[1]), 0.55 * float(max(h_span[0], h_span[1])))
        p_min = np.array([p_cx - 0.5 * side, p_cy - 0.5 * side], dtype=np.float32)
        p_max = np.array([p_cx + 0.5 * side, p_cy + 0.5 * side], dtype=np.float32)
        return np.r_[p_min, p_max, palm_pts.reshape(-1), float(hand["conf"])].astype(np.float32)

    def reset_cache(self, clear_motion: bool = False) -> None:
        self._cached_palm = None
        self._bypass_ticks = 0
        if clear_motion:
            self._prev_motion_patch = None
            self._prev_motion_key = None

    def _check_motion_gate(
        self,
        image_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]] | None,
        locked_id: int | None,
        now: float,
    ) -> bool:
        """Reducto-inspired ego-motion-invariant upper-body ROI diff gate to skip idle Palm SSD scans."""
        h, w = image_bgr.shape[:2]
        live = [t for t in (active_tracks or []) if not t[3]]
        chosen = None
        if live:
            if locked_id is not None:
                chosen = next((t for t in live if int(t[0]) == int(locked_id)), None)
            if chosen is None:
                cx_ref, cy_ref = 0.5 * w, 0.5 * h
                chosen = min(
                    live,
                    key=lambda t: (0.5 * (t[1][0] + t[1][2]) - cx_ref) ** 2 + (0.5 * (t[1][1] + t[1][3]) - cy_ref) ** 2,
                )

        if chosen is not None:
            x1, y1, x2, y2 = [float(v) for v in chosen[1]]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            rx1 = max(0, int(round(x1 - 0.45 * bw)))
            rx2 = min(w, int(round(x2 + 0.45 * bw)))
            ry1 = max(0, int(round(y1 - 0.25 * bh)))
            ry2 = min(h, int(round(y1 + 0.65 * bh)))
            if (rx2 - rx1) >= 24 and (ry2 - ry1) >= 24:
                roi_g = image_bgr[ry1:ry2:2, rx1:rx2:2, 1]
                cur_patch = cv2.resize(roi_g, (48, 48), interpolation=cv2.INTER_AREA)
                cur_key = ("roi", int(chosen[0]))
            else:
                cur_patch = cv2.resize(image_bgr[::4, ::4, 1], (64, 36), interpolation=cv2.INTER_AREA)
                cur_key = ("full", 0)
        else:
            cur_patch = cv2.resize(image_bgr[::4, ::4, 1], (64, 36), interpolation=cv2.INTER_AREA)
            cur_key = ("full", 0)

        prev_patch = self._prev_motion_patch
        prev_key = self._prev_motion_key
        self._prev_motion_patch = cur_patch
        self._prev_motion_key = cur_key

        if (
            prev_patch is not None
            and prev_key == cur_key
            and prev_patch.shape == cur_patch.shape
            and (now - self._last_palm_scan_t) < self.idle_heartbeat_sec
        ):
            # 4x4 spatial cell averaging cancels dark ISO pixel noise (~12x) while staying sensitive to a localized hand lift
            gh, gw = cur_patch.shape
            cur_grid = cur_patch.astype(np.float32).reshape(4, gh // 4, 4, gw // 4).mean(axis=(1, 3))
            prev_grid = prev_patch.astype(np.float32).reshape(4, gh // 4, 4, gw // 4).mean(axis=(1, 3))
            motion = float(np.max(np.abs(cur_grid - prev_grid)))
            luma_scale = max(0.45, min(1.0, float(np.mean(cur_patch)) / 90.0))
            if motion < (self.motion_thresh * luma_scale):
                self.skipped_idle_scans += 1
                return False

        self._last_palm_scan_t = now
        self.executed_palm_scans += 1
        return True

    @staticmethod
    def _is_distinct_hand(existing: list[dict], cand: dict) -> bool:
        cx, cy = cand["palm_center"]
        csz = float(cand["palm_size"])
        for h in existing:
            hx, hy = h["palm_center"]
            min_dist = 0.70 * max(24.0, float(h["palm_size"]), csz)
            if math.hypot(cx - hx, cy - hy) < min_dist:
                return False
        return True

    def _collect_gestures(
        self,
        image_bgr: np.ndarray,
        palms: np.ndarray,
        open_hands: list[dict],
        peace_hands: list[dict],
        max_hands: int = 2,
        offset_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        ox, oy = offset_xy
        # Dynamic num_hands palm cap: top-1 palm in single-hand mode, top-2 when checking TWO_PALMS
        max_palms = 2 if max_hands >= 2 else 1
        for palm in palms[:max_palms]:
            if ox != 0.0 or oy != 0.0:
                palm_full = palm.copy()
                palm_full[0] += ox
                palm_full[1] += oy
                palm_full[2] += ox
                palm_full[3] += oy
                palm_full[4:18:2] += ox
                palm_full[5:18:2] += oy
            else:
                palm_full = palm
            hand = self.estimate_hand(image_bgr, palm_full, conf_thresh=0.55)
            if hand is None:
                continue
            gesture = classify_hand_gesture(hand["landmarks_2d"], hand["world_3d"])
            if gesture == "OPEN_PALM":
                if self._is_distinct_hand(open_hands, hand) and len(open_hands) < max_hands:
                    open_hands.append(hand)
                    if len(open_hands) >= max_hands:
                        break
            elif gesture == "PEACE_SIGN":
                if self._is_distinct_hand(peace_hands, hand) and len(peace_hands) < max_hands:
                    peace_hands.append(hand)
                    if max_hands == 1:
                        break

    def _search_person_roi(
        self,
        image_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]],
        locked_id: int | None,
        max_hands: int = 2,
    ) -> tuple[list[dict], list[dict]]:
        """Run one person-guided upper-body ROI palm search per tick for medium/far/dim targets."""
        h, w = image_bgr.shape[:2]
        live = [t for t in active_tracks if not t[3]]
        dim_scene = float(image_bgr[::16, ::16, 1].mean()) < self.clahe_luma_thresh
        cands = [t for t in live if dim_scene or (t[1][2] - t[1][0]) < 0.78 * w or (t[1][3] - t[1][1]) < 0.88 * h]
        if not cands:
            return [], []

        chosen = None
        if locked_id is not None:
            chosen = next((t for t in cands if int(t[0]) == int(locked_id)), None)
        if chosen is None:
            idx = self._roi_rr_idx % len(cands)
            chosen = cands[idx]
            self._roi_rr_idx += 1

        x1, y1, x2, y2 = [float(v) for v in chosen[1]]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        rx1 = max(0, int(round(x1 - 0.55 * bw)))
        rx2 = min(w, int(round(x2 + 0.55 * bw)))
        ry1 = max(0, int(round(y1 - 0.28 * bh)))
        ry2 = min(h, int(round(y1 + 0.68 * bh)))
        rw, rh = rx2 - rx1, ry2 - ry1
        max_area_frac = 0.96 if dim_scene else 0.85
        if rw < 48 or rh < 48 or (rw * rh) >= max_area_frac * float(w * h):
            return [], []

        roi_bgr = image_bgr[ry1:ry2, rx1:rx2]
        # detect_palms() applies single-pass Auto-CLAHE on the resized 192x192 crop (avoids double-CLAHE noise)
        roi_palms = self.detect_palms(roi_bgr, score_thresh=0.35, nms_thresh=0.30)
        if len(roi_palms) == 0:
            return [], []

        open_hands: list[dict] = []
        peace_hands: list[dict] = []
        self._collect_gestures(
            image_bgr, roi_palms, open_hands, peace_hands, max_hands=max_hands, offset_xy=(float(rx1), float(ry1))
        )
        return open_hands, peace_hands

    def detect_hands(
        self,
        image_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]] | None = None,
        locked_id: int | None = None,
        check_two_palms: bool = False,
        light_idle: bool = False,
    ) -> tuple[dict | None, str, dict | None]:
        """Run temporal-bypassed + Person-Guided ROI hand recognition; returns (hand1, gesture, hand2)."""
        bypass_limit = 4 if check_two_palms else self.max_bypass_ticks
        if self._cached_palm is not None and self._bypass_ticks < bypass_limit:
            hand = self.estimate_hand(image_bgr, self._cached_palm, conf_thresh=0.55)
            if hand is not None:
                gesture = classify_hand_gesture(hand["landmarks_2d"], hand["world_3d"])
                if gesture != "NONE":
                    self._cached_palm = self._hand_to_palm_row(hand)
                    self._bypass_ticks += 1
                    return hand, gesture, None
            self.reset_cache()

        req_hands = 2 if check_two_palms else 1
        open_hands: list[dict] = []
        peace_hands: list[dict] = []
        if light_idle:
            if not self._check_motion_gate(image_bgr, active_tracks, locked_id, time.monotonic()):
                return None, "NONE", None
            self._idle_scan_toggle ^= 1
            if self._idle_scan_toggle == 1 and active_tracks:
                roi_open, roi_peace = self._search_person_roi(image_bgr, active_tracks, locked_id, max_hands=req_hands)
                open_hands.extend(roi_open[:req_hands])
                peace_hands.extend(roi_peace[:req_hands])
            else:
                palms = self.detect_palms(image_bgr, score_thresh=0.38, nms_thresh=0.30)
                self._collect_gestures(image_bgr, palms, open_hands, peace_hands, max_hands=req_hands)
        else:
            self._last_palm_scan_t = time.monotonic()
            self.executed_palm_scans += 1
            palms = self.detect_palms(image_bgr, score_thresh=0.38, nms_thresh=0.30)
            self._collect_gestures(image_bgr, palms, open_hands, peace_hands, max_hands=req_hands)

            if active_tracks and ((len(open_hands) == 0 and len(peace_hands) == 0) or (check_two_palms and len(open_hands) < 2)):
                roi_open, roi_peace = self._search_person_roi(image_bgr, active_tracks, locked_id, max_hands=req_hands)
                for rh in roi_open:
                    if self._is_distinct_hand(open_hands, rh):
                        open_hands.append(rh)
                        if len(open_hands) >= req_hands:
                            break
                for ph in roi_peace:
                    if self._is_distinct_hand(peace_hands, ph) and len(peace_hands) < req_hands:
                        peace_hands.append(ph)

        if len(open_hands) >= 2:
            self._cached_palm = self._hand_to_palm_row(open_hands[0])
            self._bypass_ticks = 0
            return open_hands[0], "TWO_PALMS", open_hands[1]

        if len(open_hands) == 1:
            self._cached_palm = self._hand_to_palm_row(open_hands[0])
            self._bypass_ticks = 0
            return open_hands[0], "OPEN_PALM", None

        if len(peace_hands) >= 1:
            self._cached_palm = self._hand_to_palm_row(peace_hands[0])
            self._bypass_ticks = 0
            return peace_hands[0], "PEACE_SIGN", None

        self.reset_cache()
        return None, "NONE", None


def classify_hand_gesture(landmarks_2d: np.ndarray, world_3d: np.ndarray | None = None) -> str:
    """Classify 21 hand landmarks into 'OPEN_PALM' (5 straight fanned upright fingers), 'PEACE_SIGN', or 'NONE'."""
    lm2d = np.asarray(landmarks_2d, dtype=np.float32)
    if lm2d.ndim != 2 or lm2d.shape[0] != 21 or lm2d.shape[1] < 2:
        return "NONE"
    pts = world_3d if (world_3d is not None and float(np.linalg.norm(world_3d[9] - world_3d[0])) > 1e-4) else lm2d
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape != (21, 3) and pts.shape != (21, 2):
        return "NONE"

    palm_sz_2d = float(math.hypot(float(lm2d[9, 0] - lm2d[0, 0]), float(lm2d[9, 1] - lm2d[0, 1])))
    wrist = pts[0]
    palm_size = float(np.linalg.norm(pts[9] - wrist))
    if palm_size < 1e-5:
        return "NONE"

    ext: list[bool] = []
    curled: list[bool] = []
    d_tips: list[float] = []
    pip_angs: list[float] = []
    dip_angs: list[float] = []
    r_tips: list[float] = []
    r_pips: list[float] = []
    seg_lens: list[float] = []
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        pip_ang = _joint_angle_deg(pts[mcp], pts[pip], pts[dip])
        dip_ang = _joint_angle_deg(pts[pip], pts[dip], pts[tip])
        d_mcp = float(np.linalg.norm(pts[mcp] - wrist))
        d_pip = float(np.linalg.norm(pts[pip] - wrist))
        d_tip = float(np.linalg.norm(pts[tip] - wrist))
        r_tip = d_tip / max(1e-6, d_mcp)
        r_pip = d_tip / max(1e-6, d_pip)
        seg_len = float(np.linalg.norm(pts[tip] - pts[mcp])) / palm_size
        is_ext = pip_ang >= 130.0 and dip_ang >= 122.0 and r_tip >= 1.35 and r_pip >= 1.05
        is_curled = (not is_ext) and (r_tip <= 1.32) and (pip_ang <= 125.0 or dip_ang <= 118.0 or r_pip <= 1.02)
        ext.append(is_ext)
        curled.append(is_curled)
        d_tips.append(d_tip)
        pip_angs.append(pip_ang)
        dip_angs.append(dip_ang)
        r_tips.append(r_tip)
        r_pips.append(r_pip)
        seg_lens.append(seg_len)

    if all(ext):
        # 1. Minimum scale
        if palm_sz_2d < 26.0:
            return "NONE"
        # 2. Upright raised orientation (rejects horizontal typing/mouse hands & downward hands)
        mean_tip_x = float(np.mean(lm2d[[8, 12, 16, 20], 0]))
        mean_tip_y = float(np.mean(lm2d[[8, 12, 16, 20], 1]))
        dx_2d = abs(mean_tip_x - float(lm2d[0, 0]))
        dy_up_2d = float(lm2d[0, 1]) - mean_tip_y
        if dy_up_2d < 0.65 * palm_sz_2d or dy_up_2d < 0.70 * dx_2d:
            return "NONE"
        if float(lm2d[4, 1]) > float(lm2d[0, 1]) + 0.10 * palm_sz_2d:
            return "NONE"
        # 3. Strict straightness & sufficient finger length for all 4 main fingers
        for i in range(4):
            if pip_angs[i] < 145.0 or dip_angs[i] < 135.0 or r_tips[i] < 1.50 or r_pips[i] < 1.12:
                return "NONE"
        if seg_lens[0] < 0.58 or seg_lens[1] < 0.58 or seg_lens[2] < 0.58 or seg_lens[3] < 0.44:
            return "NONE"
        # 4. Strict 5th finger (thumb) straight & extended outward
        thumb_mcp_ang = _joint_angle_deg(pts[1], pts[2], pts[3])
        thumb_ip_ang = _joint_angle_deg(pts[2], pts[3], pts[4])
        thumb_len = float(np.linalg.norm(pts[4] - pts[2])) / palm_size
        if thumb_mcp_ang < 138.0 or thumb_ip_ang < 138.0 or thumb_len < 0.46:
            return "NONE"
        if (
            float(np.linalg.norm(pts[4] - pts[5])) / palm_size < 0.50
            or float(np.linalg.norm(pts[4] - pts[9])) / palm_size < 0.80
            or float(np.linalg.norm(pts[4] - pts[17])) / palm_size < 1.05
            or float(np.linalg.norm(pts[4] - pts[8])) / palm_size < 0.65
        ):
            return "NONE"
        # 5. Fanned out in 5 directions (angular + fingertip spread)
        v_thumb = pts[4] - pts[2]
        v_idx = pts[8] - pts[5]
        v_pinky = pts[20] - pts[17]
        if (
            _vec_angle_deg(v_thumb, v_pinky) < 48.0
            or _vec_angle_deg(v_thumb, v_idx) < 18.0
            or _vec_angle_deg(v_idx, v_pinky) < 16.0
        ):
            return "NONE"
        if (
            float(np.linalg.norm(pts[8] - pts[12])) / palm_size < 0.24
            or float(np.linalg.norm(pts[12] - pts[16])) / palm_size < 0.22
            or float(np.linalg.norm(pts[16] - pts[20])) / palm_size < 0.22
            or float(np.linalg.norm(pts[8] - pts[20])) / palm_size < 0.85
            or float(np.linalg.norm(pts[4] - pts[20])) / palm_size < 1.45
        ):
            return "NONE"
        return "OPEN_PALM"

    # Peace-Sign ("2"): index + middle upright & straight, ring + pinky curled tightly, thumb not stretched wide out
    if ext[0] and ext[1] and curled[2] and curled[3]:
        mean_two_y = 0.5 * (float(lm2d[8, 1]) + float(lm2d[12, 1]))
        if mean_two_y >= float(lm2d[0, 1]) - 0.15 * max(12.0, palm_sz_2d):
            return "NONE"
        if min(d_tips[0], d_tips[1]) < 1.22 * max(1e-5, d_tips[2], d_tips[3]):
            return "NONE"
        thumb_mcp_ang = _joint_angle_deg(pts[1], pts[2], pts[3])
        thumb_ip_ang = _joint_angle_deg(pts[2], pts[3], pts[4])
        d_t_mid = float(np.linalg.norm(pts[4] - pts[9])) / palm_size
        d_t_rpip = float(np.linalg.norm(pts[4] - pts[14])) / palm_size
        if thumb_mcp_ang >= 150.0 and thumb_ip_ang >= 150.0 and d_t_mid >= 0.88 and d_t_rpip >= 0.90:
            return "NONE"
        return "PEACE_SIGN"

    return "NONE"


def match_hand_to_track(
    palm_xy: tuple[float, float],
    active_tracks: list[tuple[int, list[float], float, bool]],
) -> int | None:
    """Associate a raised palm (px, py) with the person track owning it."""
    if not active_tracks:
        return None
    live = [t for t in active_tracks if not t[3]]
    candidates = live if live else active_tracks
    px, py = float(palm_xy[0]), float(palm_xy[1])

    best_tid: int | None = None
    best_cost = float("inf")
    for tid, bx, _score, _lost in candidates:
        x1, y1, x2, y2 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        ex1, ey1 = x1 - 0.50 * bw, y1 - 0.40 * bh
        ex2, ey2 = x2 + 0.50 * bw, y2 + 0.10 * bh
        if ex1 <= px <= ex2 and ey1 <= py <= ey2:
            torso_x = 0.5 * (x1 + x2)
            torso_y = y1 + 0.30 * bh
            cost = math.hypot(px - torso_x, py - torso_y) / max(bw, 0.5 * bh)
            if cost < best_cost:
                best_cost = cost
                best_tid = int(tid)

    if best_tid is not None:
        return best_tid

    # Close-range webcam fallback when a lone person extends an arm wide outside box bounds
    if len(candidates) == 1:
        tid, bx, _score, _lost = candidates[0]
        bw = max(1.0, bx[2] - bx[0])
        bh = max(1.0, bx[3] - bx[1])
        cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
        if math.hypot(px - cx, py - cy) <= 1.35 * max(bw, bh):
            return int(tid)
    return None


class OSNetReIDEngine:
    """Lightweight OSNet x0.25 body appearance Re-ID extractor (512-D L2-normalized embedding)."""

    def __init__(self, model_dir: Path, num_threads: int = 2) -> None:
        osnet_path = model_dir / "osnet_x0_25_msmt17.onnx"
        if not osnet_path.is_file():
            raise FileNotFoundError(f"Missing Re-ID model: {osnet_path}")

        self.osnet_sess = _make_ort_session(osnet_path, num_threads)
        self.osnet_in_name = self.osnet_sess.get_inputs()[0].name
        self.osnet_out_name = self.osnet_sess.get_outputs()[0].name

    def extract_body(self, frame_bgr: np.ndarray, bbox: list[float]) -> np.ndarray | None:
        """Extract 512-D L2-normalized OSNet appearance embedding from person crop."""
        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 1, int(round(bbox[0]))))
        y1 = max(0, min(h - 1, int(round(bbox[1]))))
        x2 = max(0, min(w, int(round(bbox[2]))))
        y2 = max(0, min(h, int(round(bbox[3]))))
        if (x2 - x1) < 16 or (y2 - y1) < 24:
            return None

        crop = frame_bgr[y1:y2, x1:x2]
        resized = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        normed = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        blob = np.ascontiguousarray(np.transpose(normed, (2, 0, 1))[np.newaxis, :, :, :])
        emb = self.osnet_sess.run([self.osnet_out_name], {self.osnet_in_name: blob})[0]
        return _l2_normalize(emb)


class SpeakerIdentityGallery:
    """Immutable Anchor Gallery + Quality-Gated dynamic slots for OSNet body speaker Re-ID."""

    def __init__(self) -> None:
        self.anchor_body: np.ndarray | None = None
        self.dyn_bodies: deque[np.ndarray] = deque(maxlen=6)
        self.enrolled = False
        self.enrolled_at = 0.0
        self.last_refresh_at = 0.0

    def enroll(self, body_vec: np.ndarray | None, now: float) -> bool:
        self.dyn_bodies.clear()
        self.anchor_body = body_vec
        self.enrolled = body_vec is not None
        self.enrolled_at = now
        self.last_refresh_at = now
        return self.enrolled

    def clear(self) -> None:
        self.anchor_body = None
        self.dyn_bodies.clear()
        self.enrolled = False
        self.enrolled_at = 0.0
        self.last_refresh_at = 0.0

    def maybe_refresh(
        self,
        body_vec: np.ndarray | None,
        now: float,
        isolated_track: bool = False,
        verified_ok: bool = True,
    ) -> None:
        if not self.enrolled or not verified_ok or body_vec is None:
            return
        self.last_refresh_at = now
        if self.anchor_body is None:
            self.anchor_body = body_vec
            return
        body_anchor_sim = float(np.dot(body_vec, self.anchor_body))
        body_gal_sim = max(float(np.dot(body_vec, r)) for r in (self.anchor_body, *self.dyn_bodies))
        if body_anchor_sim >= 0.65 or (
            isolated_track and body_gal_sim >= 0.65 and body_anchor_sim >= 0.50
        ):
            self.dyn_bodies.append(body_vec)

    def score(self, body_vec: np.ndarray | None) -> tuple[float, float | None, bool]:
        """Compute calibrated similarity [0, 1] and binary identity verification decision."""
        if not self.enrolled or body_vec is None or self.anchor_body is None:
            return 0.0, None, False
        refs = [self.anchor_body, *self.dyn_bodies]
        body_sim = max(float(np.dot(body_vec, r)) for r in refs)
        body_n = max(0.0, min(1.0, (body_sim - 0.35) / 0.50))
        return float(body_n), float(body_sim), bool(body_sim >= 0.62)


@dataclass(frozen=True)
class SemanticSnapshot:
    enabled: bool = False
    gesture_raw: str = "NONE"
    hold_gesture: str | None = None
    hold_action: str | None = None
    hold_elapsed: float = 0.0
    hold_target: float = 3.0
    hold_progress: float = 0.0
    hold_paused: bool = False
    grace_rem: float = 0.0
    grace_sec: float = 1.0
    cooldown_rem: float = 0.0
    owner_tid: int | None = None
    palm_center: tuple[float, float] | None = None
    palm_size: float = 0.0
    hand_conf: float = 0.0
    reid_loaded: bool = False
    enrolled: bool = False
    has_body_anchor: bool = False
    reid_state: str = "IDLE"
    reid_sim: float = 0.0
    reid_body_sim: float = 0.0
    command_seq: int = 0
    command_type: str | None = None
    command_tid: int | None = None
    reid_seq: int = 0
    reid_target_tid: int | None = None
    audit_seq: int = 0
    occ_state: str = "NONE"
    banner_text: str = ""
    banner_until: float = 0.0
    sem_ms: float = 0.0
    hand_ms: float = 0.0
    reid_ms: float = 0.0


class SemanticWorkerThread(threading.Thread):
    """Async MediaPipe Gesture (Pause-Grace FSM: Lock/Unlock + Peace-Sign Capture) + OSNet x0.25 Re-ID worker thread."""

    def __init__(
        self,
        model_dir: Path,
        stop: threading.Event,
        hold_sec: float = 3.0,
        capture_hold_sec: float = 2.0,
        grace_sec: float = 1.0,
        cooldown_sec: float = 2.5,
        group_hand_hz: float = 3.0,
        num_threads: int = 2,
        pin_cores: bool = True,
    ) -> None:
        super().__init__(name="semantic-worker", daemon=True)
        self.model_dir = Path(model_dir)
        self.stop = stop
        self.hold_sec = max(0.5, float(hold_sec))
        self.capture_hold_sec = max(0.5, float(capture_hold_sec))
        self.grace_sec = max(0.2, float(grace_sec))
        self.cooldown_sec = max(0.5, float(cooldown_sec))
        self.group_idle_interval = 1.0 / max(1.0, float(group_hand_hz))
        self.num_threads = max(1, int(num_threads))
        self.pin_cores = pin_cores

        self._slot = LatestSlot()
        self._snap_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._snapshot = SemanticSnapshot(enabled=True, hold_target=self.hold_sec, grace_sec=self.grace_sec)
        self._unlock_requested = threading.Event()
        self._reset_hand_cache_req = threading.Event()
        self._manual_lock_req: tuple[str, int | None] | None = None
        self.ready = threading.Event()
        self.error: Exception | None = None

        self._hand_rec: MediaPipeHandRecognizer | None = None
        self._reid_engine: OSNetReIDEngine | None = None
        self.gallery = SpeakerIdentityGallery()

        # Hold FSM state (pause-grace active accumulator)
        self._hold_gesture: str | None = None
        self._hold_action: str | None = None
        self._hold_accum = 0.0
        self._hold_last_seen = 0.0
        self._hold_paused = False
        self._hold_anchor_xy: tuple[float, float] | None = None
        self._hold_last_palm_size = 60.0
        self._hold_owner_tid: int | None = None
        self._cooldown_until = 0.0

        # Command & Re-ID confirmation state
        self._command_seq = 0
        self._command_type: str | None = None
        self._command_tid: int | None = None
        self._reid_seq = 0
        self._reid_target_tid: int | None = None
        self._audit_seq = 0
        self._impostor_strikes = 0
        self._occ_state = "NONE"
        self._enrolled_canonical_tid: int | None = None
        self._locked_missing_since: float | None = None
        self._reid_confirm_tid: int | None = None
        self._reid_confirm_hits = 0
        self._last_reid_search_t = 0.0
        self._last_audit_t = 0.0
        self._last_hand_t = 0.0
        self._last_hand_res: tuple[dict | None, str, dict | None] = (None, "NONE", None)
        self._hand_ms_ema = 0.0
        self._reid_ms_ema = 0.0
        self._reid_sim = 0.0
        self._reid_body_sim = 0.0
        self._banner_text = ""
        self._banner_until = 0.0

    @property
    def reid_loaded(self) -> bool:
        return self._reid_engine is not None

    @property
    def has_manual_request(self) -> bool:
        with self._state_lock:
            return self._manual_lock_req is not None

    def _ensure_reid_engine(self) -> OSNetReIDEngine:
        if self._reid_engine is None:
            t0 = time.perf_counter()
            engine = OSNetReIDEngine(self.model_dir, num_threads=self.num_threads)
            dummy = np.zeros((240, 320, 3), dtype=np.uint8)
            engine.extract_body(dummy, [40.0, 20.0, 140.0, 220.0])
            self._reid_engine = engine
            print(
                f"[Semantic] Lazy-loaded OSNet x0.25 Re-ID in {(time.perf_counter() - t0) * 1000.0:.1f}ms",
                flush=True,
            )
        return self._reid_engine

    def submit(
        self,
        frame_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]],
        framing_mode: str,
        locked_id: int | None,
        reid_urgent: bool = False,
    ) -> None:
        self._slot.put((frame_bgr, active_tracks, framing_mode, locked_id, bool(reid_urgent)))

    def get_snapshot(self) -> SemanticSnapshot:
        with self._snap_lock:
            return self._snapshot

    def request_unlock_group(self) -> None:
        """Manually clear enrolled speaker lock and switch back to GROUP mode (e.g., from Web UI)."""
        with self._state_lock:
            self._manual_lock_req = None
            self.gallery.clear()
            self._reset_hold()
            self._reid_sim = 0.0
            self._reid_body_sim = 0.0
            self._enrolled_canonical_tid = None
            self._locked_missing_since = None
            self._reid_confirm_tid = None
            self._reid_confirm_hits = 0
            self._impostor_strikes = 0
            self._occ_state = "NONE"
            self._command_seq += 1
            self._command_type = "UNLOCK_GROUP"
            self._command_tid = None
            now = time.monotonic()
            self._banner_text = "MODE: GROUP FRAMING (75% Cheb + 25% Cent)"
            self._banner_until = now + 2.8
            with self._snap_lock:
                self._publish_snapshot_locked(now, None, "NONE", "IDLE")

    def request_speaker_lock(self, target_tid: int | None = None, action: str = "center") -> None:
        """Manually request switching to SPEAKER mode and enrolling/locking via OSNet Re-ID (e.g., from Web UI)."""
        act = str(action or "center").strip().lower()
        if target_tid is not None:
            act = "tid"
        elif act not in ("center", "next"):
            act = "center"
        with self._state_lock:
            self._reset_hold()
            self._manual_lock_req = (act, int(target_tid) if target_tid is not None else None)

    def reset_hand_cache(self) -> None:
        """Schedule a non-blocking reset of MediaPipe temporal palm ROI cache (e.g. on live FOV switch)."""
        self._reset_hand_cache_req.set()

    def close(self) -> None:
        self._slot.close()

    def _target_hold_for_action(self, action: str | None) -> float:
        return self.capture_hold_sec if action == "CAPTURE_PHOTO" else self.hold_sec

    def _reset_hold(self) -> None:
        self._hold_gesture = None
        self._hold_action = None
        self._hold_accum = 0.0
        self._hold_last_seen = 0.0
        self._hold_paused = False
        self._hold_anchor_xy = None
        self._hold_last_palm_size = 60.0
        self._hold_owner_tid = None

    def _publish_snapshot_locked(
        self,
        now: float,
        hand: dict | None,
        gesture: str,
        reid_state: str,
        sem_ms: float = 0.0,
    ) -> None:
        target_hold = self._target_hold_for_action(self._hold_action)
        if self._hold_action is not None:
            elapsed = max(0.0, float(self._hold_accum))
            progress = min(1.0, elapsed / target_hold)
            grace_rem = (
                max(0.0, self.grace_sec - (now - self._hold_last_seen))
                if self._hold_paused
                else self.grace_sec
            )
        else:
            elapsed = 0.0
            progress = 0.0
            grace_rem = 0.0
        vis_palm_center = (
            hand["palm_center"]
            if hand is not None
            else (self._hold_anchor_xy if self._hold_paused else None)
        )
        vis_palm_size = (
            hand["palm_size"]
            if hand is not None
            else (self._hold_last_palm_size if self._hold_paused else 0.0)
        )
        cooldown_rem = max(0.0, self._cooldown_until - now)
        banner_txt = self._banner_text if now < self._banner_until else ""
        self._snapshot = SemanticSnapshot(
            enabled=True,
            gesture_raw=gesture,
            hold_gesture=self._hold_gesture,
            hold_action=self._hold_action,
            hold_elapsed=elapsed,
            hold_target=target_hold,
            hold_progress=progress,
            hold_paused=self._hold_paused,
            grace_rem=grace_rem,
            grace_sec=self.grace_sec,
            cooldown_rem=cooldown_rem,
            owner_tid=self._hold_owner_tid,
            palm_center=vis_palm_center,
            palm_size=vis_palm_size,
            hand_conf=hand["conf"] if hand is not None else 0.0,
            reid_loaded=(self._reid_engine is not None),
            enrolled=self.gallery.enrolled,
            has_body_anchor=(self.gallery.anchor_body is not None),
            reid_state=reid_state,
            reid_sim=self._reid_sim,
            reid_body_sim=self._reid_body_sim,
            command_seq=self._command_seq,
            command_type=self._command_type,
            command_tid=self._command_tid,
            reid_seq=self._reid_seq,
            reid_target_tid=self._reid_target_tid,
            audit_seq=self._audit_seq,
            occ_state=self._occ_state,
            banner_text=banner_txt,
            banner_until=self._banner_until,
            sem_ms=sem_ms,
            hand_ms=self._hand_ms_ema,
            reid_ms=self._reid_ms_ema,
        )

    @staticmethod
    def _resolve_gesture_action(
        gesture: str,
        owner_tid: int | None,
        framing_mode: str,
        locked_id: int | None,
        active_tracks: list[tuple[int, list[float], float, bool]],
    ) -> tuple[str | None, int | None]:
        if gesture == "PEACE_SIGN":
            return ("CAPTURE_PHOTO", int(owner_tid) if owner_tid is not None else None)
        if gesture == "TWO_PALMS":
            return ("UNLOCK_GROUP", None) if framing_mode == "speaker" else (None, None)
        if gesture == "OPEN_PALM":
            if framing_mode == "group":
                return ("ENROLL_LOCK", int(owner_tid)) if owner_tid is not None else (None, None)
            if framing_mode == "speaker":
                live_ids = [int(t[0]) for t in active_tracks if not t[3]]
                if locked_id is not None and (
                    (owner_tid is not None and int(owner_tid) == int(locked_id))
                    or (len(live_ids) == 1 and live_ids[0] == int(locked_id))
                ):
                    return ("UNLOCK_GROUP", int(locked_id))
                if owner_tid is not None:
                    return ("ENROLL_LOCK", int(owner_tid))
                return None, None
        return None, None

    def _update_hold_fsm(
        self,
        now: float,
        frame_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]],
        framing_mode: str,
        locked_id: int | None,
        hand: dict | None,
        gesture: str,
    ) -> str | None:
        """Advance 2.0s active-hold FSM with 2.0s pause buffer; returns triggered action or None."""
        if now < self._cooldown_until:
            self._reset_hold()
            return None

        owner_tid = match_hand_to_track(hand["palm_center"], active_tracks) if hand is not None else None
        action, target_tid = (
            self._resolve_gesture_action(gesture, owner_tid, framing_mode, locked_id, active_tracks)
            if (hand is not None and gesture != "NONE")
            else (None, None)
        )

        if action is None:
            if self._hold_action is not None:
                if (now - self._hold_last_seen) > self.grace_sec:
                    self._reset_hold()
                else:
                    self._hold_paused = True
            return None

        assert hand is not None
        palm_xy = hand["palm_center"]
        palm_sz = max(24.0, float(hand["palm_size"]))
        same_hold = (self._hold_action == action) and (
            action in ("UNLOCK_GROUP", "CAPTURE_PHOTO") or self._hold_owner_tid == target_tid
        )

        if not same_hold:
            self._hold_gesture = gesture
            self._hold_action = action
            self._hold_accum = 0.0
            self._hold_last_seen = now
            self._hold_paused = False
            self._hold_anchor_xy = palm_xy
            self._hold_last_palm_size = palm_sz
            self._hold_owner_tid = target_tid
            return None

        gap = max(0.0, now - self._hold_last_seen)
        if self._hold_paused or gap > 0.45:
            # Resume from pause/drop: preserve _hold_accum without adding lost time
            self._hold_anchor_xy = palm_xy
        else:
            reset_teleport = (
                target_tid is None
                and gesture != "TWO_PALMS"
                and self._hold_anchor_xy is not None
                and math.hypot(palm_xy[0] - self._hold_anchor_xy[0], palm_xy[1] - self._hold_anchor_xy[1])
                > max(160.0, 3.2 * palm_sz)
            )
            if reset_teleport:
                self._hold_accum = 0.0
                self._hold_anchor_xy = palm_xy
            else:
                self._hold_accum += min(0.45, gap)
                if self._hold_anchor_xy is not None:
                    self._hold_anchor_xy = (
                        0.85 * self._hold_anchor_xy[0] + 0.15 * palm_xy[0],
                        0.85 * self._hold_anchor_xy[1] + 0.15 * palm_xy[1],
                    )
                else:
                    self._hold_anchor_xy = palm_xy

        self._hold_paused = False
        self._hold_last_seen = now
        self._hold_gesture = gesture
        self._hold_last_palm_size = palm_sz
        if target_tid is not None:
            self._hold_owner_tid = target_tid

        target_hold = self._target_hold_for_action(action)
        if (self._hold_accum + 1e-6) < target_hold:
            return None

        # Triggered after >= target_hold cumulative active time!
        if action == "CAPTURE_PHOTO":
            self._command_seq += 1
            self._command_type = "CAPTURE_PHOTO"
            self._command_tid = target_tid
            self._banner_text = "PEACE SIGN (2) -> CAPTURING PHOTO..."
            self._banner_until = now + 2.8
            self._cooldown_until = now + self.cooldown_sec
            self._reset_hold()
            print(
                f"[Semantic] {gesture} {target_hold:.1f}s -> Triggered CAPTURE_PHOTO (owner={target_tid})",
                flush=True,
            )
            return "CAPTURE_PHOTO"

        if action == "ENROLL_LOCK":
            ok = self._enroll_and_lock_track(
                now, frame_bgr, active_tracks, target_tid, source_label=f"{gesture} {self.hold_sec:.1f}s"
            )
            self._reset_hold()
            if not ok:
                return None
            self._cooldown_until = now + self.cooldown_sec
            return "ENROLL_LOCK"

        # UNLOCK_GROUP -> Clear lock & smoothly return to GROUP framing mode
        self.gallery.clear()
        self._reid_sim = 0.0
        self._reid_body_sim = 0.0
        self._reid_confirm_tid = None
        self._reid_confirm_hits = 0
        self._command_seq += 1
        self._command_type = "UNLOCK_GROUP"
        self._command_tid = None
        self._enrolled_canonical_tid = None
        self._locked_missing_since = None
        self._impostor_strikes = 0
        self._occ_state = "NONE"
        self._banner_text = "UNLOCKED -> GROUP MODE (75% Cheb + 25% Cent)"
        self._banner_until = now + 2.8
        self._cooldown_until = now + self.cooldown_sec
        self._reset_hold()
        print(f"[Semantic] {gesture} {self.hold_sec:.1f}s -> Unlocked to GROUP framing mode", flush=True)
        return "UNLOCK_GROUP"

    def _enroll_and_lock_track(
        self,
        now: float,
        frame_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]],
        target_tid: int | None,
        source_label: str,
    ) -> bool:
        """Extract OSNet x0.25 body feature for `target_tid`, enroll anchor gallery, and emit ENROLL_LOCK."""
        box = next((bx for tid, bx, _, _ in active_tracks if tid == target_tid), None)
        if target_tid is None or box is None:
            return False
        reid_engine = self._ensure_reid_engine()
        t0 = time.perf_counter()
        body_vec = reid_engine.extract_body(frame_bgr, box)
        reid_ms = (time.perf_counter() - t0) * 1000.0
        self._reid_ms_ema = reid_ms if self._reid_ms_ema <= 0.0 else (0.75 * self._reid_ms_ema + 0.25 * reid_ms)
        if not self.gallery.enroll(body_vec, now):
            return False

        self._reid_sim = 1.0
        self._reid_body_sim = 1.0
        self._command_seq += 1
        self._command_type = "ENROLL_LOCK"
        self._command_tid = int(target_tid)
        self._enrolled_canonical_tid = int(target_tid)
        self._locked_missing_since = None
        self._reid_confirm_tid = None
        self._reid_confirm_hits = 0
        self._impostor_strikes = 0
        self._occ_state = "NONE"
        self._last_audit_t = now
        self._banner_text = f"SPEAKER LOCKED [ID:{target_tid}] | OSNet"
        self._banner_until = now + 2.8
        print(
            f"[Semantic] {source_label} -> Enrolled & Locked ID {target_tid} (OSNet, {reid_ms:.1f}ms)",
            flush=True,
        )
        return True

    @staticmethod
    def _select_manual_target_tid(
        frame_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]],
        action: str,
        req_tid: int | None,
        current_locked_id: int | None,
    ) -> int | None:
        """Select a target track ID for manual SPEAKER switch (`tid`, `next`, or `center`)."""
        candidates = [t for t in active_tracks if not t[3]] or list(active_tracks)
        if not candidates:
            return None
        if action == "tid" and req_tid is not None:
            if any(int(t[0]) == int(req_tid) for t in active_tracks):
                return int(req_tid)
            return None
        if action == "next":
            ids = sorted({int(t[0]) for t in candidates})
            if len(ids) <= 1:
                return None
            if current_locked_id is None or int(current_locked_id) not in ids:
                return ids[0]
            for tid in ids:
                if tid > int(current_locked_id):
                    return tid
            return ids[0]
        fh, fw = frame_bgr.shape[:2]
        cx_ref, cy_ref = 0.5 * fw, 0.5 * fh

        def _cost(trk: tuple[int, list[float], float, bool]) -> float:
            bx, score = trk[1], float(trk[2])
            cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
            area = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
            area_bonus = 25.0 * min(1.0, math.sqrt(area) / 120.0)
            return math.hypot(cx - cx_ref, cy - cy_ref) - area_bonus - 30.0 * score

        return int(min(candidates, key=_cost)[0])

    def _process_manual_lock_request(
        self,
        now: float,
        frame_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]],
        framing_mode: str,
        locked_id: int | None,
    ) -> str | None:
        """Execute queued Web UI request to enter SPEAKER mode or cycle speaker ID."""
        if self._manual_lock_req is None:
            return None
        act, req_tid = self._manual_lock_req
        target_tid = self._select_manual_target_tid(frame_bgr, active_tracks, act, req_tid, locked_id)
        if act == "next":
            self._manual_lock_req = None
            if target_tid is None:
                self._banner_text = "SPEAKER CYCLE: Need >= 2 tracked people"
                self._banner_until = now + 1.8
                return None
            if self._enroll_and_lock_track(
                now, frame_bgr, active_tracks, target_tid, f"Manual Cycle -> ID {target_tid}"
            ):
                self._cooldown_until = now + 1.0
                return "ENROLL_LOCK"
            return None

        if target_tid is not None and self._enroll_and_lock_track(
            now, frame_bgr, active_tracks, target_tid, "Manual UI Mode Toggle"
        ):
            self._manual_lock_req = None
            self._cooldown_until = now + 1.0
            return "ENROLL_LOCK"

        if act == "tid":
            self._manual_lock_req = None
            return None

        if framing_mode != "speaker" and self._command_type != "SPEAKER_STANDBY":
            self.gallery.clear()
            self._reid_sim = 0.0
            self._reid_body_sim = 0.0
            self._reid_confirm_tid = None
            self._reid_confirm_hits = 0
            self._impostor_strikes = 0
            self._occ_state = "NONE"
            self._command_seq += 1
            self._command_type = "SPEAKER_STANDBY"
            self._command_tid = None
            self._enrolled_canonical_tid = None
            self._locked_missing_since = None
            self._banner_text = "MODE: SPEAKER STANDBY (Waiting for person...)"
            self._banner_until = now + 2.8
            print("[Semantic] Manual UI Toggle -> SPEAKER STANDBY (awaiting target)", flush=True)
            return "SPEAKER_STANDBY"
        return None

    @staticmethod
    def _is_strong_contradiction(body_sim: float | None) -> bool:
        """True only when OSNet body similarity clearly belongs to a different person."""
        return body_sim is not None and body_sim < 0.48

    def _run_reid_triggers(
        self,
        now: float,
        frame_bgr: np.ndarray,
        active_tracks: list[tuple[int, list[float], float, bool]],
        framing_mode: str,
        locked_id: int | None,
        reid_urgent: bool,
        defer_periodic: bool = False,
    ) -> str:
        """Execute OSNet Re-ID: Missing Re-Acquire, Continuous Anti-Hijack Audit, Crossover Audit, & Refresh."""
        if not self.gallery.enrolled or framing_mode != "speaker":
            self._occ_state = "NONE"
            self._impostor_strikes = 0
            return "IDLE"

        reid_engine = self._ensure_reid_engine()
        live = [t for t in active_tracks if not t[3]]
        if not live:
            self._reid_confirm_tid = None
            self._reid_confirm_hits = 0
            return "SEARCHING" if locked_id is None else "LOCKED"

        # Trigger 2: Locked speaker missing (None OR coasting >= 0.35s while live tracks exist) -> Re-ID search
        locked_live = next((t for t in live if t[0] == locked_id), None) if locked_id is not None else None
        if locked_id is not None and locked_live is not None:
            self._locked_missing_since = None
        elif locked_id is not None and locked_live is None and self._locked_missing_since is None:
            self._locked_missing_since = now

        need_reacquire = (locked_id is None) or (
            self._locked_missing_since is not None and (now - self._locked_missing_since) >= 0.35
        )
        if need_reacquire:
            if (now - self._last_reid_search_t) < 0.25:
                return "SEARCHING"
            self._last_reid_search_t = now
            t0 = time.perf_counter()
            scored: list[tuple[int, float, float | None, bool]] = []
            for tid, bx, _, _ in live[:4]:
                bv = reid_engine.extract_body(frame_bgr, bx)
                sim, bs, ok = self.gallery.score(bv)
                scored.append((int(tid), sim, bs, ok))
            reid_ms = (time.perf_counter() - t0) * 1000.0
            self._reid_ms_ema = reid_ms if self._reid_ms_ema <= 0.0 else (0.75 * self._reid_ms_ema + 0.25 * reid_ms)

            scored.sort(key=lambda item: (item[3], item[1]), reverse=True)
            best_tid, best_sim, best_bs, best_ok = scored[0]
            second_sim = scored[1][1] if len(scored) >= 2 else 0.0
            second_ok = scored[1][3] if len(scored) >= 2 else False
            margin_ok = (len(scored) < 2) or (not second_ok) or ((best_sim - second_sim) >= 0.12)

            if best_ok and margin_ok:
                if self._reid_confirm_tid == best_tid:
                    self._reid_confirm_hits += 1
                else:
                    self._reid_confirm_tid = best_tid
                    self._reid_confirm_hits = 1
                strong_margin = (len(scored) < 2) or ((best_sim - second_sim) >= 0.12)
                strong_match = strong_margin and (best_sim >= 0.72)
                if self._reid_confirm_hits >= 2 or strong_match:
                    self._reid_sim = best_sim
                    self._reid_body_sim = best_bs if best_bs is not None else 0.0
                    self._reid_seq += 1
                    self._reid_target_tid = best_tid
                    self._audit_seq += 1
                    self._reid_confirm_tid = None
                    self._reid_confirm_hits = 0
                    self._impostor_strikes = 0
                    self._locked_missing_since = None
                    self._occ_state = "NONE"
                    disp_id = self._enrolled_canonical_tid if self._enrolled_canonical_tid is not None else best_tid
                    self._banner_text = f"RE-ACQUIRED SPEAKER ID:{disp_id} (Sim:{best_sim:.2f})"
                    self._banner_until = now + 2.8
                    print(f"[Semantic] Re-acquired enrolled speaker cand={best_tid} -> ID {disp_id} (sim={best_sim:.2f})", flush=True)
                    return "LOCKED"
            else:
                self._reid_confirm_tid = None
                self._reid_confirm_hits = 0
            return "SEARCHING"

        if locked_live is None or locked_id is None:
            return "LOCKED"

        _, lbox, lscore, _ = locked_live
        others = [t for t in live if t[0] != locked_id]
        max_other_iou = max((_bbox_iou(lbox, t[1]) for t in others), default=0.0)

        # Unified Anti-Hijack Audit (1.0 Hz when 2+ people, 2.0 Hz solo, or immediate on Crossover/Merge-Split)
        periodic_interval = 1.0 if others else 2.0
        due_urgent = reid_urgent and (now - self._last_audit_t) >= 0.55
        due_periodic = (not defer_periodic) and ((now - self._last_audit_t) >= periodic_interval)

        if not (due_urgent or due_periodic):
            if max_other_iou >= 0.15:
                self._occ_state = "CROWD_OVERLAP"
            return "LOCKED"

        self._last_audit_t = now
        self._audit_seq += 1
        t0 = time.perf_counter()
        cur_b = reid_engine.extract_body(frame_bgr, lbox)
        cur_sim, cur_bs, cur_ok = self.gallery.score(cur_b)
        self._occ_state = "CROWD_OVERLAP" if max_other_iou >= 0.15 else "NONE"

        # Fast path: locked track cleanly verified and no urgent crossover audit requested
        if cur_ok and cur_sim >= 0.48 and not due_urgent:
            reid_ms = (time.perf_counter() - t0) * 1000.0
            self._reid_ms_ema = reid_ms if self._reid_ms_ema <= 0.0 else (0.75 * self._reid_ms_ema + 0.25 * reid_ms)
            self._impostor_strikes = 0
            self._reid_sim = cur_sim
            self._reid_body_sim = cur_bs if cur_bs is not None else self._reid_body_sim
            if (now - self.gallery.last_refresh_at) >= 2.0 and lscore >= 0.58 and max_other_iou < 0.05:
                self.gallery.maybe_refresh(
                    cur_b,
                    now,
                    isolated_track=(len(live) == 1),
                    verified_ok=True,
                )
            return "LOCKED"

        # Full Multi-Track Audit (triggered by Crossover/Merge-Split OR failed/low-confidence verification)
        candidates: list[tuple[int, float, float | None, bool]] = [
            (int(locked_id), cur_sim, cur_bs, cur_ok)
        ]
        for o_tid, o_box, _, _ in others[:4]:
            ob = reid_engine.extract_body(frame_bgr, o_box)
            o_sim, o_bs, o_ok = self.gallery.score(ob)
            candidates.append((int(o_tid), o_sim, o_bs, o_ok))

        reid_ms = (time.perf_counter() - t0) * 1000.0
        self._reid_ms_ema = reid_ms if self._reid_ms_ema <= 0.0 else (0.75 * self._reid_ms_ema + 0.25 * reid_ms)
        candidates.sort(key=lambda item: (item[3], item[1]), reverse=True)
        best_tid, best_sim, best_bs, best_ok = candidates[0]
        second_sim = candidates[1][1] if len(candidates) >= 2 else 0.0
        second_ok = candidates[1][3] if len(candidates) >= 2 else False

        # Case A: Another track clearly matches the enrolled speaker -> immediately snap lock back!
        if (
            best_ok
            and best_tid != int(locked_id)
            and ((not cur_ok) or (best_sim >= cur_sim + 0.15))
            and ((not second_ok) or ((best_sim - second_sim) >= 0.10))
        ):
            self._impostor_strikes = 0
            self._reid_sim = best_sim
            self._reid_body_sim = best_bs if best_bs is not None else 0.0
            self._reid_seq += 1
            self._reid_target_tid = int(best_tid)
            self._occ_state = "NONE"
            disp_id = self._enrolled_canonical_tid if self._enrolled_canonical_tid is not None else best_tid
            self._banner_text = f"REID AUDIT FIXED ID SWITCH -> ID:{disp_id} (Sim:{best_sim:.2f})"
            self._banner_until = now + 2.8
            print(
                f"[Semantic] Anti-hijack audit restored ID {disp_id} from cand={best_tid} "
                f"(best={best_sim:.2f} vs old={cur_sim:.2f})",
                flush=True,
            )
            return "AUDIT"

        # Case B: Current locked track still verifies cleanly -> keep lock & refresh only if verified
        if cur_ok:
            self._impostor_strikes = 0
            self._reid_sim = cur_sim
            self._reid_body_sim = cur_bs if cur_bs is not None else self._reid_body_sim
            if (now - self.gallery.last_refresh_at) >= 2.0 and lscore >= 0.58 and max_other_iou < 0.05:
                self.gallery.maybe_refresh(
                    cur_b,
                    now,
                    isolated_track=(len(live) == 1),
                    verified_ok=True,
                )
            return "AUDIT" if due_urgent else "LOCKED"

        # Case C: Locked track FAILED verification & no other track matched -> check for impostor hijack
        self._reid_sim = cur_sim
        self._reid_body_sim = cur_bs if cur_bs is not None else 0.0
        if self._is_strong_contradiction(cur_bs):
            self._impostor_strikes += 1
            if self._impostor_strikes >= 2:
                self._impostor_strikes = 0
                self._reid_seq += 1
                self._reid_target_tid = -1  # Signal app.py to release impostor lock -> SPEAKER-SEARCH [ReID]
                self._locked_missing_since = None
                self._reid_confirm_tid = None
                self._reid_confirm_hits = 0
                self._banner_text = "IMPOSTOR REJECTED -> SEARCHING SPEAKER [ReID]"
                self._banner_until = now + 2.8
                print(
                    f"[Semantic] Impostor rejected on ID {locked_id} (sim={cur_sim:.2f}, B={self._reid_body_sim:.2f}) -> SEARCHING",
                    flush=True,
                )
                return "SEARCHING"
        else:
            self._impostor_strikes = 0

        return "AUDIT" if due_urgent else "LOCKED"

    def run(self) -> None:
        pin_current_thread({1}, "semantic-worker", self.pin_cores)
        if hasattr(os, "setpriority"):
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 5)
            except OSError:
                pass
        try:
            self._hand_rec = MediaPipeHandRecognizer(self.model_dir, num_threads=self.num_threads)
            dummy = np.zeros((240, 320, 3), dtype=np.uint8)
            self._hand_rec.detect_palms(dummy, score_thresh=0.95)
            self.ready.set()
            print(
                f"[Semantic] Ready: MediaPipe Gesture Wakeup ({self.num_threads}T, "
                f"group_idle={1.0 / self.group_idle_interval:.1f}Hz, hold={self.hold_sec:.1f}s, "
                f"capture_hold={self.capture_hold_sec:.1f}s, grace={self.grace_sec:.1f}s; OSNet x0.25 Re-ID lazy-loaded on lock)",
                flush=True,
            )

            seen_seq = 0
            while not self.stop.is_set():
                seen_seq, item = self._slot.get(seen_seq, timeout=0.5)
                if item is None or self.stop.is_set():
                    continue
                if self._reset_hand_cache_req.is_set():
                    self._reset_hand_cache_req.clear()
                    self._hand_rec.reset_cache(clear_motion=True)
                    self._last_hand_res = (None, "NONE", None)
                frame_bgr, active_tracks, framing_mode, locked_id, reid_urgent = item
                now = time.monotonic()
                t_sem0 = time.perf_counter()

                # Adaptive multi-rate hand cadence: ~3 Hz alternating in GROUP idle, ~10 Hz when gesture active
                hand_active = (self._hold_action is not None) or (self._last_hand_res[1] != "NONE")
                if hand_active:
                    hand_interval = 0.10
                elif framing_mode == "group":
                    hand_interval = self.group_idle_interval
                else:
                    hand_interval = 0.17
                if (now - self._last_hand_t) >= hand_interval:
                    t_h0 = time.perf_counter()
                    check_two_palms = (framing_mode == "speaker") and (sum(1 for t in active_tracks if not t[3]) >= 2)
                    light_idle = not hand_active
                    hand, gesture, hand2 = self._hand_rec.detect_hands(
                        frame_bgr,
                        active_tracks=active_tracks,
                        locked_id=locked_id,
                        check_two_palms=check_two_palms,
                        light_idle=light_idle,
                    )
                    h_ms = (time.perf_counter() - t_h0) * 1000.0
                    self._hand_ms_ema = h_ms if self._hand_ms_ema <= 0.0 else (0.80 * self._hand_ms_ema + 0.20 * h_ms)
                    self._last_hand_t = now
                    self._last_hand_res = (hand, gesture, hand2)
                else:
                    hand, gesture, hand2 = self._last_hand_res

                with self._state_lock:
                    manual_trig = self._process_manual_lock_request(
                        now, frame_bgr, active_tracks, framing_mode, locked_id
                    )
                    triggered = manual_trig or self._update_hold_fsm(
                        now, frame_bgr, active_tracks, framing_mode, locked_id, hand, gesture
                    )
                    eff_mode = (
                        "speaker"
                        if triggered in ("ENROLL_LOCK", "SPEAKER_STANDBY")
                        else ("group" if triggered == "UNLOCK_GROUP" else framing_mode)
                    )
                    eff_locked = (
                        self._command_tid
                        if triggered == "ENROLL_LOCK"
                        else (None if triggered in ("UNLOCK_GROUP", "SPEAKER_STANDBY") else locked_id)
                    )

                    reid_state = self._run_reid_triggers(
                        now,
                        frame_bgr,
                        active_tracks,
                        eff_mode,
                        eff_locked,
                        reid_urgent,
                        defer_periodic=(self._hold_action is not None),
                    )
                    sem_ms = (time.perf_counter() - t_sem0) * 1000.0

                    with self._snap_lock:
                        self._publish_snapshot_locked(now, hand, gesture, reid_state, sem_ms=sem_ms)
        except Exception as exc:
            self.error = exc
            self.ready.set()
            print(f"[Semantic] Error: {exc}", flush=True)
