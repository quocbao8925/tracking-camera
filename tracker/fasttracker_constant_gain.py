"""FastTracker implementation for Automated Camera & Multi-Object Tracking.
Paper: "FastTracker: Real-Time and Accurate Visual Tracking" (arXiv:2508.14370)
GitHub Reference: https://github.com/Hamidreza-Hashempoor/FastTracker

Key Architectural Innovations over ByteTrack:
1. Occlusion-Aware Tracking:
   - Center-proximity & IoU overlap detection between tracklets (is_occluded_by).
   - Pre-occlusion velocity and position restoration to eliminate Kalman filter divergence.
   - Bounding box search area enlargement (enlarge_bbox_occ = 1.1x) to facilitate re-acquisition.
   - Motion dampening (dampen_motion_occ = 0.89) to prevent tracklet drift while obscured.
2. Duplicate Suppression via IoU-Suppressed Track Initialization (init_iou_suppress):
   - Prevents duplicate/ghost tracks when detectors produce overlapping multi-scale bounding boxes.
3. Extended Occlusion Memory Grace Period:
   - Retains tracks during prolonged podium, pillar, or presenter occlusions.
"""

import math
import numpy as np
from collections import deque

from constant_gain_kf import ConstantGainKalmanFilter, configure_height_buckets


def merge_same_person_boxes(detections, iou_thresh=0.45, contain_thresh=0.68, min_secondary_ratio=0.55):
    """Merge split/nested detector boxes (e.g. head-torso + full-body) of the SAME person.

    Unlike a global union box, two boxes are merged ONLY if they strongly overlap (IoU >= iou_thresh
    or containment >= contain_thresh) AND are horizontally aligned (|cx_a - cx_b| <= 0.45 * max_w),
    so passersby or audience members are never merged into the primary speaker.
    """
    if detections is None or len(detections) <= 1:
        return np.empty((0, 6), dtype=np.float64) if detections is None else np.asarray(detections, dtype=np.float64)

    order = np.argsort(-detections[:, 4])
    dets = np.asarray(detections[order], dtype=np.float64).copy()
    used = np.zeros(len(dets), dtype=bool)
    merged = []

    for i in range(len(dets)):
        if used[i]:
            continue
        used[i] = True
        cur = dets[i].copy()
        union_box = cur[:4].copy()
        w_sum = float(cur[4])
        wx_sum = cur[:4] * w_sum
        n_merged = 1

        for j in range(i + 1, len(dets)):
            if used[j]:
                continue
            a, b = union_box, dets[j, :4]
            wa, wb = max(1.0, a[2] - a[0]), max(1.0, b[2] - b[0])
            cxa, cxb = 0.5 * (a[0] + a[2]), 0.5 * (b[0] + b[2])
            if abs(cxa - cxb) > 0.45 * max(wa, wb):
                continue

            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            area_a = wa * max(1.0, a[3] - a[1])
            area_b = wb * max(1.0, b[3] - b[1])
            iou = inter / (area_a + area_b - inter + 1e-7)
            contain = inter / min(area_a, area_b)
            if iou < iou_thresh and contain < contain_thresh:
                continue

            used[j] = True
            if dets[j, 4] >= min_secondary_ratio * cur[4]:
                wj = float(dets[j, 4])
                union_box = np.array(
                    [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])],
                    dtype=np.float64,
                )
                wx_sum += b * wj
                w_sum += wj
                n_merged += 1
                cur[4] = max(cur[4], dets[j, 4])

        if n_merged > 1:
            cur[:4] = 0.5 * union_box + 0.5 * (wx_sum / max(1e-7, w_sum))
        merged.append(cur)

    return np.asarray(merged, dtype=np.float64)


def adaptive_head_anchor(bbox, frame_w: float, frame_h: float):
    """Compute natural eye/face target (ax, ay) and head visualization box [x1, y1, x2, y2].

    Keeps vertical anchor strictly in the upper head/face band (0.17..0.24 of box height) even if
    the speaker extends their arms horizontally, preventing the camera from tilting down to the chest.
    """
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    ar = bh / bw
    # Full-body standing (ar >= 2.0) -> 0.15 * bh; close-up upper-body -> 0.19 * bh (right on eyes/glasses)
    t = max(0.0, min(1.0, (ar - 1.0) / 1.2))
    ratio = 0.19 - 0.04 * t
    ax = 0.5 * (x1 + x2)
    ay = y1 + ratio * bh
    head_y2 = min(y2, y1 + max(0.25, ratio * 1.75) * bh)
    return (ax, ay), [x1, y1, x2, head_y2]


def compute_group_hub_target(
    weighted_anchors: list[tuple[float, float, float]],
    person_boxes: list[list[float]],
    frame_w: float,
    frame_h: float,
) -> tuple[tuple[float, float], bool]:
    """Connect individual yellow head anchors (u_i, v_i, weight_i) to an optimal central hub (u_hub, v_hub).

    Uses a smooth weight-pulled Chebyshev Span Midpoint (75%) + Weighted Centroid (25%) formulation
    inspired by Virtual Videography / Apple Center Stage group auto-framing:
      - Maximizes equal left/right & top/bottom margin so the maximum number of people fit inside the FOV.
      - Uses continuous membership weights w_i in (0, 1] so people entering or leaving never cause a step jump.
      - Also returns `border_crowded=True` if any person's bounding box is near being clipped at frame edges
        while the opposite side still has room to pan.
    """
    if not weighted_anchors:
        return (0.5 * frame_w, 0.5 * frame_h), False
    if len(weighted_anchors) == 1:
        u0, v0, _ = weighted_anchors[0]
        return (float(u0), float(v0)), False

    w_sum = sum(max(1e-4, w) for _, _, w in weighted_anchors)
    u_mean = sum(u * max(1e-4, w) for u, _, w in weighted_anchors) / w_sum
    v_mean = sum(v * max(1e-4, w) for _, v, w in weighted_anchors) / w_sum

    # Pull each anchor from centroid proportionally to its smooth membership weight w_i in [0, 1].
    # When w_i == 1 -> exact head dot u_i; when w_i -> 0 (just entering/exiting) -> u_mean (zero jump!).
    pulled_u = [u_mean + min(1.0, max(0.0, w)) * (u - u_mean) for u, _, w in weighted_anchors]
    pulled_v = [v_mean + min(1.0, max(0.0, w)) * (v - v_mean) for _, v, w in weighted_anchors]

    u_span_mid = 0.5 * (min(pulled_u) + max(pulled_u))
    v_span_mid = 0.5 * (min(pulled_v) + max(pulled_v))

    # 75% Chebyshev span midpoint (equalizes edge margins for max inclusion) + 25% density centroid
    u_hub = 0.75 * u_span_mid + 0.25 * u_mean
    v_hub = 0.75 * v_span_mid + 0.25 * v_mean

    # Check if one side is near border clipping while the opposite side still has spare margin
    border_px = 0.07 * frame_w
    min_x1 = min(b[0] for b in person_boxes) if person_boxes else border_px
    max_x2 = max(b[2] for b in person_boxes) if person_boxes else (frame_w - border_px)
    left_clipped = min_x1 < border_px and (frame_w - max_x2) > 2.2 * border_px
    right_clipped = (frame_w - max_x2) < border_px and min_x1 > 2.2 * border_px
    border_crowded = bool(left_clipped or right_clipped)

    return (float(u_hub), float(v_hub)), border_crowded


class BboxKalmanFilter:
    """Constant velocity Kalman Filter for bounding box [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox):
        self.x = np.zeros((8, 1), dtype=np.float64)
        self.x[:4, 0] = bbox

        self.P = np.eye(8, dtype=np.float64)
        self.P[4:, 4:] *= 100.0
        self.P *= 10.0

        self.Q = np.eye(8, dtype=np.float64)
        self.Q[:4, :4] *= 0.1
        self.Q[4:, 4:] *= 0.01

        self.R = np.eye(4, dtype=np.float64) * 1.0

        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0

        self.H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self.H[i, i] = 1.0

    def predict(self):
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        self.x[2, 0] = max(8.0, self.x[2, 0])
        self.x[3, 0] = max(12.0, self.x[3, 0])
        return self.x[:4, 0]

    def shift_ego(self, dx: float, dy: float) -> None:
        self.x[0, 0] += dx
        self.x[1, 0] += dy

    def update(self, bbox):
        z = np.expand_dims(bbox, axis=1)
        y = z - np.dot(self.H, self.x)
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        self.x = self.x + np.dot(K, y)
        self.x[2, 0] = max(8.0, self.x[2, 0])
        self.x[3, 0] = max(12.0, self.x[3, 0])
        self.P = np.dot((np.eye(8) - np.dot(K, self.H)), self.P)


def get_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter + 1e-7

    return inter / union


def get_iou_matrix_vec(boxes_a, boxes_b):
    """Vectorized IoU matrix between boxes_a (N, 4) and boxes_b (M, 4)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)[:, None, :]  # (N, 1, 4)
    b = np.asarray(boxes_b, dtype=np.float64)[None, :, :]  # (1, M, 4)
    x1 = np.maximum(a[..., 0], b[..., 0])
    y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 2], b[..., 2])
    y2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-7)


def is_occluded_by(box_a, box_b, iou_thresh=0.5):
    """Returns True if box_a is substantially occluded/overlapped by box_b."""
    inter = (
        max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])) *
        max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    )
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    if area_a <= 0:
        return False
    return (inter / area_a) > iou_thresh


def xyxy2xywh(bbox):
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1.0, x2 - x1), max(1.0, y2 - y1)])


def xywh2xyxy(bbox):
    cx, cy, w, h = bbox
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])


class FastTrack:
    """Tracklet representation with FastTracker occlusion memory."""

    def __init__(self, track_id, bbox, score, kf_mode="standard"):
        self.track_id = track_id
        if kf_mode == "constant_gain":
            self.kf = ConstantGainKalmanFilter(xyxy2xywh(bbox))
        else:
            self.kf = BboxKalmanFilter(xyxy2xywh(bbox))
        self.score = score
        self.is_lost = False
        self.time_since_update = 0
        self.hits = 1

        # FastTracker-specific occlusion states
        self.is_occluded = False
        self.occluded_len = 0
        self.last_occluded_frame = -1
        self.was_recently_occluded = False
        self.not_matched = 0

        # State history for anti-drift velocity/position resets
        self.state_history = deque(maxlen=60)
        self.state_history.append(self.kf.x.copy())

        # OC-SORT observation history for ORU virtual-trajectory re-update & OCM angular momentum
        init_obs = xyxy2xywh(bbox).astype(np.float64)
        self.last_obs: np.ndarray | None = init_obs.copy()
        self.obs_history: deque[np.ndarray] = deque([init_obs.copy()], maxlen=4)

        # Smooth group-framing membership weight in [0.0, 1.0] for jump-free entry/exit
        self.group_weight = 0.0

    @property
    def bbox(self):
        return xywh2xyxy(self.kf.x[:4, 0])

    def predict(self):
        if self.time_since_update >= 1:
            self.kf.x[4:8] = 0.0
        self.time_since_update += 1
        predicted_box = self.kf.predict()
        self.state_history.append(self.kf.x.copy())
        return xywh2xyxy(predicted_box)

    def shift_ego(self, dx: float, dy: float) -> None:
        """Compensate track state, occlusion history, and OC-SORT observations for camera pan/tilt rotation."""
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return
        self.kf.shift_ego(dx, dy)
        for state in self.state_history:
            state[0, 0] += dx
            state[1, 0] += dy
        if self.last_obs is not None:
            self.last_obs[0] += dx
            self.last_obs[1] += dy
        for obs in self.obs_history:
            obs[0] += dx
            obs[1] += dy

    def obs_velocity_dir(self) -> tuple[float, float] | None:
        """Return unit observation-centric direction vector (OC-SORT OCM) when target displacement >= 3 px."""
        if len(self.obs_history) < 2:
            return None
        p0 = self.obs_history[0]
        p1 = self.obs_history[-1]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        norm = math.hypot(dx, dy)
        if norm < 3.0:
            return None
        return dx / norm, dy / norm

    def update(self, bbox, score):
        gap = int(self.time_since_update)
        z_new = xyxy2xywh(bbox).astype(np.float64)

        # OC-SORT ORU (Observation-centric Re-Update): eliminate velocity drift accumulated during occlusion/coast
        if gap >= 2 and self.last_obs is not None:
            z_prev = self.last_obs.copy()
            steps = min(gap, 8)
            self.kf.x[:4, 0] = z_prev
            self.kf.x[4:8, 0] = (z_new - z_prev) / float(gap)
            for k in range(1, steps):
                alpha = float(k) / float(steps)
                z_virt = (1.0 - alpha) * z_prev + alpha * z_new
                self.kf.predict()
                self.kf.update(z_virt)

        self.kf.update(z_new)
        self.last_obs = z_new.copy()
        self.obs_history.append(z_new.copy())
        self.score = score
        self.time_since_update = 0
        self.is_lost = False
        self.hits += 1

        # Reset occlusion flags upon successful re-association
        self.is_occluded = False
        self.occluded_len = 0
        self.not_matched = 0
        self.state_history.append(self.kf.x.copy())

    def apply_occlusion(self, frame_id, reset_vel_offset=5, reset_pos_offset=3, enlarge_factor=1.1, dampen_factor=0.89):
        """FastTracker Occlusion-Aware motion dampening and state reset."""
        self.is_occluded = True
        self.occluded_len += 1
        self.last_occluded_frame = frame_id
        self.was_recently_occluded = True

        # 1. Reset velocity to pre-occlusion estimate to prevent velocity drift
        if len(self.state_history) >= reset_vel_offset:
            old_vel = self.state_history[-reset_vel_offset][4:8]
            self.kf.x[4:8] = old_vel.copy()

        # 2. Reset position to stable anchor
        if len(self.state_history) >= reset_pos_offset:
            old_pos = self.state_history[-reset_pos_offset][:4]
            self.kf.x[:4] = old_pos.copy()

        # 3. Enlarge search bounding box on initial occlusion frame
        if self.occluded_len == 1:
            self.kf.x[2, 0] *= enlarge_factor  # enlarge width
            self.kf.x[3, 0] *= enlarge_factor  # enlarge height

        # 4. Dampen remaining motion velocity
        self.kf.x[4:8] *= dampen_factor


class SpeakerFastTracker:
    """FastTracker (arXiv:2508.14370) optimized for Human/Speaker Visual Camera Tracking.
    
    Tuning for Non-Rigid Human Targets:
    - init_iou_suppress = 0.55: Suppresses split torso/full-body duplicate tracks.
    - enlarge_bbox_occ = 1.0: Disables vehicle-specific box expansion which can cause ghost tracks
      to hijack the primary speaker.
    - dampen_motion_occ = 0.89: Preserves anti-drift motion damping.
    """

    def __init__(
        self,
        det_thresh=0.35,
        track_buffer=60,
        min_box_area=100,
        new_track_thresh=0.30,
        min_hits=2,
        init_iou_suppress=0.55,  # Lowered from 0.75 to prevent torso/full-body duplicate tracks
        dampen_motion_occ=0.89,
        enlarge_bbox_occ=1.0,   # Set to 1.0 for articulated human body (1.1 is for rigid vehicles)
        active_occ_to_lost_thresh=10,
        recent_occ_grace_period=40,
        frame_center=None,
        frame_size=None,
        kf_mode="standard",     # "standard" (full KF) | "constant_gain" (steady-state KF)
        multi_target=False,     # True -> track & output all confirmed people with smooth group weights
        coast_hold_frames=6,    # Hold group_weight across brief (~0.3s) missed detections before smooth fade-out
    ):
        self.kf_mode = kf_mode
        self.multi_target = bool(multi_target)
        self.coast_hold_frames = int(coast_hold_frames)
        self.det_thresh = det_thresh
        self.track_buffer = track_buffer
        self.min_box_area = min_box_area
        self.new_track_thresh = new_track_thresh
        self.min_hits = min_hits
        self.frame_center = frame_center
        if frame_size is not None:
            self.frame_size = (float(frame_size[0]), float(frame_size[1]))
        elif frame_center is not None:
            self.frame_size = (2.0 * float(frame_center[0]), 2.0 * float(frame_center[1]))
        else:
            self.frame_size = None

        # FastTracker Hyperparameters
        self.init_iou_suppress = init_iou_suppress
        self.dampen_motion_occ = dampen_motion_occ
        self.enlarge_bbox_occ = enlarge_bbox_occ
        self.active_occ_to_lost_thresh = active_occ_to_lost_thresh
        self.recent_occ_grace_period = recent_occ_grace_period

        self.frame_id = 0
        self.next_id = 1
        self.tracks = []
        self.locked_id = None
        self.reid_enrolled = False
        self.enrolled_speaker_id = None
        if self.kf_mode == "constant_gain" and frame_center is not None:
            configure_height_buckets(frame_center[1] * 2.0)

    def get_active_track_boxes(self) -> list[tuple[int, list[float], float, bool]]:
        """Return (track_id, [x1, y1, x2, y2], score, lost_or_occluded) for active confirmed/tentative tracks."""
        return [
            (
                int(t.track_id),
                [float(t.bbox[0]), float(t.bbox[1]), float(t.bbox[2]), float(t.bbox[3])],
                float(t.score),
                bool(t.is_lost or t.is_occluded or t.time_since_update > 0),
            )
            for t in self.tracks
            if t.hits >= 1
        ]

    def set_speaker_lock(self, track_id: int, reid_enrolled: bool = True) -> None:
        """Switch at runtime into single-speaker lock on `track_id` (optionally guarded by Re-ID)."""
        self.multi_target = False
        self.min_hits = 2
        self.locked_id = int(track_id)
        self.reid_enrolled = bool(reid_enrolled)
        self.enrolled_speaker_id = int(track_id) if reid_enrolled else None
        for t in self.tracks:
            t.group_weight = 1.0 if int(t.track_id) == self.locked_id else 0.0
        print(f"[FastTracker] Mode -> SPEAKER LOCK (ID {self.locked_id}, reid={self.reid_enrolled})", flush=True)

    def set_group_mode(self) -> None:
        """Switch at runtime into smooth GROUP framing mode (75% Chebyshev + 25% Centroid)."""
        self.multi_target = True
        self.locked_id = None
        self.min_hits = 3
        self.reid_enrolled = False
        self.enrolled_speaker_id = None
        for t in self.tracks:
            if t.hits >= 2:
                t.group_weight = max(float(t.group_weight), 0.35)
        print("[FastTracker] Mode -> GROUP FRAMING (75% Chebyshev + 25% Centroid)", flush=True)

    def set_speaker_standby(self) -> None:
        """Switch into SPEAKER mode awaiting target lock/enrollment when no target is selected yet."""
        self.multi_target = False
        self.min_hits = 2
        self.locked_id = None
        self.reid_enrolled = False
        self.enrolled_speaker_id = None
        for t in self.tracks:
            t.group_weight = 0.0
        print("[FastTracker] Mode -> SPEAKER STANDBY (awaiting target)", flush=True)

    def apply_reid_lock(self, track_id: int) -> int | None:
        """Assign speaker lock to Re-ID verified track, restoring canonical enrolled ID if active."""
        if self.multi_target:
            return None
        cand = self._get_track_by_id(track_id)
        if cand is None:
            return None
        if self.enrolled_speaker_id is not None and int(cand.track_id) != self.enrolled_speaker_id:
            existing = self._get_track_by_id(self.enrolled_speaker_id)
            if existing is not None and existing is not cand:
                if existing.is_lost or existing.time_since_update > 0:
                    self.tracks = [t for t in self.tracks if t is not existing]
                else:
                    while self._get_track_by_id(self.next_id) is not None or self.next_id == self.enrolled_speaker_id:
                        self.next_id += 1
                    existing.track_id = self.next_id
                    self.next_id += 1
            cand.track_id = self.enrolled_speaker_id
        self.locked_id = int(cand.track_id)
        print(f"[FastTracker] Re-ID confirmed lock onto Canonical ID {self.locked_id} (from {track_id})", flush=True)
        return self.locked_id

    def release_reid_lock(self) -> None:
        """Release current locked_id into SPEAKER-SEARCH [ReID] while keeping Re-ID enrollment active."""
        if self.multi_target:
            return
        if self.locked_id is not None:
            print(f"[FastTracker] Re-ID released impostor/invalid lock (old ID {self.locked_id}) -> SEARCHING", flush=True)
        self.locked_id = None

    def compensate_ego_motion(self, dx: float, dy: float) -> None:
        """Shift all tracked targets in image space to cancel known servo pan/tilt rotation."""
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            return
        for track in self.tracks:
            track.shift_ego(dx, dy)

    @classmethod
    def from_yaml(cls, yaml_path):
        """Load FastTracker configuration from a YAML file (Ultralytics-style config)."""
        import yaml
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        valid_keys = {
            "det_thresh", "track_buffer", "min_box_area", "new_track_thresh",
            "min_hits", "init_iou_suppress", "dampen_motion_occ",
            "enlarge_bbox_occ", "active_occ_to_lost_thresh", "recent_occ_grace_period",
            "kf_mode",
        }
        kwargs = {k: v for k, v in cfg.items() if k in valid_keys}
        return cls(**kwargs)

    def update(self, detections):
        """Update FastTracker with detections [N, 6] -> [x1, y1, x2, y2, score, class_id]."""
        self.frame_id += 1

        # If no speaker is locked yet, sort detections by distance to frame center so center person gets ID 1
        if self.locked_id is None and len(detections) > 0:
            cx_ref, cy_ref = self.frame_center if self.frame_center is not None else (160.0, 160.0)
            cxs = (detections[:, 0] + detections[:, 2]) * 0.5
            cys = (detections[:, 1] + detections[:, 3]) * 0.5
            dists = np.hypot(cxs - cx_ref, cys - cy_ref)
            detections = detections[np.argsort(dists)]

        # 1. Filter detections by size and partition into high / low score sets (strict anti-FP gating)
        raw_high = []
        low_dets = []

        for det in detections:
            x1, y1, x2, y2, score, cls_id = det
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            area = bw * bh
            if area < self.min_box_area:
                continue
            # Reject extreme non-human aspect ratios (flat tables/ceiling strips)
            ar = bh / bw
            if ar < 0.45 or ar > 5.5:
                continue

            det_dict = {"bbox": det[:4], "score": float(score), "cls": int(cls_id)}
            if score >= self.det_thresh:
                raw_high.append(det_dict)
            elif score >= 0.18:
                low_dets.append(det_dict)

        # Suppress duplicate multi-scale boxes (torso vs full-body) while preserving center-sorted order
        high_dets = []
        for i, d in enumerate(raw_high):
            is_dup = any(
                i != j and other["score"] > d["score"] and get_iou(d["bbox"], other["bbox"]) >= self.init_iou_suppress
                for j, other in enumerate(raw_high)
            )
            if not is_dup:
                high_dets.append(d)

        # 2. Kalman Filter Predict for all active/lost tracks
        for track in self.tracks:
            track.predict()

        # 3. First Association: High-score detections (with OC-SORT OCM momentum disambiguation)
        matched_1, unmatched_tracks_1, unmatched_high = self._associate(
            self.tracks, high_dets, iou_threshold=0.4, use_ocm=True, ocm_weight=0.12
        )

        matched_tracks = []
        for trk, det in matched_1:
            trk.update(det["bbox"], det["score"])
            matched_tracks.append(trk)

        # 4. Second Association: Low-score detections with remaining unmatched tracks
        matched_2, unmatched_tracks_2, unmatched_low = self._associate(
            unmatched_tracks_1, low_dets, iou_threshold=0.32
        )

        for trk, det in matched_2:
            trk.update(det["bbox"], det["score"])
            matched_tracks.append(trk)

        # 4b. Stage-2.5 Partial-Occlusion Association (Confirmed tracks ONLY -> zero false-positive risk!)
        # Keeps the same Track ID when a person steps behind/emerges from behind a desk, chair, or podium
        # (where full-body <-> head-and-shoulders transition drops standard IoU below 0.32).
        confirmed_unmatched = [t for t in unmatched_tracks_2 if t.hits >= self.min_hits]
        remaining_dets = unmatched_high + unmatched_low
        matched_occ, still_unmatched_confirmed, remaining_after_occ = self._associate_partial_occlusion(
            confirmed_unmatched, remaining_dets
        )
        if matched_occ:
            matched_det_ids = {id(det) for _, det in matched_occ}
            unmatched_high = [d for d in unmatched_high if id(d) not in matched_det_ids]
            matched_trk_ids = {trk.track_id for trk, _ in matched_occ}
            unmatched_tracks_2 = [t for t in unmatched_tracks_2 if t.track_id not in matched_trk_ids]
            for trk, det in matched_occ:
                trk.update(det["bbox"], det["score"])
                matched_tracks.append(trk)

        # 4c. Stage-2.6 Confirmed-Track Proximity Fallback (prevents ID split during rapid close-up swaying)
        confirmed_prox = [t for t in unmatched_tracks_2 if t.hits >= self.min_hits]
        matched_prox, _, _ = self._associate_confirmed_proximity(confirmed_prox, unmatched_high)
        if matched_prox:
            prox_det_ids = {id(det) for _, det in matched_prox}
            unmatched_high = [d for d in unmatched_high if id(d) not in prox_det_ids]
            prox_trk_ids = {trk.track_id for trk, _ in matched_prox}
            unmatched_tracks_2 = [t for t in unmatched_tracks_2 if t.track_id not in prox_trk_ids]
            for trk, det in matched_prox:
                trk.update(det["bbox"], det["score"])
                matched_tracks.append(trk)

        # 5. FastTracker Occlusion Detection & Anti-Drift Dampening
        for trk in unmatched_tracks_2:
            trk.not_matched += 1

            # Check if this unmatched track is occluded by any matched/active track
            occluded = False
            for other in matched_tracks:
                if trk.track_id == other.track_id or other.is_lost:
                    continue
                if is_occluded_by(trk.bbox, other.bbox, iou_thresh=0.45):
                    trk.apply_occlusion(
                        frame_id=self.frame_id,
                        dampen_factor=self.dampen_motion_occ,
                        enlarge_factor=self.enlarge_bbox_occ,
                    )
                    occluded = True
                    break

            if not occluded:
                trk.occluded_len = 0
                # Dampen velocity on confirmed tracks obscured by static obstacles (desks, pillars, monitors)
                if trk.hits >= self.min_hits:
                    trk.kf.x[4:8] *= self.dampen_motion_occ

            # Expire recent occlusion flag after grace period
            if trk.was_recently_occluded and (self.frame_id - trk.last_occluded_frame > self.recent_occ_grace_period):
                trk.was_recently_occluded = False

            # Allow confirmed tracks a slightly longer static-obstacle tolerance (4 updates vs 2) before lost
            lost_thresh = 4 if trk.hits >= max(4, self.min_hits + 1) else 2
            if trk.not_matched > lost_thresh and (not trk.is_occluded or trk.occluded_len > self.active_occ_to_lost_thresh):
                trk.is_lost = True

        # 6. FastTracker IoU-Suppressed Initialization
        # Prevents duplicate track initialization when detector outputs overlapping boxes
        active_now = [t for t in self.tracks if not t.is_lost]

        for det in unmatched_high:
            if det["score"] < self.new_track_thresh:
                continue

            db = det["bbox"]
            suppressed = False
            for act in active_now:
                ab = act.bbox
                if get_iou(db, ab) >= self.init_iou_suppress:
                    suppressed = True
                    break
                contain_c, c_det_area, c_act_area = self._clipped_containment(db, ab)
                if c_det_area < 0.65 * c_act_area and contain_c >= 0.72:
                    suppressed = True
                    break
                # Filter weak limb / raised-arm / shoulder-lobe detections attached to an established track
                if act.hits >= self.min_hits and det["score"] < 0.58 and c_det_area < 0.50 * c_act_area:
                    if contain_c >= 0.58:
                        suppressed = True
                        break
                    ah = max(1.0, float(ab[3] - ab[1]))
                    dw = max(1.0, float(db[2] - db[0]))
                    dh = max(1.0, float(db[3] - db[1]))
                    h_ov = max(0.0, min(float(db[2]), float(ab[2])) - max(float(db[0]), float(ab[0]))) / dw
                    v_ov = max(0.0, min(float(db[3]), float(ab[3])) - max(float(db[1]), float(ab[1]))) / dh
                    if float(db[1]) >= float(ab[1]) + 0.22 * ah and h_ov >= 0.32 and v_ov >= 0.55:
                        suppressed = True
                        break

            # Only spawn new track if it does NOT duplicate or nest/attach inside an existing active track
            if not suppressed:
                new_track = FastTrack(self.next_id, det["bbox"], det["score"], kf_mode=self.kf_mode)
                self.tracks.append(new_track)
                active_now.append(new_track)
                self.next_id += 1

        # 7. Clean up expired tracks (with FastTracker extended occlusion memory)
        alive_tracks = []
        for t in self.tracks:
            # Grant grace period if recently occluded
            is_in_grace = t.was_recently_occluded and (self.frame_id - t.last_occluded_frame <= self.recent_occ_grace_period)
            if not is_in_grace and t.time_since_update > self.track_buffer:
                continue
            alive_tracks.append(t)
        self.tracks = alive_tracks

        # 8. Speaker Lock / Multi-Target Group Weight Management
        self._deduplicate_overlapping_tracks()
        if self.multi_target:
            self._update_group_weights(is_predict_only=False)
        else:
            self._manage_speaker_lock()

        return self._get_tracking_outputs()

    def predict_only(self):
        """Lightweight Kalman-only step for Frame-Skipping (Detect 1, Predict N-1).
        Advances active tracks along their constant-velocity trajectory without running the detector.
        """
        self.frame_id += 1
        for track in self.tracks:
            if not track.is_lost or (self.multi_target and track.group_weight > 0.0):
                # Brake and freeze coasting velocity quickly after missed detections so far boxes never drift aside
                if track.time_since_update >= 2:
                    track.kf.x[4:8] = 0.0
                else:
                    if track.time_since_update == 1:
                        track.kf.x[4:8] *= 0.40
                    track.kf.predict()
                    track.state_history.append(track.kf.x.copy())
        if self.multi_target:
            self._update_group_weights(is_predict_only=True)
        return self._get_tracking_outputs()

    def _clipped_containment(self, small_box, big_box) -> tuple[float, float, float]:
        """Return (containment_ratio, clipped_small_area, clipped_big_area) clamped to visible frame bounds."""
        sx1, sy1, sx2, sy2 = float(small_box[0]), float(small_box[1]), float(small_box[2]), float(small_box[3])
        bx1, by1, bx2, by2 = float(big_box[0]), float(big_box[1]), float(big_box[2]), float(big_box[3])
        if self.frame_size is not None:
            fw, fh = self.frame_size
            sx1 = max(0.0, min(fw, sx1))
            sy1 = max(0.0, min(fh, sy1))
            sx2 = max(0.0, min(fw, sx2))
            sy2 = max(0.0, min(fh, sy2))
            bx1 = max(0.0, min(fw, bx1))
            by1 = max(0.0, min(fh, by1))
            bx2 = max(0.0, min(fw, bx2))
            by2 = max(0.0, min(fh, by2))
        s_area = max(1.0, max(0.0, sx2 - sx1) * max(0.0, sy2 - sy1))
        b_area = max(1.0, max(0.0, bx2 - bx1) * max(0.0, by2 - by1))
        ix1, iy1 = max(sx1, bx1), max(sy1, by1)
        ix2, iy2 = min(sx2, bx2), min(sy2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        return inter / s_area, s_area, b_area

    def _deduplicate_overlapping_tracks(self):
        """Prevent a single person from holding two overlapping active tracks (two yellow dots)."""
        if len(self.tracks) <= 1:
            return
        # Prioritize older tracks with more hits & recent updates
        ordered = sorted(
            self.tracks,
            key=lambda t: (not t.is_lost, t.hits, -t.time_since_update, t.score),
            reverse=True,
        )
        kept = []
        for cand in ordered:
            cb = cand.bbox
            cw = max(1.0, cb[2] - cb[0])
            ccx = 0.5 * (cb[0] + cb[2])
            duplicate = False
            for prev in kept:
                pb = prev.bbox
                pw = max(1.0, pb[2] - pb[0])
                pcx = 0.5 * (pb[0] + pb[2])
                iou = get_iou(cb, pb)
                # Same person split/duplicate if high IoU, clipped nested sub-box, or aligned vertical overlap
                if iou >= 0.52:
                    duplicate = True
                    break
                contain_c, c_area, p_area = self._clipped_containment(cb, pb)
                if prev.hits >= cand.hits and (
                    (c_area < 0.60 * p_area and contain_c >= 0.72)
                    or ((cand.is_lost or cand.score < 0.55) and c_area < 0.55 * p_area and contain_c >= 0.55)
                ):
                    duplicate = True
                    break
                if abs(ccx - pcx) <= 0.35 * min(cw, pw):
                    iy1, iy2 = max(cb[1], pb[1]), min(cb[3], pb[3])
                    v_overlap = max(0.0, iy2 - iy1) / max(1.0, min(cb[3] - cb[1], pb[3] - pb[1]))
                    if v_overlap >= 0.68:
                        duplicate = True
                        break
            if not duplicate:
                kept.append(cand)
        self.tracks = kept

    def _update_group_weights(self, is_predict_only: bool = False):
        """Smoothly ramp membership weight in [0, 1] so people entering/leaving never jerk the camera."""
        step_in = 0.08 if is_predict_only else 0.12   # ~0.35s smooth C0 ramp-in once confirmed
        step_out = 0.05 if is_predict_only else 0.10  # ~0.45s smooth fade-out after coast window
        for t in self.tracks:
            if t.hits < self.min_hits:
                t.group_weight = 0.0
                continue
            if not t.is_lost and t.time_since_update == 0:
                t.group_weight = min(1.0, t.group_weight + step_in)
            elif t.time_since_update <= self.coast_hold_frames or t.is_occluded:
                if is_predict_only and not t.is_lost and t.group_weight < 1.0:
                    t.group_weight = min(1.0, t.group_weight + step_in * 0.5)
            else:
                t.group_weight = max(0.0, t.group_weight - step_out)

    def _associate(self, tracks, detections, iou_threshold, use_ocm: bool = False, ocm_weight: float = 0.12):
        """Greedy matching based on IoU (optionally refined by OC-SORT Observation-Centric Momentum)."""
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(tracks), list(detections)

        if self.kf_mode == "constant_gain":
            t_boxes = [t.bbox for t in tracks]
            d_boxes = [d["bbox"] for d in detections]
            iou_matrix = get_iou_matrix_vec(t_boxes, d_boxes)
        else:
            iou_matrix = np.zeros((len(tracks), len(detections)))
            for i, track in enumerate(tracks):
                for j, det in enumerate(detections):
                    iou_matrix[i, j] = get_iou(track.bbox, det["bbox"])

        score_matrix = iou_matrix.copy()
        if use_ocm and ocm_weight > 0.0:
            for i, track in enumerate(tracks):
                v_obs = track.obs_velocity_dir()
                if v_obs is None or track.last_obs is None:
                    continue
                ox, oy = float(track.last_obs[0]), float(track.last_obs[1])
                for j, det in enumerate(detections):
                    if iou_matrix[i, j] < iou_threshold:
                        continue
                    db = det["bbox"]
                    dcx = 0.5 * (float(db[0]) + float(db[2]))
                    dcy = 0.5 * (float(db[1]) + float(db[3]))
                    cdx, cdy = dcx - ox, dcy - oy
                    cnorm = math.hypot(cdx, cdy)
                    if cnorm < 3.0:
                        continue
                    cos_sim = max(-1.0, min(1.0, (v_obs[0] * cdx + v_obs[1] * cdy) / cnorm))
                    vdc = math.acos(cos_sim) / math.pi  # 0.0 aligned -> 1.0 opposite
                    score_matrix[i, j] = iou_matrix[i, j] - ocm_weight * vdc * float(det["score"])

        matched_pairs = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        while True:
            if len(unmatched_tracks) == 0 or len(unmatched_dets) == 0:
                break
            best_score = -1e9
            best_i, best_j = -1, -1
            for i in unmatched_tracks:
                for j in unmatched_dets:
                    if iou_matrix[i, j] >= iou_threshold and score_matrix[i, j] > best_score:
                        best_score = score_matrix[i, j]
                        best_i, best_j = i, j

            if best_i < 0:
                break

            matched_pairs.append((tracks[best_i], detections[best_j]))
            unmatched_tracks.remove(best_i)
            unmatched_dets.remove(best_j)

        return (
            matched_pairs,
            [tracks[i] for i in unmatched_tracks],
            [detections[j] for j in unmatched_dets],
        )

    def _associate_confirmed_proximity(self, tracks, detections):
        """Associate already-confirmed tracks with high-conf detections during rapid close-up motion."""
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(tracks), list(detections)

        score_matrix = np.full((len(tracks), len(detections)), -99.0, dtype=np.float64)
        for i, trk in enumerate(tracks):
            tb = trk.bbox
            tw = max(1.0, float(tb[2] - tb[0]))
            th = max(1.0, float(tb[3] - tb[1]))
            tcx = 0.5 * (float(tb[0]) + float(tb[2]))
            tcy = 0.5 * (float(tb[1]) + float(tb[3]))
            for j, det in enumerate(detections):
                db = det["bbox"]
                dw = max(1.0, float(db[2] - db[0]))
                dh = max(1.0, float(db[3] - db[1]))
                dcx = 0.5 * (float(db[0]) + float(db[2]))
                dcy = 0.5 * (float(db[1]) + float(db[3]))

                if dw < 0.50 * tw or dw > 2.0 * tw or dh < 0.50 * th or dh > 2.0 * th:
                    continue
                if abs(dcx - tcx) > 0.55 * max(tw, dw) or abs(float(db[1]) - float(tb[1])) > 0.35 * max(th, dh):
                    continue
                iou = get_iou(tb, db)
                t_in_d = db[0] <= tcx <= db[2] and db[1] <= tcy <= db[3]
                d_in_t = tb[0] <= dcx <= tb[2] and tb[1] <= dcy <= tb[3]
                if iou < 0.12 and not (t_in_d or d_in_t):
                    continue
                norm_dist = np.hypot(dcx - tcx, float(db[1]) - float(tb[1])) / max(tw, th, 1.0)
                score_matrix[i, j] = iou - 0.5 * norm_dist

        matched_pairs = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))
        while unmatched_tracks and unmatched_dets:
            best_val = -1.0
            best_i, best_j = -1, -1
            for i in unmatched_tracks:
                for j in unmatched_dets:
                    if score_matrix[i, j] > best_val:
                        best_val = score_matrix[i, j]
                        best_i, best_j = i, j
            if best_val <= -1.0:
                break
            matched_pairs.append((tracks[best_i], detections[best_j]))
            unmatched_tracks.remove(best_i)
            unmatched_dets.remove(best_j)

        return (
            matched_pairs,
            [tracks[i] for i in unmatched_tracks],
            [detections[j] for j in unmatched_dets],
        )

    def _associate_partial_occlusion(self, tracks, detections):
        """Match confirmed tracks across sudden vertical occlusion changes (e.g. stepping behind/out of a desk).

        Handles symmetric transitions:
          - Full-body track -> head/shoulders visible detection (lower body blocked by desk/chair/podium).
          - Upper-body occluded track -> full-body detection when person steps back into view.
        """
        if len(tracks) == 0 or len(detections) == 0:
            return [], list(tracks), list(detections)

        score_matrix = np.full((len(tracks), len(detections)), -1.0, dtype=np.float64)
        for i, trk in enumerate(tracks):
            tb = trk.bbox
            tw = max(1.0, tb[2] - tb[0])
            th = max(1.0, tb[3] - tb[1])
            tcx = 0.5 * (tb[0] + tb[2])
            t_area = tw * th
            t_upper = [tb[0], tb[1], tb[2], tb[1] + 0.58 * th]

            for j, det in enumerate(detections):
                db = det["bbox"]
                dw = max(1.0, db[2] - db[0])
                dh = max(1.0, db[3] - db[1])
                dcx = 0.5 * (db[0] + db[2])

                if abs(dcx - tcx) > 0.42 * max(tw, dw):
                    continue
                if dw < 0.38 * tw or dw > 1.75 * tw:
                    continue

                ix1, iy1 = max(tb[0], db[0]), max(tb[1], db[1])
                ix2, iy2 = min(tb[2], db[2]), min(tb[3], db[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                d_area = dw * dh

                # Case A: Full-body track -> upper-body visible above obstacle
                if 0.22 * th <= dh <= 0.82 * th and abs(db[1] - tb[1]) <= 0.28 * th:
                    contain_det = inter / d_area
                    upper_iou = get_iou(t_upper, db)
                    if contain_det >= 0.65 or upper_iou >= 0.36:
                        score_matrix[i, j] = max(contain_det, upper_iou)
                # Case B: Upper-body track -> full-body re-emerging from behind obstacle (inverse of 0.22 is 4.55)
                elif 1.22 * th <= dh <= 4.60 * th and abs(db[1] - tb[1]) <= 0.28 * dh:
                    contain_trk = inter / t_area
                    if contain_trk >= 0.65:
                        score_matrix[i, j] = contain_trk

        matched_pairs = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        while unmatched_tracks and unmatched_dets:
            best_val = -1.0
            best_i, best_j = -1, -1
            for i in unmatched_tracks:
                for j in unmatched_dets:
                    if score_matrix[i, j] > best_val:
                        best_val = score_matrix[i, j]
                        best_i, best_j = i, j
            if best_val < 0.36:
                break
            matched_pairs.append((tracks[best_i], detections[best_j]))
            unmatched_tracks.remove(best_i)
            unmatched_dets.remove(best_j)

        return (
            matched_pairs,
            [tracks[i] for i in unmatched_tracks],
            [detections[j] for j in unmatched_dets],
        )

    def _manage_speaker_lock(self):
        """Maintain single speaker lock with occlusion resilience and foreground preference."""
        active_tracks = [t for t in self.tracks if not t.is_lost]

        def _lock_cost(trk):
            cx_ref, cy_ref = self.frame_center if self.frame_center is not None else (320.0, 180.0)
            bx = trk.bbox
            cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
            dist = np.hypot(cx - cx_ref, cy - cy_ref)
            # Slight bonus for larger/clearer foreground person vs tiny background head
            area_bonus = 25.0 * min(1.0, np.sqrt(max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))) / 120.0)
            return dist - area_bonus - 30.0 * float(trk.score)

        if self.locked_id is None:
            if self.reid_enrolled:
                return  # Hold lock empty until Semantic Re-ID verifies the enrolled speaker
            confirmed = [t for t in active_tracks if t.hits >= self.min_hits]
            if len(confirmed) > 0:
                best_track = min(confirmed, key=_lock_cost)
                self.locked_id = best_track.track_id
                print(f"[FastTracker] Speaker locked onto Target ID {self.locked_id}", flush=True)
            return

        locked_track = self._get_track_by_id(self.locked_id)
        if locked_track is None:
            self.locked_id = None
            if self.reid_enrolled:
                print("[FastTracker] Enrolled speaker track expired -> SEARCHING-REID", flush=True)
                return
            print("[FastTracker] Lost track expired. Resetting speaker lock.", flush=True)
            confirmed = [t for t in active_tracks if t.hits >= self.min_hits]
            if confirmed:
                best_track = min(confirmed, key=_lock_cost)
                self.locked_id = best_track.track_id
                print(f"[FastTracker] Speaker re-locked onto Target ID {self.locked_id}", flush=True)
            return

        if self.reid_enrolled:
            return  # Do not blind spatial-jump when Re-ID identity protection is active

        # Fast spatial recovery if locked speaker re-emerged after prolonged occlusion outside KF gate
        if locked_track.is_lost and locked_track.time_since_update >= 6 and not locked_track.is_occluded:
            confirmed = [t for t in active_tracks if t.track_id != self.locked_id and t.hits >= max(2, self.min_hits)]
            if len(confirmed) == 1:
                cand = confirmed[0]
                lb, cb = locked_track.bbox, cand.bbox
                dist = np.hypot(0.5 * (lb[0] + lb[2] - cb[0] - cb[2]), 0.5 * (lb[1] + lb[3] - cb[1] - cb[3]))
                max_jump = 1.8 * max(60.0, lb[3] - lb[1], cb[3] - cb[1])
                if dist <= max_jump and cand.score >= self.det_thresh:
                    self.locked_id = cand.track_id
                    print(f"[FastTracker] Spatial re-lock onto Target ID {self.locked_id}", flush=True)

    def _get_track_by_id(self, track_id):
        for t in self.tracks:
            if t.track_id == track_id:
                return t
        return None

    def _get_tracking_outputs(self):
        outputs = []
        if self.multi_target:
            for track in self.tracks:
                if track.group_weight > 0.02:
                    bx = track.bbox
                    coasting = bool(track.is_lost or track.is_occluded or track.time_since_update > 0)
                    outputs.append(
                        (
                            bx[0],
                            bx[1],
                            bx[2],
                            bx[3],
                            track.track_id,
                            coasting,
                            track.score,
                            track.group_weight,
                        )
                    )
            outputs.sort(key=lambda item: item[4])
            return outputs

        if self.locked_id is not None:
            track = self._get_track_by_id(self.locked_id)
            if track is not None:
                outputs.append(
                    (
                        track.bbox[0],
                        track.bbox[1],
                        track.bbox[2],
                        track.bbox[3],
                        track.track_id,
                        track.is_lost or track.is_occluded,
                        track.score,
                        1.0,
                    )
                )
        else:
            for track in self.tracks:
                if not track.is_lost:
                    outputs.append(
                        (
                            track.bbox[0],
                            track.bbox[1],
                            track.bbox[2],
                            track.bbox[3],
                            track.track_id,
                            track.is_occluded,
                            track.score,
                            1.0,
                        )
                    )
        return outputs
