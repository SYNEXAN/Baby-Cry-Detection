"""
Lightweight Pure-NumPy ByteTrack Implementation (0 extra dependencies, <1ms/frame).
- Constant-velocity Kalman Filter per track: [cx, cy, aspect, h, vx, vy, va, vh]
- 2-stage association:
  1) High-confidence detections matched against active tracks
  2) Low-confidence detections matched against remaining active tracks (handles occlusion)
  3) Remaining high-confidence detections matched against recently lost tracks (re-ID)
- Preserves persistent track_id and custom metadata (e.g. smoothed age & role) across motion.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _xyxy_to_xyah(box: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w / h, h], dtype=np.float32)


def _xyah_to_xyxy(xyah: np.ndarray) -> Tuple[int, int, int, int]:
    cx, cy, a, h = float(xyah[0]), float(xyah[1]), max(0.1, float(xyah[2])), max(1.0, float(xyah[3]))
    w = a * h
    return (
        int(round(cx - 0.5 * w)),
        int(round(cy - 0.5 * h)),
        int(round(cx + 0.5 * w)),
        int(round(cy + 0.5 * h)),
    )


def _iou_matrix(boxes_a: List[Tuple[int, int, int, int]], boxes_b: List[Tuple[int, int, int, int]]) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = np.asarray(boxes_a, dtype=np.float32)
    b = np.asarray(boxes_b, dtype=np.float32)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _greedy_match(iou_mat: np.ndarray, min_iou: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Fast greedy IoU assignment (highest IoU pairs first)."""
    n_a, n_b = iou_mat.shape
    if n_a == 0 or n_b == 0:
        return [], list(range(n_a)), list(range(n_b))

    matches: List[Tuple[int, int]] = []
    used_a = set()
    used_b = set()

    flat_indices = np.argsort(iou_mat.ravel())[::-1]
    for flat_idx in flat_indices:
        i = int(flat_idx // n_b)
        j = int(flat_idx % n_b)
        if iou_mat[i, j] < min_iou:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append((i, j))

    unmatched_a = [i for i in range(n_a) if i not in used_a]
    unmatched_b = [j for j in range(n_b) if j not in used_b]
    return matches, unmatched_a, unmatched_b


class STrack:
    """Single tracked object with constant-velocity Kalman Filter & persistent age metadata."""

    _F = np.eye(8, dtype=np.float32)
    for _i in range(4):
        _F[_i, _i + 4] = 1.0
    _H = np.eye(4, 8, dtype=np.float32)

    def __init__(self, track_id: int, box: Tuple[int, int, int, int], score: float) -> None:
        self.track_id = track_id
        self.score = float(score)
        self.box = box
        self.lost_frames = 0
        self.hits = 1

        # Kalman state: [cx, cy, a, h, vx, vy, va, vh]
        xyah = _xyxy_to_xyah(box)
        self.mean = np.zeros(8, dtype=np.float32)
        self.mean[:4] = xyah
        h = max(10.0, float(xyah[3]))
        std = np.array([0.1 * h, 0.1 * h, 0.05, 0.1 * h, 0.05 * h, 0.05 * h, 0.01, 0.05 * h], dtype=np.float32)
        self.cov = np.diag(std ** 2)

        # Persistent metadata for age & role smoothing
        self.meta: Dict[str, Any] = {
            "role": None,
            "ema_age": None,
            "ema_child_prob": None,
            "age_samples": 0,
            "outlier_streak": 0,
        }

    def predict(self) -> Tuple[int, int, int, int]:
        h = max(10.0, float(self.mean[3]))
        std_pos = np.array([0.05 * h, 0.05 * h, 0.02, 0.05 * h], dtype=np.float32)
        std_vel = np.array([0.02 * h, 0.02 * h, 0.005, 0.02 * h], dtype=np.float32)
        Q = np.diag(np.concatenate([std_pos, std_vel]) ** 2)

        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + Q
        # Damp velocity slightly when lost so predicted box doesn't drift off-screen
        if self.lost_frames > 0:
            self.mean[4:] *= 0.7
        return _xyah_to_xyxy(self.mean[:4])

    def update(self, box: Tuple[int, int, int, int], score: float) -> None:
        z = _xyxy_to_xyah(box)
        h = max(10.0, float(self.mean[3]))
        R = np.diag(np.array([0.05 * h, 0.05 * h, 0.05, 0.05 * h], dtype=np.float32) ** 2)

        S = self._H @ self.cov @ self._H.T + R
        K = self.cov @ self._H.T @ np.linalg.inv(S)
        y = z - (self._H @ self.mean)
        self.mean = self.mean + K @ y
        self.cov = (np.eye(8, dtype=np.float32) - K @ self._H) @ self.cov

        self.box = box
        self.score = float(score)
        self.lost_frames = 0
        self.hits += 1


class ByteTracker:
    """Pure-NumPy ByteTrack multi-object tracker."""

    def __init__(
        self,
        track_thresh: float = 0.45,
        low_thresh: float = 0.15,
        match_thresh: float = 0.25,
        low_match_thresh: float = 0.30,
        track_buffer: int = 12,
    ) -> None:
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.low_match_thresh = low_match_thresh
        self.track_buffer = track_buffer

        self._next_id = 1
        self._active_tracks: List[STrack] = []
        self._lost_tracks: List[STrack] = []

    def reset(self) -> None:
        self._next_id = 1
        self._active_tracks = []
        self._lost_tracks = []

    def update(self, detections: List[Tuple[Tuple[int, int, int, int], float]]) -> List[STrack]:
        high_dets = [(b, s) for b, s in detections if s >= self.track_thresh]
        low_dets = [(b, s) for b, s in detections if self.low_thresh <= s < self.track_thresh]

        # Predict new positions for all active & lost tracks
        active_preds = [t.predict() for t in self._active_tracks]
        lost_preds = [t.predict() for t in self._lost_tracks]

        # Stage 1: Match high-confidence detections with active tracks
        iou_1 = _iou_matrix(active_preds, [b for b, _ in high_dets])
        matches_1, unm_active_1, unm_high_1 = _greedy_match(iou_1, self.match_thresh)

        next_active: List[STrack] = []
        for ti, di in matches_1:
            tr = self._active_tracks[ti]
            tr.update(high_dets[di][0], high_dets[di][1])
            next_active.append(tr)

        # Stage 2: Match remaining active tracks with low-confidence detections (occlusion recovery)
        rem_active = [self._active_tracks[i] for i in unm_active_1]
        rem_active_preds = [active_preds[i] for i in unm_active_1]
        iou_2 = _iou_matrix(rem_active_preds, [b for b, _ in low_dets])
        matches_2, unm_active_2, _ = _greedy_match(iou_2, self.low_match_thresh)

        for ti, di in matches_2:
            tr = rem_active[ti]
            tr.update(low_dets[di][0], low_dets[di][1])
            next_active.append(tr)

        # Unmatched active tracks become lost
        newly_lost: List[STrack] = []
        for ti in unm_active_2:
            tr = rem_active[ti]
            tr.lost_frames += 1
            if tr.lost_frames <= self.track_buffer:
                newly_lost.append(tr)

        # Stage 3: Match remaining high-confidence detections with lost tracks
        rem_high = [high_dets[i] for i in unm_high_1]
        iou_3 = _iou_matrix(lost_preds, [b for b, _ in rem_high])
        matches_3, unm_lost_3, unm_high_3 = _greedy_match(iou_3, self.match_thresh)

        for ti, di in matches_3:
            tr = self._lost_tracks[ti]
            tr.update(rem_high[di][0], rem_high[di][1])
            next_active.append(tr)

        kept_lost: List[STrack] = list(newly_lost)
        for ti in unm_lost_3:
            tr = self._lost_tracks[ti]
            tr.lost_frames += 1
            if tr.lost_frames <= self.track_buffer:
                kept_lost.append(tr)

        # Initialize new tracks for remaining high-confidence detections
        for di in unm_high_3:
            box, score = rem_high[di]
            tr = STrack(self._next_id, box, score)
            self._next_id += 1
            next_active.append(tr)

        self._active_tracks = next_active
        self._lost_tracks = kept_lost
        return list(self._active_tracks)
