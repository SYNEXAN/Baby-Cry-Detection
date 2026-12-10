"""
Pure ONNX Runtime CPU Vision Pipeline (Render Free 512MB RAM friendly, 0 PyTorch/GPU):
1. YOLO11n (10.1 MB): Pretrained COCO person detector
2. InsightFace SCRFD det_500m (2.4 MB): Fast face detector (640x640)
3. FairFace ResNet34 ONNX: 9-class age group classifier ('0-2', '3-9', '10-19', '20-29', ...)
   Batches all faces in a frame into 1 ONNX call!
4. Lightweight IoU role tracker: preserves role when a person briefly turns away
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from bytetrack import ByteTracker

logger = logging.getLogger("OnnxVision")

FAIRFACE_AGE_GROUPS = ("0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+")
_FAIRFACE_AGE_MIDPOINTS = np.array([1.0, 6.0, 14.5, 24.5, 34.5, 44.5, 54.5, 64.5, 75.0], dtype=np.float32)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _compute_iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
    if boxes.shape[0] == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


class OnnxPersonAgeDetector:
    """
    Lightweight pure-ONNX Adult vs Baby/Child detector:
    YOLO11n (person) + InsightFace SCRFD (det_500m) + FairFace (age classifier).
    """

    def __init__(self, models_dir: Optional[str] = None) -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.models_dir = models_dir or os.getenv("ONNX_MODELS_DIR", "").strip() or os.path.join(base_dir, "models")
        self.face_det_size = int(os.getenv("FACE_DET_SIZE", "640"))
        self.face_conf_thresh = float(os.getenv("FACE_CONF_THRESH", "0.40"))
        # Age threshold (years): <= age_child_thresh -> baby (TRE EM), > -> adult (NGUOI LON)
        self.age_child_thresh = float(os.getenv("AGE_CHILD_THRESH", "20.0"))
        # Only update track's age score when face detection is clear (avoids noisy profile/blurry faces)
        self.min_age_face_conf = float(os.getenv("MIN_AGE_FACE_CONF", "0.52"))
        # Outlier rejection: ignore sudden age spikes (> max_age_jump years from track average) unless sustained
        self.max_age_jump = float(os.getenv("MAX_AGE_JUMP", "12.0"))
        self.outlier_confirm_frames = int(os.getenv("OUTLIER_CONFIRM_FRAMES", "3"))

        self._yolo_sess = None
        self._yolo_in = ""
        self._yolo_size = 416

        self._face_sess = None
        self._face_in = ""
        self._face_out_names: List[str] = []
        self._center_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

        self._age_sess = None
        self._age_in = ""

        # Persistent ByteTrack multi-object tracker (Kalman Filter + 2-stage association)
        self._tracker = ByteTracker(
            track_thresh=0.45,
            low_thresh=0.15,
            match_thresh=0.25,
            low_match_thresh=0.30,
            track_buffer=12,
        )

        self._load_models()

    def _load_models(self) -> None:
        yolo_path = os.path.join(self.models_dir, "yolo11n.onnx")
        face_path = os.path.join(self.models_dir, "det_500m.onnx")
        age_path = os.path.join(self.models_dir, "fairface.onnx")

        if os.path.isfile(yolo_path) and os.path.isfile(face_path) and not os.path.isfile(age_path):
            try:
                import urllib.request
                os.makedirs(self.models_dir, exist_ok=True)
                logger.info("Downloading fairface.onnx to %s...", age_path)
                urllib.request.urlretrieve(
                    "https://huggingface.co/yakhyo/uniface-weights/resolve/main/fairface.onnx",
                    age_path,
                )
            except Exception as dl_exc:
                logger.warning("Failed to auto-download fairface.onnx: %s", dl_exc)

        if not (os.path.isfile(yolo_path) and os.path.isfile(face_path) and os.path.isfile(age_path)):
            logger.info("ONNX models not all present in %s; skipping ONNX init.", self.models_dir)
            return

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))

            self._yolo_sess = ort.InferenceSession(yolo_path, sess_options=opts, providers=["CPUExecutionProvider"])
            y_inp = self._yolo_sess.get_inputs()[0]
            self._yolo_in = y_inp.name
            if len(y_inp.shape) >= 4 and isinstance(y_inp.shape[2], int) and y_inp.shape[2] > 0:
                self._yolo_size = int(y_inp.shape[2])

            self._face_sess = ort.InferenceSession(face_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self._face_in = self._face_sess.get_inputs()[0].name
            self._face_out_names = [o.name for o in self._face_sess.get_outputs()]

            self._age_sess = ort.InferenceSession(age_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self._age_in = self._age_sess.get_inputs()[0].name

            logger.info(
                "Loaded pure ONNX Vision pipeline (YOLO11n + SCRFD + FairFace) from %s",
                self.models_dir,
            )
        except Exception as exc:
            logger.warning("Failed to initialize ONNX Vision pipeline: %s", exc)
            self._yolo_sess = None
            self._face_sess = None
            self._age_sess = None

    @property
    def ready(self) -> bool:
        return (
            self._yolo_sess is not None
            and self._face_sess is not None
            and self._age_sess is not None
        )

    def reset_tracks(self) -> None:
        self._tracker.reset()

    def _detect_persons(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: float = 0.45,
        iou_thresh: float = 0.45,
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        h, w = frame_bgr.shape[:2]
        sz = self._yolo_size

        scale = min(sz / float(w), sz / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        dw = (sz - nw) / 2.0
        dh = (sz - nh) / 2.0
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))

        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        canvas[top : top + nh, left : left + nw] = resized

        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(blob[None, ...])

        out = self._yolo_sess.run(None, {self._yolo_in: blob})[0]
        preds = out[0].T  # (3549, 84) -> COCO class 0 is person at col 4
        person_scores = preds[:, 4]
        mask = person_scores >= conf_thresh
        if not np.any(mask):
            return []

        sel = preds[mask, :4]
        scores = person_scores[mask]

        x1 = np.clip((sel[:, 0] - sel[:, 2] * 0.5 - left) / scale, 0, w - 1)
        y1 = np.clip((sel[:, 1] - sel[:, 3] * 0.5 - top) / scale, 0, h - 1)
        x2 = np.clip((sel[:, 0] + sel[:, 2] * 0.5 - left) / scale, 0, w - 1)
        y2 = np.clip((sel[:, 1] + sel[:, 3] * 0.5 - top) / scale, 0, h - 1)
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        keep = _nms_xyxy(boxes, scores, iou_thresh=iou_thresh)
        results: List[Tuple[Tuple[int, int, int, int], float]] = []
        for idx in keep:
            bx1, by1, bx2, by2 = [int(v) for v in boxes[idx]]
            if bx2 > bx1 and by2 > by1:
                results.append(((bx1, by1, bx2, by2), float(scores[idx])))
        return results

    def _detect_faces(self, frame_bgr: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """Run InsightFace SCRFD det_500m.onnx (640x640) and return [(x1,y1,x2,y2), score]."""
        h, w = frame_bgr.shape[:2]
        sz = self.face_det_size
        im_ratio = h / float(w)
        if im_ratio > 1.0:
            new_h = sz
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = sz
            new_h = max(1, int(new_w * im_ratio))
        det_scale = new_h / float(h)

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        det_img = np.zeros((sz, sz, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img,
            1.0 / 128.0,
            (sz, sz),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        net_outs = self._face_sess.run(self._face_out_names, {self._face_in: blob})

        fmc = 3
        strides = [8, 16, 32]
        num_anchors = 2

        scores_list: List[np.ndarray] = []
        bboxes_list: List[np.ndarray] = []
        for idx, stride in enumerate(strides):
            scores = net_outs[idx].reshape(-1)
            bbox_preds = net_outs[idx + fmc].reshape(-1, 4) * stride
            fh = sz // stride
            fw = sz // stride
            key = (fh, fw, stride)
            anchor_centers = self._center_cache.get(key)
            if anchor_centers is None:
                yy, xx = np.mgrid[:fh, :fw]
                centers = np.stack([xx, yy], axis=-1).astype(np.float32) * stride
                centers = centers.reshape(-1, 2)
                centers = np.repeat(centers, num_anchors, axis=0)
                self._center_cache[key] = centers
                anchor_centers = centers

            pos_inds = np.where(scores >= self.face_conf_thresh)[0]
            if pos_inds.size == 0:
                continue
            pos_scores = scores[pos_inds]
            pos_centers = anchor_centers[pos_inds]
            pos_deltas = bbox_preds[pos_inds]

            x1 = (pos_centers[:, 0] - pos_deltas[:, 0]) / det_scale
            y1 = (pos_centers[:, 1] - pos_deltas[:, 1]) / det_scale
            x2 = (pos_centers[:, 0] + pos_deltas[:, 2]) / det_scale
            y2 = (pos_centers[:, 1] + pos_deltas[:, 3]) / det_scale
            bboxes_list.append(np.stack([x1, y1, x2, y2], axis=1))
            scores_list.append(pos_scores)

        if not bboxes_list:
            return []

        all_boxes = np.vstack(bboxes_list)
        all_scores = np.concatenate(scores_list)
        keep = _nms_xyxy(all_boxes, all_scores, iou_thresh=0.4)

        faces: List[Tuple[Tuple[int, int, int, int], float]] = []
        for i in keep:
            x1 = int(max(0, min(w - 1, all_boxes[i, 0])))
            y1 = int(max(0, min(h - 1, all_boxes[i, 1])))
            x2 = int(max(0, min(w - 1, all_boxes[i, 2])))
            y2 = int(max(0, min(h - 1, all_boxes[i, 3])))
            if x2 > x1 and y2 > y1:
                faces.append(((x1, y1, x2, y2), float(all_scores[i])))
        return faces

    def _classify_faces_batch(
        self,
        frame_bgr: np.ndarray,
        face_boxes: List[Tuple[int, int, int, int]],
    ) -> List[Tuple[str, float, str]]:
        """Batch-classify all faces in 1 FairFace ONNX call -> [(role, child_prob, age_group)]."""
        if not face_boxes:
            return []
        h, w = frame_bgr.shape[:2]
        batch = []
        for x1, y1, x2, y2 in face_boxes:
            fw = max(1, x2 - x1)
            fh = max(1, y2 - y1)
            pad = int(max(fw, fh) * 0.25)
            cx1 = max(0, x1 - pad)
            cy1 = max(0, y1 - pad)
            cx2 = min(w, x2 + pad)
            cy2 = min(h, y2 + pad)
            crop = cv2.resize(frame_bgr[cy1:cy2, cx1:cx2], (224, 224), interpolation=cv2.INTER_LINEAR)
            img = (crop[:, :, ::-1].astype(np.float32) * (1.0 / 255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
            batch.append(img.transpose(2, 0, 1))

        blob = np.ascontiguousarray(np.stack(batch, axis=0))
        outs = self._age_sess.run(None, {self._age_in: blob})
        age_logits = outs[-1]  # (B, 9)
        age_probs = _softmax(age_logits)

        results: List[Tuple[str, float, str, float]] = []
        for probs in age_probs:
            child_prob = float(probs[0] + probs[1] + probs[2])
            est_age = float(np.dot(probs, _FAIRFACE_AGE_MIDPOINTS))
            top_idx = int(np.argmax(probs))
            age_group = FAIRFACE_AGE_GROUPS[top_idx]
            role = "baby" if est_age <= self.age_child_thresh else "adult"
            results.append((role, child_prob, age_group, est_age))
        return results

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: float = 0.45,
        iou_thresh: float = 0.45,
    ) -> List[Dict[str, Any]]:
        if not self.ready:
            return []

        # Run YOLO11n with low threshold (0.15) so ByteTrack can use 2-stage high/low matching
        self._tracker.track_thresh = min(conf_thresh, 0.45)
        raw_persons = self._detect_persons(frame_bgr, conf_thresh=self._tracker.low_thresh, iou_thresh=iou_thresh)
        active_tracks = self._tracker.update(raw_persons)
        faces = self._detect_faces(frame_bgr)

        # Match faces to tracked person boxes first so we don't waste FairFace calls on background dolls/posters
        matched_face_indices: List[int] = []
        track_face_idx: List[Optional[int]] = [None] * len(active_tracks)
        used_faces = set()

        for t_i, tr in enumerate(active_tracks):
            px1, py1, px2, py2 = tr.box
            ph = max(1, py2 - py1)
            best_fi = None
            best_score = -1.0
            for f_i, (fbox, fconf) in enumerate(faces):
                if f_i in used_faces:
                    continue
                fcx = (fbox[0] + fbox[2]) * 0.5
                fcy = (fbox[1] + fbox[3]) * 0.5
                if px1 <= fcx <= px2 and py1 <= fcy <= (py1 + ph * 0.75):
                    if fconf > best_score:
                        best_score = fconf
                        best_fi = f_i
            if best_fi is not None:
                used_faces.add(best_fi)
                track_face_idx[t_i] = best_fi
                matched_face_indices.append(best_fi)

        # Run FairFace in ONE batched call for all matched person faces
        face_boxes_to_run = [faces[fi][0] for fi in matched_face_indices]
        face_preds = self._classify_faces_batch(frame_bgr, face_boxes_to_run)
        face_pred_map = {fi: pred for fi, pred in zip(matched_face_indices, face_preds)}

        heights = [float(max(1, tr.box[3] - tr.box[1])) for tr in active_tracks]
        max_h = max(heights) if heights else 1.0

        results: List[Dict[str, Any]] = []
        for t_i, tr in enumerate(active_tracks):
            px1, py1, px2, py2 = tr.box
            ph = float(max(1, py2 - py1))
            fi = track_face_idx[t_i]

            ema_child = tr.meta["ema_child_prob"]
            ema_age = tr.meta["ema_age"]
            age_samples = tr.meta["age_samples"]
            outlier_streak = tr.meta["outlier_streak"]
            prev_role = tr.meta["role"]
            age_group: Optional[str] = None

            if fi is not None and fi in face_pred_map:
                _frole, child_p, age_group, est_age = face_pred_map[fi]
                fbox, fconf = faces[fi]
                fw = max(1, fbox[2] - fbox[0])
                fh = max(1, fbox[3] - fbox[1])
                aspect = fw / float(fh)
                is_clear_face = fconf >= self.min_age_face_conf and 0.55 <= aspect <= 1.35

                if is_clear_face or ema_age is None:
                    is_outlier = (
                        ema_age is not None
                        and age_samples >= 2
                        and abs(est_age - ema_age) > self.max_age_jump
                    )
                    if is_outlier:
                        outlier_streak += 1
                        if outlier_streak >= self.outlier_confirm_frames:
                            ema_age = 0.35 * est_age + 0.65 * ema_age
                            ema_child = child_p if ema_child is None else (0.35 * child_p + 0.65 * ema_child)
                            outlier_streak = 0
                    else:
                        outlier_streak = 0
                        alpha = 0.25 if age_samples >= 3 else 0.50
                        ema_child = child_p if ema_child is None else (alpha * child_p + (1.0 - alpha) * ema_child)
                        ema_age = est_age if ema_age is None else (alpha * est_age + (1.0 - alpha) * ema_age)
                        age_samples += 1

            # Decide stable role directly from smoothed ema_age (with +-2y hysteresis)
            if ema_age is not None:
                if prev_role == "baby":
                    role = "adult" if ema_age > (self.age_child_thresh + 2.0) else "baby"
                elif prev_role == "adult":
                    role = "baby" if ema_age < (self.age_child_thresh - 2.0) else "adult"
                else:
                    role = "baby" if ema_age <= self.age_child_thresh else "adult"
            elif prev_role is not None:
                role = prev_role
            elif len(active_tracks) >= 2 and ph < max_h * 0.72:
                role = "baby"
            else:
                role = "adult"

            # Persist updated state on ByteTrack STrack
            tr.meta["role"] = role
            tr.meta["ema_age"] = ema_age
            tr.meta["ema_child_prob"] = ema_child
            tr.meta["age_samples"] = age_samples
            tr.meta["outlier_streak"] = outlier_streak

            tag = age_group or f"id:{tr.track_id}"
            age_val = round(ema_age) if ema_age is not None else None
            results.append({
                "coords": tr.box,
                "conf": float(tr.score),
                "role": role,
                "age": age_val,
                "track_id": tr.track_id,
                "raw_class": f"{role}({tag})",
            })
        return results
