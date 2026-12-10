"""
Cloud Vision Detection Module (Gemini Vision with Multi-Frame Batching + Roboflow Option)
Detects Adults (NGUOI LON) and Babies/Children (TRE EM) without local PyTorch/GPU.
"""

import base64
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, Field

from gemini_quota import DEFAULT_VISION_MODELS, SHARED_QUOTA_MANAGER
from onnx_vision import OnnxPersonAgeDetector

logger = logging.getLogger("CloudVision")

# High-contrast BGR colors matching existing BabeCry UI
COLOR_ADULT = (163, 255, 0)  # Neon Green-Cyan
COLOR_BABY = (50, 50, 255)   # Coral-Red

DEFAULT_ADULT_LABELS = {
    "adult", "adults", "nguoi_lon", "nguoi lon", "teacher",
    "parent", "mother", "father", "caregiver", "woman", "man", "person_adult",
}
DEFAULT_BABY_LABELS = {
    "baby", "babies", "child", "children", "kid", "kids", "infant",
    "toddler", "tre_em", "tre em", "baby_child", "newborn", "preschooler",
}


def compute_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def deduplicate_person_boxes(boxes_data: List[Dict[str, Any]], iou_thresh: float = 0.45) -> List[Dict[str, Any]]:
    if len(boxes_data) <= 1:
        return boxes_data
    sorted_boxes = sorted(boxes_data, key=lambda x: x["conf"], reverse=True)
    keep: List[Dict[str, Any]] = []
    for current in sorted_boxes:
        if not any(compute_iou(current["coords"], kept["coords"]) > iou_thresh for kept in keep):
            keep.append(current)
    return keep


def draw_detection_boxes(frame_bgr: np.ndarray, boxes_data: List[Dict[str, Any]]) -> np.ndarray:
    canvas = frame_bgr.copy()
    for item in boxes_data:
        x1, y1, x2, y2 = item["coords"]
        role = item["role"]
        conf = item["conf"]
        label_name = "NGUOI LON" if role == "adult" else "TRE EM"
        color = COLOR_ADULT if role == "adult" else COLOR_BABY

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        age_val = item.get("age")
        age_str = f" ~{int(round(age_val))}t" if age_val is not None else ""
        tag = f"{label_name}{age_str} {int(conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(canvas, tag, (x1 + 4, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def _extract_json_text(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _parse_label_set(env_name: str, defaults: set) -> set:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return set(defaults)
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


class _GeminiBoxItem(BaseModel):
    role: str = Field(description="Either 'adult' or 'baby' (baby/child/toddler/infant)")
    box_2d: List[int] = Field(description="Bounding box [ymin, xmin, ymax, xmax] scaled 0..1000")
    confidence: float = Field(default=0.85, description="Detection confidence between 0.0 and 1.0")


class _GeminiVisionResponse(BaseModel):
    detections: List[_GeminiBoxItem] = Field(default_factory=list)


class _GeminiBatchFrameItem(BaseModel):
    frame_index: int = Field(description="0-based index of the image in the batch")
    detections: List[_GeminiBoxItem] = Field(default_factory=list)


class _GeminiBatchVisionResponse(BaseModel):
    frames: List[_GeminiBatchFrameItem] = Field(default_factory=list)


class CloudVisionDetector:
    """
    Hybrid Cloud Vision Detector:
    - Gemini Vision with Multi-Frame Batching (384px JPEG q55, 4-6 frames per call)
    - Smart fail-fast cooldown & sticky model via SHARED_QUOTA_MANAGER
    - Optional Roboflow Hosted Serverless Inference API
    """

    def __init__(self):
        self.provider = os.getenv("VISION_PROVIDER", "onnx").strip().lower()
        self._onnx_detector = OnnxPersonAgeDetector() if self.provider in ("auto", "onnx") else None
        self.roboflow_api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
        self.roboflow_model_id = os.getenv("ROBOFLOW_MODEL_ID", "").strip().strip("/")
        self.roboflow_api_url = os.getenv("ROBOFLOW_API_URL", "https://serverless.roboflow.com").rstrip("/")

        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if self.gemini_api_key.startswith("your_"):
            self.gemini_api_key = ""
        self.gemini_model = os.getenv("GEMINI_VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
        self.gemini_max_side = int(os.getenv("GEMINI_VISION_MAX_SIDE", "384"))
        self.gemini_jpeg_quality = max(35, min(85, int(os.getenv("GEMINI_VISION_JPEG_QUALITY", "55"))))
        self.single_timeout_ms = int(os.getenv("GEMINI_VISION_TIMEOUT_MS", "10000"))
        self.batch_timeout_ms = int(os.getenv("GEMINI_VISION_BATCH_TIMEOUT_MS", "16000"))

        raw_models = os.getenv(
            "GEMINI_VISION_MODELS",
            os.getenv("GEMINI_MODELS", DEFAULT_VISION_MODELS),
        )
        candidates = ([self.gemini_model] if self.gemini_model else []) + [
            m.strip() for m in raw_models.split(",") if m.strip()
        ]
        self.quota = SHARED_QUOTA_MANAGER
        self.gemini_models = self.quota.deduplicate_models(candidates)
        self.last_model_used: str = ""

        self.adult_labels = _parse_label_set("ROBOFLOW_ADULT_CLASSES", DEFAULT_ADULT_LABELS)
        self.baby_labels = _parse_label_set("ROBOFLOW_BABY_CLASSES", DEFAULT_BABY_LABELS)

        self._http = httpx.Client(timeout=httpx.Timeout(8.0, connect=3.0))
        self._gemini_client = None
        self._gemini_batch_client = None

        if self.gemini_api_key:
            from google import genai
            from google.genai import types as genai_types
            use_vertex = os.getenv("GEMINI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
            single_opts = genai_types.HttpOptions(timeout=self.single_timeout_ms)
            batch_opts = genai_types.HttpOptions(timeout=self.batch_timeout_ms)
            if use_vertex:
                self._gemini_client = genai.Client(vertexai=True, api_key=self.gemini_api_key, http_options=single_opts)
                self._gemini_batch_client = genai.Client(vertexai=True, api_key=self.gemini_api_key, http_options=batch_opts)
            else:
                self._gemini_client = genai.Client(api_key=self.gemini_api_key, http_options=single_opts)
                self._gemini_batch_client = genai.Client(api_key=self.gemini_api_key, http_options=batch_opts)

    @property
    def onnx_ready(self) -> bool:
        return self._onnx_detector is not None and self._onnx_detector.ready

    @property
    def roboflow_ready(self) -> bool:
        if not self.roboflow_api_key or not self.roboflow_model_id:
            return False
        if self.roboflow_api_key.startswith("your_") or self.roboflow_model_id.startswith("your-"):
            return False
        return True

    @property
    def active_provider(self) -> str:
        if self.provider in ("auto", "onnx") and self.onnx_ready:
            return "onnx"
        if self.provider == "roboflow" and self.roboflow_ready:
            return "roboflow"
        if self._gemini_client is not None:
            return "gemini_fallback" if self.provider in ("roboflow", "onnx") else "gemini"
        return "unconfigured"

    def _classify_label(self, raw_class: str) -> Optional[str]:
        norm = raw_class.strip().lower().replace("-", "_")
        if norm in self.baby_labels or any(tok in norm for tok in ("baby", "child", "kid", "infant", "toddler", "tre")):
            return "baby"
        if norm in self.adult_labels or any(tok in norm for tok in ("adult", "teacher", "parent", "nguoi")):
            return "adult"
        return None

    def _encode_gemini_jpeg(self, frame_bgr: np.ndarray) -> Optional[bytes]:
        h, w = frame_bgr.shape[:2]
        send_img = frame_bgr
        if self.gemini_max_side > 0 and max(h, w) > self.gemini_max_side:
            scale = self.gemini_max_side / float(max(h, w))
            send_img = cv2.resize(
                frame_bgr,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", send_img, [int(cv2.IMWRITE_JPEG_QUALITY), self.gemini_jpeg_quality])
        return buf.tobytes() if ok else None

    def _convert_gemini_boxes(
        self,
        detections: List[_GeminiBoxItem],
        h: int,
        w: int,
        conf_thresh: float,
    ) -> List[Dict[str, Any]]:
        boxes_data: List[Dict[str, Any]] = []
        for det in detections:
            if len(det.box_2d) != 4:
                continue
            conf = float(det.confidence) if det.confidence is not None else 0.85
            if conf <= 0.0:
                conf = 0.85
            elif conf > 1.0:
                conf = min(1.0, conf / 100.0)
            if conf < conf_thresh:
                continue
            role = "baby" if det.role.strip().lower() in ("baby", "child", "infant", "kid", "toddler") else "adult"
            ymin, xmin, ymax, xmax = det.box_2d
            x1_raw = int((xmin / 1000.0) * w)
            y1_raw = int((ymin / 1000.0) * h)
            x2_raw = int((xmax / 1000.0) * w)
            y2_raw = int((ymax / 1000.0) * h)
            x1 = max(0, min(w - 1, min(x1_raw, x2_raw)))
            y1 = max(0, min(h - 1, min(y1_raw, y2_raw)))
            x2 = max(0, min(w - 1, max(x1_raw, x2_raw)))
            y2 = max(0, min(h - 1, max(y1_raw, y2_raw)))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes_data.append({
                "coords": (x1, y1, x2, y2),
                "conf": conf,
                "role": role,
                "raw_class": det.role,
            })
        return boxes_data

    def _detect_roboflow(self, frame_bgr: np.ndarray, conf_thresh: float, iou_thresh: float) -> List[Dict[str, Any]]:
        h, w = frame_bgr.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if not ok:
            return []

        img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        url = f"{self.roboflow_api_url}/{self.roboflow_model_id}"
        params = {
            "api_key": self.roboflow_api_key,
            "confidence": round(conf_thresh * 100, 1) if conf_thresh <= 1.0 else conf_thresh,
            "overlap": round(iou_thresh * 100, 1) if iou_thresh <= 1.0 else iou_thresh,
        }

        resp = self._http.post(
            url,
            params=params,
            content=img_b64,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        resp.raise_for_status()
        data = resp.json()

        boxes_data: List[Dict[str, Any]] = []
        for pred in data.get("predictions", []):
            conf = float(pred.get("confidence", 0.0))
            if conf < conf_thresh:
                continue
            role = self._classify_label(str(pred.get("class", "")))
            if role is None:
                continue

            cx = float(pred.get("x", 0.0))
            cy = float(pred.get("y", 0.0))
            bw = float(pred.get("width", 0.0))
            bh = float(pred.get("height", 0.0))

            x1 = max(0, min(w - 1, int(cx - bw / 2)))
            y1 = max(0, min(h - 1, int(cy - bh / 2)))
            x2 = max(0, min(w - 1, int(cx + bw / 2)))
            y2 = max(0, min(h - 1, int(cy + bh / 2)))
            if x2 <= x1 or y2 <= y1:
                continue

            boxes_data.append({
                "coords": (x1, y1, x2, y2),
                "conf": conf,
                "role": role,
                "raw_class": str(pred.get("class", "")),
            })
        return boxes_data

    def _detect_gemini(self, frame_bgr: np.ndarray, conf_thresh: float) -> List[Dict[str, Any]]:
        if self._gemini_client is None:
            return []
        from google.genai import types

        h, w = frame_bgr.shape[:2]
        jpeg_bytes = self._encode_gemini_jpeg(frame_bgr)
        if not jpeg_bytes:
            return []

        prompt = (
            "Detect all people as 'baby' (infant/toddler/child) or 'adult' (parent/teacher/caregiver). "
            "Return box_2d [ymin, xmin, ymax, xmax] normalized 0..1000."
        )

        ordered_models = self.quota.get_candidate_models(self.gemini_models, scope="vision")
        if not ordered_models:
            raise RuntimeError("All Gemini vision models are currently in quota/cooldown")

        parsed = None
        last_err = None
        for model_name in ordered_models:
            if self.quota.is_in_cooldown(model_name):
                continue
            t0 = time.perf_counter()
            try:
                response = self._gemini_client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=_GeminiVisionResponse,
                        temperature=0.0,
                    ),
                )
                candidate = response.parsed
                if candidate is None:
                    raw_json = _extract_json_text(response.text or "")
                    candidate = _GeminiVisionResponse.model_validate_json(raw_json)
                parsed = candidate
                self.last_model_used = model_name
                self.quota.record_success(
                    model_name,
                    scope="vision",
                    usage_metadata=getattr(response, "usage_metadata", None),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                break
            except Exception as exc:
                last_err = exc
                self.quota.record_failure(model_name, exc, scope="vision")

        if parsed is None:
            raise last_err or RuntimeError("All Gemini vision models failed")

        return self._convert_gemini_boxes(parsed.detections, h, w, conf_thresh)

    def _detect_gemini_batch(
        self,
        frames_bgr: List[np.ndarray],
        conf_thresh: float,
    ) -> List[List[Dict[str, Any]]]:
        """
        Detect people across 2-4 frames in a SINGLE Gemini Vision image call
        by packing frames into a compact 1x2 or 2x2 contact sheet grid.
        Uses ~680 tokens total for 4 frames (4x fewer requests & ~75% lower quota usage).
        """
        if not frames_bgr:
            return []
        if len(frames_bgr) == 1:
            return [self._detect_gemini(frames_bgr[0], conf_thresh=conf_thresh)]
        if self._gemini_batch_client is None:
            return [[] for _ in frames_bgr]

        from google.genai import types

        n = len(frames_bgr)
        cols = 2
        rows = (n + cols - 1) // cols
        cell_w = max(192, min(288, self.gemini_max_side // 2 + 64))
        first_h, first_w = frames_bgr[0].shape[:2]
        cell_h = max(108, int(round(cell_w * (first_h / max(1, first_w)))))

        grid = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
        dims: List[Tuple[int, int]] = []
        for idx, frame in enumerate(frames_bgr):
            h, w = frame.shape[:2]
            dims.append((h, w))
            r, c = divmod(idx, cols)
            resized = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            grid[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = resized

        ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), max(55, self.gemini_jpeg_quality)])
        if not ok:
            return [[] for _ in frames_bgr]

        prompt = (
            f"This image is a {rows}x{cols} grid containing {n} separate video frames. "
            "Detect all people in every panel as 'baby' (infant/toddler/child) or 'adult' (parent/teacher/caregiver). "
            "Return box_2d [ymin, xmin, ymax, xmax] normalized 0..1000 relative to the full grid image."
        )

        ordered_models = self.quota.get_candidate_models(self.gemini_models, scope="vision")
        if not ordered_models:
            raise RuntimeError("All Gemini vision models are currently in quota/cooldown")

        parsed = None
        last_err = None
        for model_name in ordered_models:
            if self.quota.is_in_cooldown(model_name):
                continue
            t0 = time.perf_counter()
            try:
                response = self._gemini_batch_client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=_GeminiVisionResponse,
                        temperature=0.0,
                    ),
                )
                candidate = response.parsed
                if candidate is None:
                    raw_json = _extract_json_text(response.text or "")
                    candidate = _GeminiVisionResponse.model_validate_json(raw_json)
                parsed = candidate
                self.last_model_used = model_name
                self.quota.record_success(
                    model_name,
                    scope="vision",
                    usage_metadata=getattr(response, "usage_metadata", None),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                break
            except Exception as exc:
                last_err = exc
                self.quota.record_failure(model_name, exc, scope="vision")

        if parsed is None:
            raise last_err or RuntimeError("All Gemini batch vision models failed")

        grid_h, grid_w = grid.shape[:2]
        per_frame_boxes: List[List[Dict[str, Any]]] = [[] for _ in range(n)]

        for det in parsed.detections:
            if len(det.box_2d) != 4:
                continue
            conf = float(det.confidence) if det.confidence is not None else 0.85
            if conf <= 0.0:
                conf = 0.85
            elif conf > 1.0:
                conf = min(1.0, conf / 100.0)
            if conf < conf_thresh:
                continue
            role = "baby" if det.role.strip().lower() in ("baby", "child", "infant", "kid", "toddler") else "adult"

            ymin, xmin, ymax, xmax = det.box_2d
            gx1 = (min(xmin, xmax) / 1000.0) * grid_w
            gy1 = (min(ymin, ymax) / 1000.0) * grid_h
            gx2 = (max(xmin, xmax) / 1000.0) * grid_w
            gy2 = (max(ymin, ymax) / 1000.0) * grid_h

            cx = 0.5 * (gx1 + gx2)
            cy = 0.5 * (gy1 + gy2)
            col_idx = max(0, min(cols - 1, int(cx // cell_w)))
            row_idx = max(0, min(rows - 1, int(cy // cell_h)))
            frame_i = row_idx * cols + col_idx
            if frame_i >= n:
                continue

            # Map grid coordinates back into panel [0..cell_w, 0..cell_h] then to original frame dims
            lx1 = max(0.0, min(float(cell_w), gx1 - col_idx * cell_w))
            ly1 = max(0.0, min(float(cell_h), gy1 - row_idx * cell_h))
            lx2 = max(0.0, min(float(cell_w), gx2 - col_idx * cell_w))
            ly2 = max(0.0, min(float(cell_h), gy2 - row_idx * cell_h))

            fh, fw = dims[frame_i]
            x1 = max(0, min(fw - 1, int((lx1 / cell_w) * fw)))
            y1 = max(0, min(fh - 1, int((ly1 / cell_h) * fh)))
            x2 = max(0, min(fw - 1, int((lx2 / cell_w) * fw)))
            y2 = max(0, min(fh - 1, int((ly2 / cell_h) * fh)))
            if x2 <= x1 or y2 <= y1:
                continue

            per_frame_boxes[frame_i].append({
                "coords": (x1, y1, x2, y2),
                "conf": conf,
                "role": role,
                "raw_class": det.role,
            })

        return per_frame_boxes

    def _pack_result(
        self,
        frame_bgr: np.ndarray,
        boxes_data: List[Dict[str, Any]],
        iou_thresh: float,
        provider_used: str,
        vision_ok: bool,
        draw_boxes: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        filtered = deduplicate_person_boxes(boxes_data, iou_thresh=iou_thresh)
        adult_count = sum(1 for b in filtered if b["role"] == "adult")
        baby_count = sum(1 for b in filtered if b["role"] == "baby")
        is_alone = baby_count > 0 and adult_count == 0
        annotated = draw_detection_boxes(frame_bgr, filtered) if draw_boxes else frame_bgr

        return annotated, {
            "adult_count": adult_count,
            "baby_count": baby_count,
            "is_alone": is_alone,
            "boxes": filtered,
            "provider": provider_used,
            "model": self.last_model_used,
            "vision_ok": vision_ok,
        }

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: float = 0.55,
        iou_thresh: float = 0.45,
        draw_boxes: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        boxes_data: List[Dict[str, Any]] = []
        provider_used = self.active_provider
        vision_ok = False

        try:
            if provider_used == "onnx" and self._onnx_detector is not None:
                boxes_data = self._onnx_detector.detect(frame_bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
                self.last_model_used = "yolo11n+scrfd+fairface"
                vision_ok = True
            elif provider_used == "roboflow":
                boxes_data = self._detect_roboflow(frame_bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
                vision_ok = True
            elif provider_used in ("gemini", "gemini_fallback"):
                boxes_data = self._detect_gemini(frame_bgr, conf_thresh=conf_thresh)
                vision_ok = True
        except Exception as exc:
            logger.warning("Vision inference failed (%s): %s", provider_used, exc)
            if provider_used in ("roboflow", "onnx") and self._gemini_client is not None:
                try:
                    provider_used = "gemini_fallback"
                    boxes_data = self._detect_gemini(frame_bgr, conf_thresh=conf_thresh)
                    vision_ok = True
                except Exception as fb_exc:
                    logger.error("Gemini vision fallback also failed: %s", fb_exc)

        return self._pack_result(
            frame_bgr,
            boxes_data,
            iou_thresh=iou_thresh,
            provider_used=provider_used,
            vision_ok=vision_ok,
            draw_boxes=draw_boxes,
        )

    def detect_frames_batch(
        self,
        frames_bgr: List[np.ndarray],
        conf_thresh: float = 0.55,
        iou_thresh: float = 0.45,
        draw_boxes: bool = False,
    ) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
        """Batch-detect multiple frames in 1 Gemini Vision API call (or fallback per-frame for Roboflow)."""
        if not frames_bgr:
            return []
        provider_used = self.active_provider
        if provider_used in ("onnx", "roboflow") or len(frames_bgr) == 1:
            return [
                self.detect_frame(f, conf_thresh=conf_thresh, iou_thresh=iou_thresh, draw_boxes=draw_boxes)
                for f in frames_bgr
            ]

        batch_boxes: List[List[Dict[str, Any]]] = [[] for _ in frames_bgr]
        vision_ok = False
        if provider_used in ("gemini", "gemini_fallback"):
            try:
                batch_boxes = self._detect_gemini_batch(frames_bgr, conf_thresh=conf_thresh)
                vision_ok = True
            except Exception as exc:
                logger.warning("Batch vision inference failed (%s): %s", provider_used, exc)

        return [
            self._pack_result(
                frame,
                boxes,
                iou_thresh=iou_thresh,
                provider_used=provider_used,
                vision_ok=vision_ok,
                draw_boxes=draw_boxes,
            )
            for frame, boxes in zip(frames_bgr, batch_boxes)
        ]
