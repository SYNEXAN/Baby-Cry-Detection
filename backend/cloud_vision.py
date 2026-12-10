"""
Cloud Vision Detection Module (Roboflow Hosted Inference API + Gemini Vision Fallback)
Detects Adults (NGUOI LON) and Babies/Children (TRE EM) without local PyTorch/GPU.
"""

import base64
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, Field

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
        tag = f"{label_name} {int(conf * 100)}%"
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


class CloudVisionDetector:
    """
    Hybrid Cloud Vision Detector:
    - Primary: Roboflow Hosted Serverless Inference API (fast, supports custom YOLO11m weights)
    - Fallback: Google Gemini Vision (gemini-2.5-flash) if VISION_PROVIDER=gemini or Roboflow is unconfigured.
    """

    def __init__(self):
        self.provider = os.getenv("VISION_PROVIDER", "gemini").strip().lower()
        self.roboflow_api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
        self.roboflow_model_id = os.getenv("ROBOFLOW_MODEL_ID", "").strip().strip("/")
        self.roboflow_api_url = os.getenv("ROBOFLOW_API_URL", "https://serverless.roboflow.com").rstrip("/")

        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if self.gemini_api_key.startswith("your_"):
            self.gemini_api_key = ""
        self.gemini_model = os.getenv("GEMINI_VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
        self.gemini_max_side = int(os.getenv("GEMINI_VISION_MAX_SIDE", "512"))
        raw_models = os.getenv(
            "GEMINI_VISION_MODELS",
            os.getenv(
                "GEMINI_MODELS",
                "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemma-4-26b-a4b-it,"
                "gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash,gemini-3.7-flash,"
                "gemini-4-hydrogen",
            ),
        )
        candidates = ([self.gemini_model] if self.gemini_model else []) + [
            m.strip() for m in raw_models.split(",") if m.strip()
        ]
        self.gemini_models = list(dict.fromkeys(candidates))
        self._model_cooldown_until: Dict[str, float] = {}
        self.last_model_used: str = ""

        self.adult_labels = _parse_label_set("ROBOFLOW_ADULT_CLASSES", DEFAULT_ADULT_LABELS)
        self.baby_labels = _parse_label_set("ROBOFLOW_BABY_CLASSES", DEFAULT_BABY_LABELS)

        self._http = httpx.Client(timeout=httpx.Timeout(10.0, connect=4.0))
        self._gemini_client = None

        if self.gemini_api_key:
            from google import genai
            from google.genai import types as genai_types
            use_vertex = os.getenv("GEMINI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
            http_opts = genai_types.HttpOptions(timeout=8000)
            self._gemini_client = (
                genai.Client(vertexai=True, api_key=self.gemini_api_key, http_options=http_opts)
                if use_vertex
                else genai.Client(api_key=self.gemini_api_key, http_options=http_opts)
            )

    @property
    def roboflow_ready(self) -> bool:
        if not self.roboflow_api_key or not self.roboflow_model_id:
            return False
        if self.roboflow_api_key.startswith("your_") or self.roboflow_model_id.startswith("your-"):
            return False
        return True

    @property
    def active_provider(self) -> str:
        if self.provider == "roboflow" and self.roboflow_ready:
            return "roboflow"
        if self._gemini_client is not None:
            return "gemini_fallback" if self.provider == "roboflow" else "gemini"
        return "unconfigured"

    def _classify_label(self, raw_class: str) -> Optional[str]:
        norm = raw_class.strip().lower().replace("-", "_")
        if norm in self.baby_labels or any(tok in norm for tok in ("baby", "child", "kid", "infant", "toddler", "tre")):
            return "baby"
        if norm in self.adult_labels or any(tok in norm for tok in ("adult", "teacher", "parent", "nguoi")):
            return "adult"
        return None

    def _detect_roboflow(self, frame_bgr: np.ndarray, conf_thresh: float, iou_thresh: float) -> List[Dict[str, Any]]:
        h, w = frame_bgr.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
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
        send_img = frame_bgr
        if self.gemini_max_side > 0 and max(h, w) > self.gemini_max_side:
            scale = self.gemini_max_side / float(max(h, w))
            send_img = cv2.resize(
                frame_bgr,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", send_img, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if not ok:
            return []

        prompt = (
            "Detect all people as 'baby' (infant/toddler/child) or 'adult' (parent/teacher/caregiver). "
            "Return box_2d [ymin, xmin, ymax, xmax] normalized 0..1000."
        )

        parsed = None
        last_err = None
        now = time.monotonic()
        ordered_models = [m for m in self.gemini_models if self._model_cooldown_until.get(m, 0.0) <= now]
        if not ordered_models:
            ordered_models = list(self.gemini_models)

        for model_name in ordered_models:
            try:
                cfg_kwargs: Dict[str, Any] = {
                    "response_mime_type": "application/json",
                    "response_schema": _GeminiVisionResponse,
                    "temperature": 0.0,
                }
                if model_name.startswith("gemini-") and hasattr(types, "ThinkingConfig"):
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

                try:
                    response = self._gemini_client.models.generate_content(
                        model=model_name,
                        contents=[
                            types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"),
                            prompt,
                        ],
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                except Exception as inner_exc:
                    if "thinking" in str(inner_exc).lower() and "thinking_config" in cfg_kwargs:
                        cfg_kwargs.pop("thinking_config", None)
                        response = self._gemini_client.models.generate_content(
                            model=model_name,
                            contents=[
                                types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"),
                                prompt,
                            ],
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        )
                    else:
                        raise
                candidate = response.parsed
                if candidate is None:
                    raw_json = _extract_json_text(response.text or "")
                    candidate = _GeminiVisionResponse.model_validate_json(raw_json)
                parsed = candidate
                self.last_model_used = model_name
                break
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if "404" in err_str or "400" in err_str or "NOT_FOUND" in err_str or "INVALID_ARGUMENT" in err_str:
                    cooldown = 86400.0
                elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    cooldown = 1800.0 if ("PerDay" in err_str or "daily" in err_str.lower()) else 65.0
                elif "503" in err_str or "UNAVAILABLE" in err_str:
                    cooldown = 30.0
                else:
                    cooldown = 30.0
                self._model_cooldown_until[model_name] = time.monotonic() + cooldown
                logger.warning("Gemini vision model %s failed (cooldown %.0fs): %s", model_name, cooldown, exc)
        if parsed is None:
            raise last_err or RuntimeError("All Gemini vision models failed")

        boxes_data: List[Dict[str, Any]] = []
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

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        conf_thresh: float = 0.55,
        iou_thresh: float = 0.45,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        boxes_data: List[Dict[str, Any]] = []
        provider_used = self.active_provider
        vision_ok = False

        try:
            if provider_used == "roboflow":
                boxes_data = self._detect_roboflow(frame_bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
                vision_ok = True
            elif provider_used in ("gemini", "gemini_fallback"):
                boxes_data = self._detect_gemini(frame_bgr, conf_thresh=conf_thresh)
                vision_ok = True
        except Exception as exc:
            logger.warning("Vision inference failed (%s): %s", provider_used, exc)
            if provider_used == "roboflow" and self._gemini_client is not None:
                try:
                    provider_used = "gemini_fallback"
                    boxes_data = self._detect_gemini(frame_bgr, conf_thresh=conf_thresh)
                    vision_ok = True
                except Exception as fb_exc:
                    logger.error("Gemini vision fallback also failed: %s", fb_exc)

        filtered = deduplicate_person_boxes(boxes_data, iou_thresh=iou_thresh)
        adult_count = sum(1 for b in filtered if b["role"] == "adult")
        baby_count = sum(1 for b in filtered if b["role"] == "baby")
        is_alone = baby_count > 0 and adult_count == 0
        annotated = draw_detection_boxes(frame_bgr, filtered)

        return annotated, {
            "adult_count": adult_count,
            "baby_count": baby_count,
            "is_alone": is_alone,
            "boxes": filtered,
            "provider": provider_used,
            "model": self.last_model_used,
            "vision_ok": vision_ok,
        }
