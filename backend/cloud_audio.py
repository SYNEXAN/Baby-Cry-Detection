"""
Cloud Audio Cry Detection & Cause Classification Module (Google Gemini API)
Uses lightweight NumPy RMS VAD gate + Gemini Audio structured classification.
Shares quota tracking and smart cooldown with CloudVisionDetector.
"""

import io
import logging
import os
import subprocess
import time
import wave
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from gemini_quota import DEFAULT_AUDIO_MODELS, SHARED_QUOTA_MANAGER

logger = logging.getLogger("CloudAudio")

TARGET_SR = 16000

CLASS_VIETNAMESE = {
    "burping": "Cần ợ hơi sau bú (Burping)",
    "needs": "Nhu cầu sinh hoạt (Needs - Đói / Mệt / Tã)",
    "physical_pain": "Đau đớn thể chất / Co thắt bụng (Physical Pain)",
    "scared": "Hoảng sợ / Giật mình đột ngột (Scared)",
}

PROB_LABELS = {
    "burping": "Cần ợ hơi (Burping)",
    "needs": "Nhu cầu sinh hoạt (Needs)",
    "physical_pain": "Đau bụng / Thể chất (Physical Pain)",
    "scared": "Hoảng sợ / Giật mình (Scared)",
}


def _zero_probs() -> Dict[str, float]:
    return {label: 0.0 for label in PROB_LABELS.values()}


def pcm_float32_to_wav_bytes(audio_np: np.ndarray, sample_rate: int = TARGET_SR) -> bytes:
    """Convert mono float32 PCM [-1.0, 1.0] into in-memory 16-bit WAV bytes."""
    clipped = np.clip(audio_np.astype(np.float32), -1.0, 1.0)
    int16_data = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())
    return buf.getvalue()


def extract_audio_from_video(video_path: str, sample_rate: int = TARGET_SR) -> Optional[np.ndarray]:
    """Extract mono 16kHz float32 audio from a video file using ffmpeg (no librosa/moviepy)."""
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-i", video_path,
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        if proc.returncode != 0 or len(proc.stdout) < 4:
            return None
        audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        return audio if audio.size > 0 else None
    except Exception as exc:
        logger.warning("ffmpeg audio extraction skipped/failed for %s: %s", video_path, exc)
        return None


def select_most_active_audio_segment(
    audio_np: np.ndarray,
    sample_rate: int = TARGET_SR,
    max_clip_sec: float = 12.0,
) -> np.ndarray:
    """For short videos, pick the loudest contiguous segment (up to max_clip_sec) so 1 call covers the key audio."""
    max_samples = int(sample_rate * max_clip_sec)
    if audio_np.size <= max_samples:
        return audio_np

    step = max(1, sample_rate)
    best_rms = -1.0
    best_start = 0
    for start in range(0, audio_np.size - max_samples + 1, step):
        seg = audio_np[start : start + max_samples]
        rms = float(np.sqrt(np.mean(np.square(seg.astype(np.float32)))))
        if rms > best_rms:
            best_rms = rms
            best_start = start
    return audio_np[best_start : best_start + max_samples]


class _CryProbabilities(BaseModel):
    burping: float = Field(default=0.0, ge=0.0, le=1.0)
    needs: float = Field(default=0.0, ge=0.0, le=1.0)
    physical_pain: float = Field(default=0.0, ge=0.0, le=1.0)
    scared: float = Field(default=0.0, ge=0.0, le=1.0)


class _GeminiCryResponse(BaseModel):
    is_baby_crying: bool = Field(description="True ONLY if an infant/baby/child is clearly crying or wailing.")
    audio_status: Literal["CRY", "AMBIENT_NOISE", "SILENCE"] = Field(
        description="CRY if baby is crying, SILENCE if quiet, AMBIENT_NOISE for adult speech/fan/music/traffic."
    )
    primary_cause: Literal["burping", "needs", "physical_pain", "scared", "none"] = Field(
        description="Most likely cry cause if is_baby_crying is True, otherwise 'none'."
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence score 0.0 to 1.0")
    probabilities: _CryProbabilities = Field(default_factory=_CryProbabilities)
    short_reason_vi: str = Field(
        default="",
        description="Short Vietnamese description of the sound or cry reason.",
    )


class CloudAudioAnalyzer:
    """
    Lightweight RMS VAD gate + Google Gemini Audio Classifier with shared quota/cooldown.
    """

    def __init__(self):
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if self.gemini_api_key.startswith("your_"):
            self.gemini_api_key = ""
        self.gemini_model = os.getenv("GEMINI_AUDIO_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
        raw_models = os.getenv(
            "GEMINI_AUDIO_MODELS",
            os.getenv("GEMINI_MODELS", DEFAULT_AUDIO_MODELS),
        )
        candidates = ([self.gemini_model] if self.gemini_model else []) + [
            m.strip() for m in raw_models.split(",") if m.strip()
        ]
        self.quota = SHARED_QUOTA_MANAGER
        self.gemini_models = self.quota.deduplicate_models(candidates)
        self.last_model_used: str = ""
        self.silence_rms_thresh = float(os.getenv("SILENCE_RMS_THRESH", "0.008"))
        self.cry_conf_thresh = float(os.getenv("CRY_CONF_THRESH", "0.60"))
        self.timeout_ms = max(10000, int(os.getenv("GEMINI_AUDIO_TIMEOUT_MS", "10000")))

        self._client = None
        if self.gemini_api_key:
            from google import genai
            from google.genai import types as genai_types
            use_vertex = os.getenv("GEMINI_USE_VERTEXAI", "").lower() in ("1", "true", "yes")
            http_opts = genai_types.HttpOptions(timeout=self.timeout_ms)
            self._client = (
                genai.Client(vertexai=True, api_key=self.gemini_api_key, http_options=http_opts)
                if use_vertex
                else genai.Client(api_key=self.gemini_api_key, http_options=http_opts)
            )

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def _make_empty_result(self, status: str, label: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        vad = {
            "is_cry": False,
            "status": status,
            "label": label,
        }
        cry = {
            "primary_cause": "none",
            "vietnamese_cause": label,
            "confidence": 0.0,
            "probabilities": _zero_probs(),
        }
        return vad, cry

    def analyze_video_audio_smart(
        self,
        full_audio: Optional[np.ndarray],
        sample_rate: int = TARGET_SR,
        max_clip_sec: float = 12.0,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Analyze a short video's audio in 1 single API call (skipping completely if silent)."""
        if full_audio is None or full_audio.size < int(sample_rate * 0.25):
            return self._make_empty_result("NO_AUDIO", "Video không có dữ liệu âm thanh")
        segment = select_most_active_audio_segment(full_audio, sample_rate=sample_rate, max_clip_sec=max_clip_sec)
        return self.analyze_audio_chunk(segment, sample_rate=sample_rate)

    def analyze_audio_chunk(
        self,
        audio_np: Optional[np.ndarray],
        sample_rate: int = TARGET_SR,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if audio_np is None or audio_np.size < int(sample_rate * 0.25):
            return self._make_empty_result("NO_AUDIO", "Không có dữ liệu âm thanh")

        # 1. Fast local RMS silence gate to avoid unnecessary API calls
        rms = float(np.sqrt(np.mean(np.square(audio_np.astype(np.float32)))))
        if rms < self.silence_rms_thresh:
            return self._make_empty_result("SILENCE", "Yên tĩnh / Không có tiếng khóc")

        if self._client is None:
            return self._make_empty_result("AMBIENT_NOISE", "Chưa cấu hình GEMINI_API_KEY cho phân tích âm thanh")

        # Normalize amplitude slightly for clearer audio classification
        peak = float(np.max(np.abs(audio_np)))
        norm_audio = audio_np / max(peak, 1e-4) * 0.9 if peak > 0.01 else audio_np
        wav_bytes = pcm_float32_to_wav_bytes(norm_audio, sample_rate=sample_rate)

        from google.genai import types

        prompt = (
            "Listen carefully to this short audio clip from a baby/child safety monitor.\n"
            "1. Determine whether a baby or young child is actively crying (is_baby_crying).\n"
            "   - Do NOT mark adult talking, laughter, TV/music, fan noise, or background chatter as crying.\n"
            "2. If is_baby_crying is true, classify the most likely cry cause into one of 4 clinical categories:\n"
            "   - 'burping': short, rhythmic, slightly strained cry after feeding (needs burping)\n"
            "   - 'needs': steady rhythmic whine/cry for hunger, tiredness, or wet diaper\n"
            "   - 'physical_pain': high-pitched, intense, sudden or piercing wail (colic, belly pain, physical pain)\n"
            "   - 'scared': abrupt startled cry/scream triggered by sudden shock or fear\n"
            "3. Estimate probabilities across the 4 causes (summing roughly to 1.0 when crying, or all 0.0 when not crying)."
        )

        try:
            ordered_models = self.quota.get_candidate_models(self.gemini_models, scope="audio")
            if not ordered_models:
                return self._make_empty_result("AMBIENT_NOISE", "Các model Gemini Audio đang hết quota / cooldown")

            response = None
            last_err = None
            for model_name in ordered_models:
                if self.quota.is_in_cooldown(model_name):
                    continue
                t0 = time.perf_counter()
                try:
                    response = self._client.models.generate_content(
                        model=model_name,
                        contents=[
                            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                            prompt,
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=_GeminiCryResponse,
                            temperature=0.1,
                        ),
                    )
                    self.last_model_used = model_name
                    self.quota.record_success(
                        model_name,
                        scope="audio",
                        usage_metadata=getattr(response, "usage_metadata", None),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                    break
                except Exception as model_exc:
                    last_err = model_exc
                    self.quota.record_failure(model_name, model_exc, scope="audio")

            if response is None:
                raise last_err or RuntimeError("All Gemini audio models failed")

            parsed = response.parsed
            if parsed is None:
                parsed = _GeminiCryResponse.model_validate_json(response.text or "{}")

            is_cry = bool(parsed.is_baby_crying and parsed.confidence >= self.cry_conf_thresh and parsed.primary_cause != "none")
            if not is_cry:
                status = "SILENCE" if parsed.audio_status == "SILENCE" else "AMBIENT_NOISE"
                label = parsed.short_reason_vi.strip() or (
                    "Yên tĩnh / Không có tiếng khóc" if status == "SILENCE" else "Âm thanh môi trường (Không phải tiếng khóc)"
                )
                return self._make_empty_result(status, label)

            cause_key = parsed.primary_cause
            vi_cause = CLASS_VIETNAMESE.get(cause_key, parsed.short_reason_vi or "Tiếng khóc trẻ em")
            probs = {
                PROB_LABELS["burping"]: round(float(parsed.probabilities.burping), 4),
                PROB_LABELS["needs"]: round(float(parsed.probabilities.needs), 4),
                PROB_LABELS["physical_pain"]: round(float(parsed.probabilities.physical_pain), 4),
                PROB_LABELS["scared"]: round(float(parsed.probabilities.scared), 4),
            }

            vad = {
                "is_cry": True,
                "status": "CRY",
                "label": "Phát hiện tiếng khóc trẻ em",
            }
            cry = {
                "primary_cause": cause_key,
                "vietnamese_cause": vi_cause,
                "confidence": float(parsed.confidence),
                "probabilities": probs,
            }
            return vad, cry

        except Exception as exc:
            logger.warning("Gemini audio analysis failed: %s", exc)
            return self._make_empty_result("AMBIENT_NOISE", "Không thể phân tích âm thanh (Lỗi Gemini API)")
