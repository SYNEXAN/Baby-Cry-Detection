"""
Lightweight Cloud API Backend Server for BabeCry (No PyTorch / No ONNX / No GPU)
- Vision: Google Gemini Vision API with Fast-Start Frame 1 + Multi-Frame Batching (384px JPEG q55) + optional Roboflow
- Audio: NumPy RMS VAD Gate + Google Gemini Audio Cry & Cause Classifier (1-shot for short videos)
- Quota: Shared GeminiQuotaManager with usage_metadata token tracking & exact 429 retryDelay cooldown

Usage:
    cd backend
    cp .env.example .env   # fill GEMINI_API_KEY
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
import json
import os
import shutil
import time
import wave
from pathlib import Path
from typing import AsyncGenerator, List, Optional

import cv2
import numpy as np
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from cloud_audio import CloudAudioAnalyzer, TARGET_SR, extract_audio_from_video
from cloud_vision import CloudVisionDetector, draw_detection_boxes
from gemini_quota import SHARED_QUOTA_MANAGER

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")


def _resolve_video_test_dir() -> Path:
    env_dir = os.getenv("VIDEO_TEST_DIR", "").strip()
    if env_dir and Path(env_dir).exists():
        return Path(env_dir).resolve()
    candidates = [
        BASE_DIR / "VIDEO_TEST",
        BASE_DIR.parent / "frontend" / "VIDEO_TEST",
        BASE_DIR.parent / "Baby-Cry-Detection" / "VIDEO_TEST",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    fallback = BASE_DIR / "VIDEO_TEST"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


VIDEO_TEST_DIR = _resolve_video_test_dir()
TEMP_UPLOADS = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "temp_uploads"))).resolve()
TEMP_UPLOADS.mkdir(parents=True, exist_ok=True)

# Configurable inference parameters
CONF_THRESH = float(os.getenv("CONF_THRESH", "0.55"))
IOU_THRESH = float(os.getenv("IOU_THRESH", "0.45"))
MAX_FRAME_WIDTH = int(os.getenv("MAX_FRAME_WIDTH", "384"))
CLOUD_VIDEO_FPS = float(os.getenv("CLOUD_VIDEO_FPS", "0.5"))
VIDEO_BATCH_SIZE = max(1, min(6, int(os.getenv("VIDEO_BATCH_SIZE", "4"))))
VIDEO_CONCURRENCY = max(1, min(4, int(os.getenv("VIDEO_CONCURRENCY", "2"))))
FIRST_BATCH_SIZE = max(1, min(VIDEO_BATCH_SIZE, int(os.getenv("FIRST_BATCH_SIZE", "1"))))
AUDIO_WINDOW_SEC = float(os.getenv("AUDIO_WINDOW_SEC", "2.5"))
AUDIO_SINGLE_SHOT_MAX_SEC = float(os.getenv("AUDIO_SINGLE_SHOT_MAX_SEC", "25.0"))
AUDIO_COOLDOWN_SEC = float(os.getenv("AUDIO_COOLDOWN_SEC", "3.0"))
ADULT_CONFIRM_FRAMES = int(os.getenv("ADULT_CONFIRM_FRAMES", "2"))
ALONE_GRACE_FRAMES = int(os.getenv("ALONE_GRACE_FRAMES", "2"))

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Initialize Vision & Audio API clients at server startup
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, get_vision_client)
    await loop.run_in_executor(None, get_audio_client)
    yield


app = FastAPI(
    title="BabeCry Cloud API Backend",
    description="Lightweight Cloud-API Multi-Modal Infant Safety & Cry Analysis API (Gemini Vision + Gemini Audio)",
    version="2.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

VISION_CLIENT: Optional[CloudVisionDetector] = None
AUDIO_CLIENT: Optional[CloudAudioAnalyzer] = None
CAMERA_TRACKERS: dict = {}


def get_vision_client() -> CloudVisionDetector:
    global VISION_CLIENT
    if VISION_CLIENT is None:
        VISION_CLIENT = CloudVisionDetector()
    return VISION_CLIENT


def get_audio_client() -> CloudAudioAnalyzer:
    global AUDIO_CLIENT
    if AUDIO_CLIENT is None:
        AUDIO_CLIENT = CloudAudioAnalyzer()
    return AUDIO_CLIENT


class AloneStateTracker:
    """Smooths adult/alone status across consecutive sampled frames."""

    def __init__(self, confirm_frames: int = ADULT_CONFIRM_FRAMES, grace_frames: int = ALONE_GRACE_FRAMES):
        self.confirm_frames = confirm_frames
        self.grace_frames = grace_frames
        self.adult_present_streak = 0
        self.adult_absent_streak = 0
        self.has_confirmed_adult = False
        self.alone_duration_sec = 0.0
        self.last_vad = None
        self.last_cry = None
        self.audio_in_flight = False
        self.last_audio_started_at = 0.0

    def update(self, baby_count: int, adult_count: int, dt: float) -> tuple[bool, float]:
        if adult_count > 0:
            self.adult_present_streak += 1
            self.adult_absent_streak = 0
            if self.adult_present_streak >= self.confirm_frames:
                self.has_confirmed_adult = True
            self.alone_duration_sec = 0.0
            return False, 0.0

        self.adult_present_streak = 0
        if baby_count > 0:
            self.adult_absent_streak += 1
            self.alone_duration_sec += dt
            if self.adult_absent_streak > self.grace_frames:
                self.has_confirmed_adult = False
                return True, self.alone_duration_sec
            return False, 0.0

        self.adult_absent_streak = 0
        self.alone_duration_sec = 0.0
        return False, 0.0


def _resolve_media_path(rel_path: str) -> Path:
    """Safely resolve VIDEO_TEST/... or temp_uploads/... paths."""
    normalized = rel_path.replace("\\", "/").lstrip("/")
    if normalized.startswith("temp_uploads/"):
        target = (TEMP_UPLOADS / normalized[len("temp_uploads/"):]).resolve()
        allowed_root = TEMP_UPLOADS
    elif normalized.startswith("VIDEO_TEST/"):
        target = (VIDEO_TEST_DIR / normalized[len("VIDEO_TEST/"):]).resolve()
        allowed_root = VIDEO_TEST_DIR
    else:
        raise HTTPException(status_code=403, detail="Duong dan tap tin khong hop le.")

    if not str(target).startswith(str(allowed_root)):
        raise HTTPException(status_code=403, detail="Khong co quyen truy cap tap tin ngoai thu muc.")
    if not target.exists():
        raise HTTPException(status_code=404, detail="Tap tin video khong ton tai.")
    return target


def _normalize_boxes(boxes: List[dict], fw: int, fh: int) -> List[dict]:
    w = max(1, fw)
    h = max(1, fh)
    out = []
    for b in boxes:
        item = {
            "role": b["role"],
            "conf": round(float(b["conf"]), 3),
            "x1": round(b["coords"][0] / w, 4),
            "y1": round(b["coords"][1] / h, 4),
            "x2": round(b["coords"][2] / w, 4),
            "y2": round(b["coords"][3] / h, 4),
        }
        if b.get("age") is not None:
            item["age"] = int(round(b["age"]))
        if b.get("track_id") is not None:
            item["track_id"] = int(b["track_id"])
        out.append(item)
    return out


def _build_fusion_status(
    confirmed_alone: bool,
    alone_dur: float,
    cur_baby: int,
    has_confirmed_adult: bool,
    is_crying: bool,
    cause_str: str,
    max_baby: int = 0,
    cur_adult: int = 0,
    is_camera: bool = False,
) -> dict:
    if confirmed_alone and is_crying:
        return {
            "badge": "CRITICAL",
            "color": "#DC2626",
            "title": "NGUY HIỂM: TRẺ Ở MỘT MÌNH VÀ ĐANG KHÓC",
            "description": f"Trẻ đang ở một mình ({alone_dur:.1f}s) và khóc do: {cause_str}.",
        }
    if confirmed_alone and not is_crying:
        return {
            "badge": "WARNING",
            "color": "#D97706",
            "title": "CẢNH BÁO: TRẺ Ở MỘT MÌNH (CHƯA KHÓC)",
            "description": f"Trẻ đang ở một mình ({alone_dur:.1f}s) không có người lớn bên cạnh.",
        }
    if is_crying and cur_baby > 0:
        return {
            "badge": "ATTENTION",
            "color": "#2563EB",
            "title": "CHÚ Ý: TRẺ ĐANG KHÓC (CÓ NGƯỜI LỚN TRÔNG COI)",
            "description": f"Có người lớn bên cạnh, trẻ đang khóc do: {cause_str}.",
        }
    if is_camera and cur_baby == 0 and cur_adult == 0:
        return {
            "badge": "EMPTY",
            "color": "#64748B",
            "title": "PHÒNG TRỐNG: KHÔNG PHÁT HIỆN NGƯỜI",
            "description": "Không phát hiện người nào trong khung hình hiện tại.",
        }
    if cur_baby > 0 or max_baby > 0 or has_confirmed_adult:
        return {
            "badge": "SAFE",
            "color": "#059669",
            "title": "AN TOÀN: CÓ NGƯỜI LỚN CHĂM SÓC",
            "description": "Trạng thái bình thường: Có người lớn trông nom.",
        }
    return {
        "badge": "EMPTY",
        "color": "#64748B",
        "title": "PHÒNG TRỐNG: KHÔNG PHÁT HIỆN TRẺ",
        "description": "Không phát hiện trẻ nhỏ trong khung hình hiện tại.",
    }


def _format_audio_texts(vad: dict, cry: dict, is_camera: bool = False) -> tuple[str, str]:
    if vad.get("is_cry"):
        return (
            "Phát hiện âm thanh tiếng khóc",
            f"{cry['vietnamese_cause']} ({cry['confidence'] * 100:.1f}%)",
        )
    status = vad.get("status")
    if status == "PENDING":
        return (
            "Đang phân tích luồng âm thanh...",
            vad.get("label", "Đang kiểm tra tiếng khóc..."),
        )
    if status == "AMBIENT_NOISE":
        return (
            "Tiếng ồn môi trường / Tiếng quạt (Không phải tiếng khóc)",
            vad.get("label", "Yên tĩnh / Bình thường"),
        )
    if status == "SILENCE":
        return (
            "Yên tĩnh / Không có tiếng khóc",
            vad.get("label", "Yên tĩnh / Bình thường"),
        )
    return (
        "Không có luồng âm thanh từ micro" if is_camera else "Video không có luồng âm thanh",
        vad.get("label", "Không có dữ liệu âm thanh"),
    )


def _resolve_frontend_dir() -> Optional[Path]:
    env_dir = os.getenv("FRONTEND_DIR", "").strip()
    if env_dir and (Path(env_dir) / "index.html").exists():
        return Path(env_dir).resolve()
    candidates = [
        BASE_DIR / "frontend",
        BASE_DIR.parent / "frontend",
    ]
    for path in candidates:
        if (path / "index.html").exists():
            return path.resolve()
    return None


FRONTEND_DIR = _resolve_frontend_dir()


@app.get("/")
async def serve_frontend():
    if FRONTEND_DIR is not None and (FRONTEND_DIR / "index.html").exists():
        return FileResponse(FRONTEND_DIR / "index.html")
    return await health_check()


@app.get("/health")
async def health_check():
    vision = get_vision_client()
    audio = get_audio_client()
    return JSONResponse(content={
        "status": "ok",
        "service": "BabeCry Cloud API Backend",
        "vision_provider": vision.active_provider,
        "roboflow_configured": vision.roboflow_ready,
        "gemini_configured": audio.is_configured,
        "video_batch_size": VIDEO_BATCH_SIZE,
        "video_concurrency": VIDEO_CONCURRENCY,
        "video_test_dir": str(VIDEO_TEST_DIR),
        "quota": SHARED_QUOTA_MANAGER.get_status(),
    })


@app.get("/api/quota")
async def get_quota_status():
    """Local Gemini token/request usage and live cooldown status per model."""
    return JSONResponse(content=SHARED_QUOTA_MANAGER.get_status())


@app.get("/api/examples")
async def get_test_examples():
    candidate_files = [
        "yts4.mp4",
        "mixkit.mp4",
        "280167556-female-teacher-checking-kids-d.mp4",
        "fromYout10s.mp4",
        "Burping.mp4",
        "Need(Hungry).mp4",
        "Need(Ta_uot).mp4",
        "PainByColic.mp4",
    ]
    examples = []
    for filename in candidate_files:
        if (VIDEO_TEST_DIR / filename).exists():
            thumb_name = os.path.splitext(filename)[0] + ".jpg"
            examples.append({
                "filename": filename,
                "path": f"VIDEO_TEST/{filename}",
                "thumbnail_url": f"thumbnails/{thumb_name}",
            })
    return JSONResponse(content={"examples": examples})


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Ten tap tin khong hop le.")

    safe_name = os.path.basename(file.filename).replace(" ", "_")
    target_path = TEMP_UPLOADS / safe_name

    total_bytes = 0
    chunk_size = 1024 * 1024  # 1 MB chunks to minimize RAM footprint on Render Free (512MB)
    try:
        with open(target_path, "wb") as f:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                total_bytes += len(chunk)
    finally:
        await file.close()

    return JSONResponse(content={
        "status": "success",
        "filename": safe_name,
        "path": f"temp_uploads/{safe_name}",
        "size_mb": round(total_bytes / (1024 * 1024), 2),
    })


def _load_wav_float32(wav_path: Path) -> Optional[np.ndarray]:
    """Read a 16-bit mono PCM WAV file into float32 [-1.0, 1.0] without spawning ffmpeg."""
    if not wav_path.is_file():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_frames = wf.getnframes()
            if n_frames <= 0:
                return None
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(n_frames)
        if sampwidth == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return None
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        return arr if arr.size > 0 else None
    except Exception:
        return None


def _prune_old_bundles(max_keep: int = 8) -> None:
    try:
        bundles = sorted(
            [p for p in TEMP_UPLOADS.iterdir() if p.is_dir() and p.name.endswith(".bundle")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in bundles[max_keep:]:
            shutil.rmtree(old, ignore_errors=True)
    except Exception:
        pass


@app.post("/api/upload-compressed")
async def upload_compressed_bundle(
    filename: str = Form("video.mp4"),
    meta: str = Form(...),
    frames: List[UploadFile] = File(...),
    audio: Optional[UploadFile] = File(None),
):
    """Receive lightweight client-compressed 384px JPEG frames + 16kHz mono WAV bundle."""
    if not frames:
        raise HTTPException(status_code=400, detail="Khong co khung hinh nao trong goi nen.")

    try:
        meta_obj = json.loads(meta)
    except Exception:
        raise HTTPException(status_code=400, detail="Du lieu meta JSON khong hop le.")

    safe_name = os.path.basename(filename).replace(" ", "_")
    stem = Path(safe_name).stem or "video"
    bundle_name = f"{stem}_{int(time.time() * 1000)}.bundle"
    bundle_dir = TEMP_UPLOADS / bundle_name
    frames_dir = bundle_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    saved_frames: List[str] = []
    try:
        for idx, up_frame in enumerate(frames):
            data = await up_frame.read()
            await up_frame.close()
            if not data:
                continue
            fname = f"{idx:04d}.jpg"
            with open(frames_dir / fname, "wb") as f:
                f.write(data)
            saved_frames.append(fname)
            total_bytes += len(data)

        has_audio = False
        if audio is not None:
            audio_bytes = await audio.read()
            await audio.close()
            if audio_bytes:
                with open(bundle_dir / "audio.wav", "wb") as af:
                    af.write(audio_bytes)
                total_bytes += len(audio_bytes)
                has_audio = True

        if not saved_frames:
            shutil.rmtree(bundle_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Khong luu duoc khung hinh nao.")

        timestamps = meta_obj.get("timestamps") or []
        if len(timestamps) < len(saved_frames):
            fps_val = float(meta_obj.get("fps") or 1.0)
            timestamps = [round(i / max(0.2, fps_val), 2) for i in range(len(saved_frames))]
        else:
            timestamps = [float(t) for t in timestamps[:len(saved_frames)]]

        bundle_meta = {
            "filename": safe_name,
            "duration_sec": float(meta_obj.get("duration_sec") or (timestamps[-1] if timestamps else 0.0)),
            "fps": float(meta_obj.get("fps") or 1.0),
            "frame_files": saved_frames,
            "timestamps": timestamps,
            "has_audio": has_audio,
        }
        with open(bundle_dir / "meta.json", "w", encoding="utf-8") as mf:
            json.dump(bundle_meta, mf)

        _prune_old_bundles(max_keep=8)
    except HTTPException:
        raise
    except Exception as exc:
        shutil.rmtree(bundle_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Loi luu goi video nen: {exc}")

    return JSONResponse(content={
        "status": "success",
        "filename": safe_name,
        "path": f"temp_uploads/{bundle_name}",
        "size_mb": round(total_bytes / (1024 * 1024), 2),
        "compressed": True,
        "frame_count": len(saved_frames),
    })


@app.get("/api/video")
async def serve_video(path: str = Query(...)):
    clean_path = _resolve_media_path(path)
    return FileResponse(clean_path, media_type="video/mp4")


@app.post("/api/analyze/frame")
async def analyze_live_frame(
    frame: UploadFile = File(...),
    audio_b64: Optional[str] = Form(None),
    session_id: str = Form("default"),
    dt_sec: float = Form(0.5),
    overlay_only: int = Form(0),
):
    """Real-time single-frame + rolling-audio analysis using Gemini / Roboflow APIs."""
    img_bytes = await frame.read()
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Khong doc duoc khung hinh anh.")

    h, w = img_bgr.shape[:2]
    if w > MAX_FRAME_WIDTH:
        scale = MAX_FRAME_WIDTH / float(w)
        img_bgr = cv2.resize(img_bgr, (MAX_FRAME_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)

    tracker = CAMERA_TRACKERS.setdefault(session_id, AloneStateTracker())
    if len(CAMERA_TRACKERS) > 20:
        oldest_key = next(iter(CAMERA_TRACKERS))
        if oldest_key != session_id:
            CAMERA_TRACKERS.pop(oldest_key, None)

    vision = get_vision_client()
    audio_analyzer = get_audio_client()
    loop = asyncio.get_running_loop()

    audio_np = None
    if audio_b64:
        try:
            raw_pcm = base64.b64decode(audio_b64)
            if len(raw_pcm) >= 4:
                audio_np = np.frombuffer(raw_pcm, dtype=np.float32).copy()
        except Exception:
            audio_np = None

    # Trigger Gemini Audio in the background (NON-BLOCKING) so Vision stays fast/realtime!
    now = time.monotonic()
    if (
        audio_np is not None
        and not tracker.audio_in_flight
        and (now - tracker.last_audio_started_at) >= AUDIO_COOLDOWN_SEC
    ):
        tracker.audio_in_flight = True
        tracker.last_audio_started_at = now

        async def _bg_audio(chunk: np.ndarray):
            try:
                vad_res, cry_res = await loop.run_in_executor(
                    None, lambda: audio_analyzer.analyze_audio_chunk(chunk, TARGET_SR)
                )
                tracker.last_vad, tracker.last_cry = vad_res, cry_res
            finally:
                tracker.audio_in_flight = False

        asyncio.create_task(_bg_audio(audio_np))

    annotated_bgr, metrics = await loop.run_in_executor(
        None,
        lambda: vision.detect_frame(
            img_bgr,
            conf_thresh=CONF_THRESH,
            iou_thresh=IOU_THRESH,
            draw_boxes=not bool(overlay_only),
        ),
    )

    if tracker.last_vad is not None and tracker.last_cry is not None:
        vad, cry = tracker.last_vad, tracker.last_cry
    else:
        vad, cry = audio_analyzer.analyze_audio_chunk(None, TARGET_SR)

    frame_b64 = ""
    if not overlay_only:
        ok, buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            raise HTTPException(status_code=500, detail="Loi ma hoa khung hinh.")
        frame_b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")

    fh, fw = img_bgr.shape[:2]
    norm_boxes = _normalize_boxes(metrics.get("boxes", []), fw, fh)

    cur_baby = metrics["baby_count"]
    cur_adult = metrics["adult_count"]
    confirmed_alone, alone_dur = tracker.update(cur_baby, cur_adult, dt_sec)

    fusion = _build_fusion_status(
        confirmed_alone=confirmed_alone,
        alone_dur=alone_dur,
        cur_baby=cur_baby,
        has_confirmed_adult=tracker.has_confirmed_adult,
        is_crying=vad["is_cry"],
        cause_str=cry["vietnamese_cause"],
        cur_adult=cur_adult,
        is_camera=True,
    )
    audio_text, cause_text = _format_audio_texts(vad, cry, is_camera=True)

    vision_text = (
        f"Trực tiếp (Camera) | Trẻ em: {cur_baby} | Người lớn: {cur_adult} | "
        f"Một mình: {alone_dur:.1f}s"
    )

    return JSONResponse(content={
        "frame_b64": frame_b64,
        "boxes": norm_boxes,
        "vision_ok": metrics.get("vision_ok", True),
        "model_used": metrics.get("model", ""),
        "is_alone": confirmed_alone,
        "badge": fusion["badge"],
        "color": fusion["color"],
        "title": f"[{fusion['badge']}] {fusion['title']}",
        "description": fusion["description"],
        "vision_text": vision_text,
        "audio_text": audio_text,
        "cause_text": cause_text,
        "vision_provider": metrics.get("provider", "unknown"),
    })


@app.get("/api/analyze/stream")
async def stream_analysis(
    request: Request,
    video_path: str = Query(...),
    overlay_only: int = Query(1),
):
    """
    Fast SSE endpoint streaming Cloud API fusion metrics for a video:
    - Parallel audio extraction (non-blocking)
    - Fast cap.grab() frame skipping
    - Multi-frame batching (VIDEO_BATCH_SIZE frames per Gemini Vision call)
    - Lightweight JSON boxes overlay by default (overlay_only=1) for 30 FPS frontend playback
    """
    clean_path = _resolve_media_path(video_path)
    vision = get_vision_client()
    audio_analyzer = get_audio_client()

    async def sse_generator() -> AsyncGenerator[str, None]:
        loop = asyncio.get_running_loop()
        # 2KB invisible SSE comment forces Render/Cloudflare proxies to disable response buffering
        sse_flush_padding = ":" + (" " * 2048) + "\n\n"
        yield sse_flush_padding

        is_bundle = clean_path.is_dir() and (clean_path / "meta.json").is_file()
        bundle_meta = None
        cap = None
        if is_bundle:
            try:
                with open(clean_path / "meta.json", "r", encoding="utf-8") as mf:
                    bundle_meta = json.load(mf)
            except Exception:
                yield f"data: {json.dumps({'event': 'done'})}\n\n"
                return
        else:
            cap = cv2.VideoCapture(str(clean_path))
            if not cap.isOpened():
                yield f"data: {json.dumps({'event': 'done'})}\n\n"
                return

        # Start audio extraction right away in parallel with Gemini Vision HTTP call (~0.1s ffmpeg)
        audio_extract_fut = None
        audio_extract_started = False
        active_audio_task: Optional[asyncio.Task] = None
        full_audio: Optional[np.ndarray] = None
        audio_extracted = False
        short_video_audio_triggered = False

        def _start_audio_extraction():
            nonlocal audio_extract_fut, audio_extract_started
            if audio_extract_started:
                return
            audio_extract_started = True
            if is_bundle:
                audio_extract_fut = loop.run_in_executor(
                    None, lambda: _load_wav_float32(clean_path / "audio.wav")
                )
            else:
                audio_extract_fut = loop.run_in_executor(
                    None, lambda: extract_audio_from_video(str(clean_path), TARGET_SR)
                )

        _start_audio_extraction()

        try:
            if is_bundle:
                bundle_frames = bundle_meta.get("frame_files", [])
                bundle_timestamps = bundle_meta.get("timestamps", [])
                fps = float(bundle_meta.get("fps") or 1.0)
                total_frames = len(bundle_frames)
                video_duration_sec = float(bundle_meta.get("duration_sec") or 0.0)
                frame_step = 1
            else:
                bundle_frames = []
                bundle_timestamps = []
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                video_duration_sec = (total_frames / fps) if total_frames > 0 else 0.0
                frame_step = max(1, int(round(fps / max(0.2, CLOUD_VIDEO_FPS))))

            effective_batch_size = VIDEO_BATCH_SIZE
            effective_concurrency = VIDEO_CONCURRENCY
            is_short_video = video_duration_sec > 0 and video_duration_sec <= AUDIO_SINGLE_SHOT_MAX_SEC

            tracker = AloneStateTracker()
            prev_time_sec = 0.0
            max_baby = 0
            sampled_count = 0
            unattended_samples = 0
            last_audio_bucket = -1
            last_valid_boxes = []
            consecutive_vision_errors = 0
            vad = {"is_cry": False, "status": "PENDING", "label": "Đang kiểm tra tiếng khóc..."}
            cry = {
                "primary_cause": "none",
                "vietnamese_cause": "Đang kiểm tra tiếng khóc...",
                "confidence": 0.0,
                "probabilities": {},
            }
            last_step_state = {
                "confirmed_alone": False,
                "alone_dur": 0.0,
                "cur_baby": 0,
                "pct_done": 0,
                "emitted_audio_status": "PENDING",
            }

            frame_idx = 0
            eof = False
            pending_batches = deque()
            first_batch_queued = False
            first_frame_yielded = False

            def _read_next_sampled():
                nonlocal frame_idx, prev_time_sec, eof
                if is_bundle:
                    while frame_idx < len(bundle_frames):
                        idx = frame_idx
                        frame_idx += 1
                        img_path = clean_path / "frames" / bundle_frames[idx]
                        f_bgr = cv2.imread(str(img_path))
                        if f_bgr is None:
                            continue
                        cur_t = float(bundle_timestamps[idx]) if idx < len(bundle_timestamps) else (idx / max(0.2, fps))
                        dt = max(0.0, cur_t - prev_time_sec)
                        prev_time_sec = cur_t
                        return (idx + 1, cur_t, dt, f_bgr)
                    eof = True
                    return None

                while True:
                    # Use fast cap.grab() for skipped frames; decode BGR only on sampled frames
                    if not cap.grab():
                        eof = True
                        return None
                    frame_idx += 1
                    if (frame_idx - 1) % frame_step != 0:
                        continue
                    ret, f_bgr = cap.retrieve()
                    if not ret or f_bgr is None:
                        eof = True
                        return None
                    h, w = f_bgr.shape[:2]
                    if w > MAX_FRAME_WIDTH:
                        scale = MAX_FRAME_WIDTH / float(w)
                        f_bgr = cv2.resize(f_bgr, (MAX_FRAME_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
                    cur_t = frame_idx / fps
                    dt = max(0.0, cur_t - prev_time_sec)
                    prev_time_sec = cur_t
                    return (frame_idx, cur_t, dt, f_bgr)

            def _read_next_batch(limit: int):
                items = []
                while not eof and len(items) < limit:
                    item = _read_next_sampled()
                    if item is None:
                        break
                    items.append(item)
                return items

            def _fill_pending_batches(max_in_flight: int = effective_concurrency):
                nonlocal first_batch_queued
                while not eof and len(pending_batches) < max_in_flight:
                    # Send Batch 1 with FIRST_BATCH_SIZE (default 2 frames = ~2s buffer) for fast startup,
                    # then use full VIDEO_BATCH_SIZE (4 frames = ~4s) for all subsequent batches.
                    batch_limit = FIRST_BATCH_SIZE if not first_batch_queued else effective_batch_size
                    batch_items = _read_next_batch(batch_limit)
                    if not batch_items:
                        break
                    first_batch_queued = True
                    batch_frames = [it[3] for it in batch_items]
                    need_draw = not bool(overlay_only)
                    fut = loop.run_in_executor(
                        None,
                        lambda imgs=batch_frames, draw=need_draw: vision.detect_frames_batch(
                            imgs,
                            conf_thresh=CONF_THRESH,
                            iou_thresh=IOU_THRESH,
                            draw_boxes=draw,
                        ),
                    )
                    pending_batches.append((batch_items, fut))

            def _maybe_trigger_audio(cur_t: float):
                nonlocal full_audio, audio_extracted, short_video_audio_triggered, last_audio_bucket, active_audio_task
                if not audio_extracted and audio_extract_fut is not None and audio_extract_fut.done():
                    audio_extracted = True
                    try:
                        full_audio = audio_extract_fut.result()
                    except Exception:
                        full_audio = None
                    if full_audio is None or full_audio.size < int(TARGET_SR * 0.25):
                        tracker.last_vad, tracker.last_cry = audio_analyzer.analyze_audio_chunk(None, TARGET_SR)

                if full_audio is None or full_audio.size < int(TARGET_SR * 0.25) or tracker.audio_in_flight:
                    return

                if is_short_video:
                    if short_video_audio_triggered:
                        return
                    short_video_audio_triggered = True
                    tracker.audio_in_flight = True

                    async def _bg_short_audio(audio_arr: np.ndarray):
                        try:
                            vad_res, cry_res = await loop.run_in_executor(
                                None, lambda: audio_analyzer.analyze_video_audio_smart(audio_arr, TARGET_SR)
                            )
                            tracker.last_vad, tracker.last_cry = vad_res, cry_res
                        finally:
                            tracker.audio_in_flight = False

                    active_audio_task = asyncio.create_task(_bg_short_audio(full_audio))
                    return

                audio_bucket = int(cur_t // AUDIO_WINDOW_SEC)
                if audio_bucket != last_audio_bucket:
                    last_audio_bucket = audio_bucket
                    end_sample = int(min(full_audio.size, max(TARGET_SR * AUDIO_WINDOW_SEC, cur_t * TARGET_SR)))
                    start_sample = int(max(0, end_sample - TARGET_SR * AUDIO_WINDOW_SEC))
                    audio_chunk = full_audio[start_sample:end_sample]
                    tracker.audio_in_flight = True

                    async def _bg_stream_audio(chunk: np.ndarray):
                        try:
                            vad_res, cry_res = await loop.run_in_executor(
                                None, lambda: audio_analyzer.analyze_audio_chunk(chunk, TARGET_SR)
                            )
                            tracker.last_vad, tracker.last_cry = vad_res, cry_res
                        finally:
                            tracker.audio_in_flight = False

                    active_audio_task = asyncio.create_task(_bg_stream_audio(audio_chunk))

            def _build_audio_update_event(cur_vad: dict, cur_cry: dict) -> dict:
                fusion = _build_fusion_status(
                    confirmed_alone=last_step_state["confirmed_alone"],
                    alone_dur=last_step_state["alone_dur"],
                    cur_baby=last_step_state["cur_baby"],
                    has_confirmed_adult=tracker.has_confirmed_adult,
                    is_crying=cur_vad["is_cry"],
                    cause_str=cur_cry["vietnamese_cause"],
                    max_baby=max_baby,
                )
                a_text, c_text = _format_audio_texts(cur_vad, cur_cry, is_camera=False)
                return {
                    "event": "audio_update",
                    "is_short_video": is_short_video,
                    "is_cry": bool(cur_vad.get("is_cry")),
                    "badge": fusion["badge"],
                    "color": fusion["color"],
                    "title": f"[{fusion['badge']}] {fusion['title']} ({last_step_state['pct_done']}%)",
                    "description": fusion["description"],
                    "audio_text": a_text,
                    "cause_text": c_text,
                    "probabilities": cur_cry.get("probabilities", {}),
                }

            # Start Batch 1 (Frame 1) immediately, let fast ~0.1s ffmpeg finish, and kick off Gemini Audio
            # RIGHT AWAY in parallel with Frame 1 Vision (zero waiting for Batch 2!).
            _fill_pending_batches(max_in_flight=1)
            if audio_extract_fut is not None and not audio_extracted:
                try:
                    await asyncio.wait_for(asyncio.shield(audio_extract_fut), timeout=0.4)
                except Exception:
                    pass
            _maybe_trigger_audio(0.04)

            if effective_concurrency > 1 and not eof:
                await asyncio.sleep(0.15)
                _fill_pending_batches(max_in_flight=effective_concurrency)

            audio_update_emitted_version = 0
            audio_result_version = 0
            last_audio_obj = None

            while pending_batches:
                if await request.is_disconnected():
                    for _, fut in pending_batches:
                        fut.cancel()
                    break

                batch_items, fut = pending_batches.popleft()
                _maybe_trigger_audio(batch_items[0][1])

                # Keep pipeline saturated with subsequent batches
                _fill_pending_batches(max_in_flight=effective_concurrency)

                # Race Vision batch against active_audio_task so audio_update streams to the browser
                # the exact millisecond Gemini Audio finishes (never blocked waiting for a slow Vision batch!)
                while not fut.done():
                    wait_set = {fut}
                    if active_audio_task is not None and not active_audio_task.done():
                        wait_set.add(active_audio_task)
                    done_set, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                    if active_audio_task is not None and active_audio_task in done_set:
                        if tracker.last_vad is not None and tracker.last_cry is not None:
                            vad, cry = tracker.last_vad, tracker.last_cry
                            if tracker.last_vad is not last_audio_obj:
                                last_audio_obj = tracker.last_vad
                                audio_result_version += 1
                            if first_frame_yielded and audio_update_emitted_version < audio_result_version:
                                audio_update_emitted_version = audio_result_version
                                last_step_state["emitted_audio_status"] = vad.get("status", "PENDING")
                                yield f"data: {json.dumps(_build_audio_update_event(vad, cry))}\n\n"
                                yield sse_flush_padding
                        active_audio_task = None

                batch_results = fut.result()
                _maybe_trigger_audio(batch_items[-1][1])

                for (cur_fidx, cur_t, dt, frame_bgr), (annotated_bgr, metrics) in zip(batch_items, batch_results):
                    if await request.is_disconnected():
                        break

                    if metrics.get("vision_ok", True):
                        active_boxes = metrics.get("boxes", [])
                        last_valid_boxes = active_boxes
                        consecutive_vision_errors = 0
                        cur_baby = metrics["baby_count"]
                        cur_adult = metrics["adult_count"]
                    else:
                        consecutive_vision_errors += 1
                        if last_valid_boxes and consecutive_vision_errors <= 3:
                            active_boxes = last_valid_boxes
                            if not overlay_only:
                                annotated_bgr = draw_detection_boxes(frame_bgr, last_valid_boxes)
                            cur_baby = sum(1 for b in last_valid_boxes if b["role"] == "baby")
                            cur_adult = sum(1 for b in last_valid_boxes if b["role"] == "adult")
                        else:
                            active_boxes = metrics.get("boxes", [])
                            cur_baby = metrics["baby_count"]
                            cur_adult = metrics["adult_count"]

                    if tracker.last_vad is not None and tracker.last_cry is not None:
                        vad, cry = tracker.last_vad, tracker.last_cry

                    max_baby = max(max_baby, cur_baby)
                    confirmed_alone, alone_dur = tracker.update(cur_baby, cur_adult, dt)

                    sampled_count += 1
                    if confirmed_alone:
                        unattended_samples += 1
                    unattended_pct = (unattended_samples / max(1, sampled_count)) * 100.0

                    fh, fw = frame_bgr.shape[:2]
                    norm_boxes = _normalize_boxes(active_boxes, fw, fh)

                    frame_b64 = ""
                    if not overlay_only:
                        ok, buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                        if not ok:
                            continue
                        frame_b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")

                    fusion = _build_fusion_status(
                        confirmed_alone=confirmed_alone,
                        alone_dur=alone_dur,
                        cur_baby=cur_baby,
                        has_confirmed_adult=tracker.has_confirmed_adult,
                        is_crying=vad["is_cry"],
                        cause_str=cry["vietnamese_cause"],
                        max_baby=max_baby,
                    )

                    pct_done = min(100, int((cur_fidx / max(1, total_frames)) * 100)) if total_frames > 0 else 0
                    badge_title = f"[{fusion['badge']}] {fusion['title']} ({pct_done}%)"
                    vision_text = (
                        f"Khung hình {cur_fidx}/{total_frames} | "
                        f"Trẻ em: {cur_baby} | Người lớn: {cur_adult} | "
                        f"Một mình: {alone_dur:.1f}s ({unattended_pct:.0f}%)"
                    )
                    audio_text, cause_text = _format_audio_texts(vad, cry, is_camera=False)

                    payload = {
                        "event": "step",
                        "frame_b64": frame_b64,
                        "boxes": norm_boxes,
                        "vision_ok": metrics.get("vision_ok", True),
                        "model_used": metrics.get("model", ""),
                        "frame_idx": cur_fidx,
                        "total_frames": total_frames,
                        "pct_done": pct_done,
                        "current_time_sec": round(cur_t, 2),
                        "badge": fusion["badge"],
                        "color": fusion["color"],
                        "title": badge_title,
                        "description": fusion["description"],
                        "vision_text": vision_text,
                        "audio_text": audio_text,
                        "cause_text": cause_text,
                        "probabilities": cry.get("probabilities", {}),
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    last_step_state = {
                        "confirmed_alone": confirmed_alone,
                        "alone_dur": alone_dur,
                        "cur_baby": cur_baby,
                        "pct_done": pct_done,
                        "emitted_audio_status": vad.get("status", "PENDING"),
                    }
                    await asyncio.sleep(0.005)

                if not first_frame_yielded:
                    # Flush Batch 1 immediately past Render/Cloudflare proxy buffers
                    yield sse_flush_padding
                    first_frame_yielded = True

            # Wait for any in-flight audio extraction/classification before ending the stream
            # so short videos (e.g. 10s cry clips) ALWAYS deliver their audio & cry diagnosis!
            if not await request.is_disconnected():
                if not audio_extracted and audio_extract_fut is not None:
                    try:
                        full_audio = await asyncio.wait_for(asyncio.shield(audio_extract_fut), timeout=6.0)
                    except Exception:
                        full_audio = None
                    audio_extracted = True
                    if full_audio is None or full_audio.size < int(TARGET_SR * 0.25):
                        tracker.last_vad, tracker.last_cry = audio_analyzer.analyze_audio_chunk(None, TARGET_SR)
                    else:
                        _maybe_trigger_audio(prev_time_sec)

                if active_audio_task is not None and not active_audio_task.done():
                    try:
                        await asyncio.wait_for(active_audio_task, timeout=12.0)
                    except Exception:
                        pass

                if tracker.last_vad is not None and tracker.last_cry is not None:
                    vad, cry = tracker.last_vad, tracker.last_cry
                    if tracker.last_vad is not last_audio_obj:
                        last_audio_obj = tracker.last_vad
                        audio_result_version += 1
                    if audio_update_emitted_version < audio_result_version or last_step_state["emitted_audio_status"] != vad.get("status"):
                        audio_update_emitted_version = audio_result_version
                        yield f"data: {json.dumps(_build_audio_update_event(vad, cry))}\n\n"
                        yield sse_flush_padding

                yield f"data: {json.dumps({'event': 'done'})}\n\n"
        finally:
            if cap is not None:
                cap.release()
            if audio_extract_fut is not None and not audio_extract_fut.done():
                audio_extract_fut.cancel()
            if active_audio_task is not None and not active_audio_task.done():
                active_audio_task.cancel()

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "Content-Encoding": "identity",
            "X-Accel-Buffering": "no",
        },
    )


if FRONTEND_DIR is not None:
    for subdir in ("css", "js", "thumbnails"):
        sub_path = FRONTEND_DIR / subdir
        if sub_path.is_dir():
            app.mount(f"/{subdir}", StaticFiles(directory=str(sub_path)), name=subdir)

if VIDEO_TEST_DIR.is_dir():
    app.mount("/VIDEO_TEST", StaticFiles(directory=str(VIDEO_TEST_DIR)), name="VIDEO_TEST")


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    print(f"[BACKEND] Starting BabeCry Cloud API Server on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
