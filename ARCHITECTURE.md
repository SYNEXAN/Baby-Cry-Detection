# Kiến Trúc Hệ Thống BabeCry (Google Gemini Cloud API Edition)

Hệ thống **Giám Sát An Toàn Trẻ Em (BabeCry)** sử dụng hoàn toàn kiến trúc **Cloud API siêu nhẹ** (không cần PyTorch, ONNX hay GPU, chạy mượt trong 512MB RAM trên Render Free).

---

## 1. Tổng Quan Kiến Trúc

```text
[Browser / Vercel Frontend]  <--- HTTPS / SSE --->  [FastAPI Backend (Render / Docker)]
       (frontend/)                                         (backend/server.py)
                                                             |              |
                                           Vision -----------+              +----------- Audio
                                             v                                             v
                                 [Google Gemini Vision API]                  [FFmpeg 16kHz + RMS VAD]
                                 (Fast-Start Frame 1 + Batch 4                             |
                                  384px JPEG q55)                            [Google Gemini Audio API]
                                                                             (gemini-3.5-flash-lite)
```

### A. Frontend (`frontend/`)
- Giao diện web thuần HTML5 / CSS3 / Vanilla JS (upload video có `%` tiến độ + phát trực tiếp từ Blob URL trên máy, chọn video mẫu, stream SSE, camera & micro realtime).
- Cấu hình URL Backend qua `DEFAULT_API_BASE_URL` trong `frontend/js/app.js` (ghi đè nhanh qua `?api=https://...`).

### B. Backend (`backend/`)
- `server.py`: FastAPI server xử lý chunked upload (`1MB`), stream SSE (`/api/analyze/stream` — gửi riêng frame 1 để phát sớm rồi batch 4 frame), camera realtime (`/api/analyze/frame`), theo dõi trạng thái trẻ ở một mình (`AloneStateTracker`) và hợp nhất 5 mức cảnh báo (`CRITICAL`, `WARNING`, `ATTENTION`, `SAFE`, `EMPTY`).
- `cloud_vision.py`: Dùng **Google Gemini Vision API** (`VISION_PROVIDER=gemini`, mặc định `gemini-3.5-flash-lite`, resize `384px` JPEG q55, hỗ trợ multi-frame batching); giữ tuỳ chọn `VISION_PROVIDER=roboflow` nếu cần.
- `cloud_audio.py` & `gemini_quota.py`: Trích xuất audio 16kHz mono bằng `ffmpeg`, lọc im lặng RMS VAD thuần NumPy (`SILENCE_RMS_THRESH=0.008`), phân loại tiếng khóc + 4 nguyên nhân (`burping`, `needs`, `physical_pain`, `scared`) bằng Gemini API kèm quản lý quota & cooldown `429` tự động.
- `Dockerfile`, `backend/Dockerfile` & `render.yaml`: Đóng gói Python 3.11-slim + `ffmpeg` siêu gọn để deploy lên Render hoặc Railway.

---

## 2. Cấu Hình Mặc Định (Local & Render)

- `VISION_PROVIDER=gemini`
- `GEMINI_MODEL=gemini-3.5-flash-lite`
- `GEMINI_VISION_MAX_SIDE=384` | `GEMINI_VISION_JPEG_QUALITY=55`
- `CLOUD_VIDEO_FPS=1.5` | `VIDEO_BATCH_SIZE=4` | `VIDEO_CONCURRENCY=2`
- `AUDIO_WINDOW_SEC=2.5` | `AUDIO_SINGLE_SHOT_MAX_SEC=25.0`
- `CONF_THRESH=0.55` | `IOU_THRESH=0.45` | `CRY_CONF_THRESH=0.60` | `SILENCE_RMS_THRESH=0.008`
- `ADULT_CONFIRM_FRAMES=3` | `ALONE_GRACE_FRAMES=3`
