# Kiến Trúc Hệ Thống BabeCry (ONNX Vision + Gemini Audio Edition)

Hệ thống **Giám Sát An Toàn Trẻ Em (BabeCry)** sử dụng kiến trúc lai nhẹ (không cần PyTorch, GPU hay Kaggle Notebook, chạy vừa 512MB RAM trên Render Free): **Vision thuần CPU bằng ONNX Runtime** kết hợp **Audio qua RMS VAD + Google Gemini API**.

---

## 1. Tổng Quan Kiến Trúc

```text
[Browser / Vercel Frontend]  <--- HTTPS / SSE --->  [FastAPI Backend (Render / Docker)]
       (frontend/)                                         (backend/server.py)
                                                             |              |
                                           Vision (CPU) -----+              +----- Audio (Cloud)
                                                 v                                        v
                                  [ONNX Runtime + ByteTrack]              [FFmpeg 16kHz + RMS VAD]
                                  1. yolo11n.onnx (Person)                                |
                                  2. det_500m.onnx (Face)                   [Google Gemini Audio API]
                                  3. fairface.onnx (Age)                    (gemini-3.5-flash-lite)
                                  4. ByteTracker (ID/Role)
```

### A. Frontend (`frontend/`)
- Giao diện web thuần HTML5 / CSS3 / Vanilla JS (upload video, chọn video mẫu, stream SSE, camera & micro realtime).
- Cấu hình URL Backend qua `DEFAULT_API_BASE_URL` trong `frontend/js/app.js` (có thể ghi đè nhanh bằng query `?api=https://...`).

### B. Backend (`backend/`)
- `server.py`: FastAPI server xử lý upload, stream SSE (`/api/analyze/stream`), camera realtime (`/api/analyze/frame`), theo dõi trạng thái trẻ ở một mình (`AloneStateTracker`) và hợp nhất 5 mức cảnh báo (`CRITICAL`, `WARNING`, `ATTENTION`, `SAFE`, `EMPTY`).
- `onnx_vision.py` & `bytetrack.py`: Pipeline Vision mặc định (`VISION_PROVIDER=onnx`) gồm:
  - `models/yolo11n.onnx` (11 MB): Detect toàn bộ người (`person`, COCO).
  - `models/det_500m.onnx` (2.5 MB): InsightFace SCRFD tìm khuôn mặt (`640×640`).
  - `models/fairface.onnx` (82 MB, tự tải khi build Docker hoặc lúc khởi chạy): FairFace ResNet-34 phân loại 9 nhóm tuổi (`0-2` đến `70+`), ngưỡng `AGE_CHILD_THRESH=20.0`.
  - `ByteTracker`: Giữ ID và nhãn `TRE EM` / `NGUOI LON` khi đối tượng tạm quay mặt đi.
- `cloud_vision.py`: Điều phối Vision (`onnx` mặc định; hỗ trợ fallback `gemini` batch vision hoặc `roboflow`).
- `cloud_audio.py` & `gemini_quota.py`: Trích xuất audio 16kHz mono bằng `ffmpeg`, lọc im lặng RMS VAD thuần NumPy (`SILENCE_RMS_THRESH=0.008`), phân loại tiếng khóc + 4 nguyên nhân (`burping`, `needs`, `physical_pain`, `scared`) bằng `gemini-3.5-flash-lite` kèm quản lý quota & cooldown 429 tự động.
- `Dockerfile`, `backend/Dockerfile` & `render.yaml`: Đóng gói Python 3.11-slim + `ffmpeg` + tải sẵn `fairface.onnx` lúc build image.

---

## 2. Cấu Hình Mặc Định Đồng Nhất (Local & Render)

- `VISION_PROVIDER=onnx` | `AGE_CHILD_THRESH=20.0`
- `GEMINI_MODEL=gemini-3.5-flash-lite`
- `CLOUD_VIDEO_FPS=1.5` | `AUDIO_WINDOW_SEC=2.5` | `AUDIO_SINGLE_SHOT_MAX_SEC=25.0`
- `CONF_THRESH=0.55` | `IOU_THRESH=0.45` | `CRY_CONF_THRESH=0.60` | `SILENCE_RMS_THRESH=0.008`
- `ADULT_CONFIRM_FRAMES=3` | `ALONE_GRACE_FRAMES=3`
