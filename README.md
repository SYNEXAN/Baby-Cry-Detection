# Kiến Trúc Hệ Thống BabeCry (Cloud API Edition)

Hệ thống **Giám Sát An Toàn Trẻ Em (BabeCry)** đã được chuyển hoàn toàn sang kiến trúc **Cloud API nhẹ (không cần PyTorch, GPU hay Kaggle Notebook)**.

---

## 1. Tổng Quan Kiến Trúc

```text
[Browser / Vercel Frontend]  <--- HTTPS cố định --->  [FastAPI Backend (Render / Railway)]
     (frontend/)                                            (backend/server.py)
                                                              |             |
                                        Vision (Ảnh) ---------+             +--------- Audio (Tiếng khóc)
                                              v                                              v
                                  [Google Gemini Vision API]                     [Google Gemini Audio API]
                                 (Nhận diện Trẻ em / Người lớn)                (Phát hiện khóc & 4 nguyên nhân)
```

### A. Frontend (Vercel)
- **Thư mục:** `/home/luan/Code/BabeCry/frontend/`
- **Cấu hình URL Backend:** `DEFAULT_API_BASE_URL` trong `frontend/js/app.js` (có thể override nhanh bằng `?api=https://...`).

### B. Backend (FastAPI nhẹ — Deploy Render / Railway / Docker)
- **Thư mục:** `/home/luan/Code/BabeCry/backend/`
- **Thành phần chính:**
  - `server.py`: FastAPI server xử lý upload, stream SSE (`/api/analyze/stream`) và camera realtime (`/api/analyze/frame`), chạy song song Vision & Audio bằng `asyncio.gather`.
  - `cloud_vision.py`: Dùng **Google Gemini Vision API** (`gemini-3.5-flash-lite` mặc định, tự động resize cạnh dài `640px` cho tốc độ nhanh) để nhận diện `NGUOI LON` và `TRE EM` với bounding box chuẩn; vẫn giữ tùy chọn `VISION_PROVIDER=roboflow` nếu cần.
  - `cloud_audio.py`: Bộ lọc im lặng RMS VAD thuần NumPy (tiết kiệm quota) + **Google Gemini 2.5 Flash API** (`GEMINI_API_KEY`) phân loại tiếng khóc và 4 nhóm nguyên nhân (`burping`, `needs`, `physical_pain`, `scared`).
  - `Dockerfile` & `../render.yaml`: Đóng gói sẵn Python 3.11-slim + `ffmpeg` để deploy lên Render hoặc Railway.

---

## 2. Các API Endpoints Chính

| Method & Path | Mục đích | Đầu vào | Đầu ra |
| :--- | :--- | :--- | :--- |
| `GET /` & `GET /health` | Kiểm tra trạng thái backend & API keys | - | `{ status, vision_provider, roboflow_configured, gemini_configured }` |
| `GET /api/examples` | Liệt kê video mẫu trong `VIDEO_TEST/` | - | `{ examples: [...] }` |
| `POST /api/upload` | Tải video lên `temp_uploads/` | `file` (multipart) | `{ status, filename, path, size_mb }` |
| `GET /api/video?path=...` | Stream file video gốc | `path` (query) | Video stream (`video/mp4`) |
| `GET /api/analyze/stream` | Phân tích video qua SSE (mặc định `1.5` FPS + audio mỗi `2.5s`) | `video_path` (query) | SSE events (`step`, `done`) |
| `POST /api/analyze/frame` | Phân tích 1 khung hình + audio cho Camera Realtime | `frame`, `audio_b64`, `session_id`, `dt_sec` | JSON kết quả frame + trạng thái |

---

## 3. Hướng Dẫn Chạy Local & Deploy

### Chạy Local
```bash
cd /home/luan/Code/BabeCry/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Điền ROBOFLOW_API_KEY, ROBOFLOW_MODEL_ID và GEMINI_API_KEY vào .env
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

### Deploy lên Render (Miễn phí / URL cố định)
1. Push repo lên GitHub.
2. Trên Render, chọn **New -> Blueprint** và trỏ tới file `render.yaml` ở thư mục gốc.
3. Nhập biến môi trường bí mật: `GEMINI_API_KEY` (dùng chung cho cả Vision & Audio).
4. Sau khi có URL cố định (ví dụ `https://babecry-cloud-api.onrender.com`), cập nhật `DEFAULT_API_BASE_URL` trong `frontend/js/app.js` và push để Vercel tự deploy.
