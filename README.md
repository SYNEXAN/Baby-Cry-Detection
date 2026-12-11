# BabeCry — Hệ Thống Giám Sát An Toàn Trẻ Em & Phân Loại Tiếng Khóc

Hệ thống **Giám Sát An Toàn Trẻ Em đa phương thức (Multi-Modal Infant Safety & Cry Analysis)** kiến trúc Cloud API siêu nhẹ (không cần PyTorch, không cần ONNX hay GPU, chạy mượt trên gói miễn phí 512MB RAM của Render).

Hệ thống sử dụng **Google Gemini API** cho cả hai nhánh **Vision** (nhận diện `TRE EM` / `NGUOI LON` có multi-frame batching) và **Audio** (lọc im lặng RMS VAD cục bộ + phát hiện tiếng khóc và phân loại 4 nguyên nhân).

---

## 1. Tính Năng Chính

- **Nhận diện Trẻ em & Người lớn (`TRE EM` / `NGUOI LON`)**: Dùng **Google Gemini Vision API** (`gemini-3.5-flash-lite` mặc định, tự động fallback qua `gemini-3.1-flash-lite`, `gemma-4`, `gemini-3.8-flash`...), nhận diện chính xác cả khi trẻ/người lớn quay lưng, cúi mặt hay nghiêng đầu.
  - Frame đầu tiên gửi đơn (`1 frame`) để video hiển thị ngay lập tức; các batch sau gom `VIDEO_BATCH_SIZE=4` frame thành 1 ảnh ghép lưới (`384px`, JPEG quality `55`) để tiết kiệm quota API.
  - Hỗ trợ tùy chọn `VISION_PROVIDER=roboflow` (Roboflow Serverless API).
- **Phát hiện & Phân loại Tiếng khóc (4 nguyên nhân)**:
  - `burping`: Cần ợ hơi sau bú
  - `needs`: Nhu cầu sinh hoạt (đói / mệt / tã)
  - `physical_pain`: Đau bụng / khó chịu thể chất
  - `scared`: Hoảng sợ / giật mình đột ngột
- **Hợp nhất đánh giá rủi ro đa phương thức (5 cấp độ)**:
  - `CRITICAL`: Trẻ ở một mình và đang khóc
  - `WARNING`: Trẻ ở một mình (chưa khóc)
  - `ATTENTION`: Trẻ đang khóc (có người lớn trông coi)
  - `SAFE`: An toàn (có người lớn chăm sóc)
  - `EMPTY`: Phòng trống (không phát hiện trẻ)
- **2 chế độ phân tích**:
  - **Phân tích Video** (tải lên có thanh `%` tiến độ + phát ngay từ bộ nhớ máy bằng Blob URL, hoặc chọn video mẫu) stream kết quả qua **SSE (`/api/analyze/stream`)**.
  - **Camera & Micro Realtime** (`/api/analyze/frame`).
- **Quản lý Quota Gemini thông minh** (`backend/gemini_quota.py`): Tự động theo dõi token (`usage_metadata`), đọc `retryDelay` khi gặp lỗi `429`, liên kết quota bucket dùng chung và tự động chuyển model dự phòng.

---

## 2. Kiến Trúc Hệ Thống

```text
[Browser / Vercel Frontend]  <--- HTTPS / SSE --->  [FastAPI Backend (backend/server.py)]
       (frontend/)                                         |                     |
                                           Vision ---------+                     +--------- Audio
                                             v                                                v
                                 [Google Gemini Vision API]                      [FFmpeg 16kHz + RMS VAD]
                                 (Fast-Start Frame 1 + Batch 4                                |
                                  384px JPEG q55, Auto Fallback)                 [Google Gemini Audio API]
                                             |                                   (gemini-3.5-flash-lite +
                                             |                                    1-shot short video / window)
                                             +------> [AloneStateTracker & Fusion] <----------+
                                                      (CRITICAL / WARNING / ATTENTION / SAFE / EMPTY)
```

---

## 3. Cấu Trúc Thư Mục

```text
Baby-Cry-Detection/
├── backend/
│   ├── server.py                   # FastAPI server, SSE stream, chunked upload, camera API, risk fusion
│   ├── cloud_vision.py             # Google Gemini Vision (single + multi-frame batch) & Roboflow option
│   ├── cloud_audio.py              # FFmpeg 16kHz extractor + NumPy RMS VAD + Gemini Audio Classifier
│   ├── gemini_quota.py             # Quản lý token usage, cooldown 429 và model fallback
│   ├── benchmark_gemini_vision.py  # Script đánh giá Gemini Vision
│   ├── benchmark_hf_mivolo.py      # Script đánh giá MiVOLO (HuggingFace)
│   ├── benchmark_roboflow.py       # Script đánh giá Roboflow
│   ├── Dockerfile                  # Dockerfile backend (Python 3.11-slim + ffmpeg)
│   ├── requirements.txt            # Python dependencies siêu nhẹ
│   └── .env.example                # Mẫu biến môi trường
├── frontend/
│   ├── index.html                  # Giao diện web HTML5 (upload, video mẫu, camera realtime)
│   ├── css/style.css               # Thiết kế giao diện
│   ├── js/app.js                   # Client SSE, XHR upload progress, Blob playback, overlay bbox
│   ├── thumbnails/                 # Ảnh đại diện video mẫu
│   └── VIDEO_TEST/                 # Các video kiểm thử (yts4.mp4, mixkit.mp4, ...)
├── Dockerfile                      # Dockerfile thư mục gốc
├── render.yaml                     # Cấu hình Render Blueprint deploy
├── ARCHITECTURE.md                 # Tài liệu kiến trúc
└── README.md
```

---

## 4. API Endpoints

| Method & Path | Mô tả | Đầu vào | Đầu ra |
| :--- | :--- | :--- | :--- |
| `GET /` | Trang giao diện Frontend (nếu có `frontend/index.html`) hoặc trạng thái API | - | HTML / JSON |
| `GET /health` | Kiểm tra tình trạng backend, provider Vision & trạng thái cấu hình API key | - | JSON status |
| `GET /api/quota` | Xem thống kê token, trạng thái cooldown và model Gemini đang hoạt động | - | JSON quota stats |
| `GET /api/examples` | Liệt kê danh sách video mẫu trong `VIDEO_TEST/` | - | `{ examples: [...] }` |
| `POST /api/upload` | Tải video lên `temp_uploads/` (ghi theo chunk 1MB) | `file` (multipart) | `{ status, filename, path, size_mb }` |
| `GET /api/video` | Stream file video gốc | `path` (query) | Video stream (`video/mp4`) |
| `GET /api/analyze/stream` | Phân tích video đa phương thức qua SSE | `video_path` (query) | SSE events (`step`, `done`) |
| `POST /api/analyze/frame` | Phân tích 1 khung hình + audio cho Camera Realtime | `frame`, `audio_b64`, `session_id`, `dt_sec` | JSON boxes, audio & risk status |

---

## 5. Biến Môi Trường Chính

| Biến | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `VISION_PROVIDER` | `gemini` | Provider Vision: `gemini` (mặc định) hoặc `roboflow` |
| `GEMINI_API_KEY` | *(bắt buộc)* | API Key Google Gemini (dùng chung cho cả Vision và Audio) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model Gemini mặc định (có auto-fallback nếu dính quota) |
| `GEMINI_VISION_MAX_SIDE` | `384` | Kích thước cạnh dài tối đa (px) khi gửi ảnh Vision |
| `GEMINI_VISION_JPEG_QUALITY` | `55` | Chất lượng nén JPEG khi gửi ảnh Vision |
| `CLOUD_VIDEO_FPS` | `1.0` | Số khung hình/giây trích xuất khi phân tích video (nội suy mượt 60 FPS trên frontend) |
| `VIDEO_BATCH_SIZE` | `4` | Số khung hình gộp trong 1 batch gọi Gemini Vision (sau frame 1) |
| `VIDEO_CONCURRENCY` | `2` | Số batch Vision xử lý song song |
| `AUDIO_WINDOW_SEC` | `2.5` | Độ dài cửa sổ audio (giây) cho video dài / camera |
| `AUDIO_SINGLE_SHOT_MAX_SEC` | `25.0` | Video ngắn hơn ngưỡng này chỉ gọi phân tích audio 1 lần duy nhất |
| `CONF_THRESH` | `0.55` | Ngưỡng confidence nhận diện |
| `CRY_CONF_THRESH` | `0.60` | Ngưỡng confidence xác nhận tiếng khóc |
| `SILENCE_RMS_THRESH` | `0.008` | Ngưỡng năng lượng RMS lọc im lặng |

---

## 6. Hướng Dẫn Cài Đặt & Triển Khai

### Chạy Local (Python)
Yêu cầu: **Python 3.11+** và **FFmpeg** đã cài trong hệ thống.

```bash
git clone https://github.com/SYNEXAN/Baby-Cry-Detection.git
cd Baby-Cry-Detection/backend

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Điền GEMINI_API_KEY vào .env

uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```
Truy cập giao diện tại `http://localhost:8000`.

### Chạy bằng Docker
```bash
docker build -f backend/Dockerfile -t babecry-api .
docker run -p 8000:8000 \
  -e VISION_PROVIDER=gemini \
  -e GEMINI_API_KEY=your_gemini_api_key \
  babecry-api
```

### Deploy lên Render (Blueprint)
1. Push repository lên GitHub.
2. Trên **Render Dashboard**, chọn **New → Blueprint** và chọn repository này (Render tự đọc `render.yaml` trỏ tới `./backend/Dockerfile`).
3. Nhập biến bí mật `GEMINI_API_KEY` trong mục Environment.
4. *(Tuỳ chọn Frontend riêng trên Vercel)*: Deploy thư mục `frontend/` lên Vercel và trỏ URL backend qua `DEFAULT_API_BASE_URL` trong `frontend/js/app.js` hoặc query string `?api=https://your-render-app.onrender.com`.
