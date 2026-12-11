# BabeCry — Hệ Thống Giám Sát An Toàn Trẻ Em & Phân Loại Tiếng Khóc

Hệ thống **Giám Sát An Toàn Trẻ Em đa phương thức (Multi-Modal Infant Safety & Cry Analysis)** kết hợp **MediaPipe GPU 30 FPS ngay trên trình duyệt** với **Google Gemini Cloud API** siêu nhẹ trên backend (không cần PyTorch, ONNX hay GPU server — chạy mượt trên gói miễn phí 512MB RAM của Render).

Backend tách riêng hai nhánh **Vision** (`gemini-3.5-flash-lite` mặc định) và **Audio** (`gemini-3.1-flash-lite` mặc định) với cơ chế cross-fallback thông minh, bám khung hình mượt 30 FPS trên Canvas overlay và đẩy kết quả chẩn đoán tiếng khóc ngay lập tức qua SSE.

---

## 1. Tính Năng Chính

- **Nhận diện & Bám khung hình Lai (Hybrid 30 FPS MediaPipe GPU + Gemini Vision)**:
  - **Client-side 30 FPS (`frontend/js/app.js`)**: Tải `@mediapipe/tasks-vision` (`ObjectDetector` / `efficientdet_lite0`, ưu tiên GPU delegate, tự fallback CPU) để bám vị trí người mượt 30 FPS trên HTML5 Canvas (`overlay_only=1`) cho cả **Phân tích Video** và **Camera Realtime**.
  - **Cloud Vision (`backend/cloud_vision.py`)**: Chạy bất đồng bộ phía sau bằng **Google Gemini Vision API** để gán vai trò `TRE EM` / `NGUOI LON` kèm điểm tin cậy (`confidence`) riêng cho từng người, đồng thời bù khung hình cho trẻ bị che khuất.
  - **Tối ưu tốc độ & quota**: Khung hình đầu tiên gửi đơn (`FIRST_BATCH_SIZE=1`) kèm 2KB SSE flush padding để video phát gần như tức thì; các batch tiếp theo gom `VIDEO_BATCH_SIZE=4` frame thành ảnh ghép lưới 2×2 (`384px`, JPEG quality `55`) ở tốc độ `CLOUD_VIDEO_FPS=0.5` (giảm 50% lượng gọi API). Hỗ trợ tùy chọn `VISION_PROVIDER=roboflow`.
- **Phát hiện & Phân loại Tiếng khóc không chặn luồng (`backend/cloud_audio.py`)**:
  - Trích xuất audio `16kHz` mono bằng `ffmpeg` ngay song song với khung hình đầu tiên, lọc im lặng cục bộ bằng RMS VAD (`SILENCE_RMS_THRESH=0.008`) trước khi gửi lên **Google Gemini Audio API**.
  - Video ngắn (`<= 25s`) chỉ phân tích audio 1 lần trên đoạn có năng lượng cao nhất (tối đa 12s); video dài phân tích theo cửa sổ `AUDIO_WINDOW_SEC=2.5s`.
  - Dùng `asyncio.wait(..., FIRST_COMPLETED)` đẩy ngay sự kiện SSE `audio_update` tới trình duyệt ngay khi Gemini Audio trả kết quả, không phải chờ các batch Vision chậm phía sau.
  - Phân loại **4 nguyên nhân tiếng khóc** kèm xác suất:
    - `burping`: Cần ợ hơi sau bú (*Burping*)
    - `needs`: Nhu cầu sinh hoạt — Đói / Mệt / Tã (*Needs*)
    - `physical_pain`: Đau đớn thể chất / Co thắt bụng (*Physical Pain*)
    - `scared`: Hoảng sợ / Giật mình đột ngột (*Scared*)
- **Hợp nhất đánh giá rủi ro đa phương thức (`AloneStateTracker` — 5 cấp độ)**:
  - Làm mượt trạng thái bằng `ADULT_CONFIRM_FRAMES=2` và `ALONE_GRACE_FRAMES=2` để hạn chế cảnh báo giả.
  - 5 mức trạng thái:
    - `CRITICAL`: Trẻ ở một mình và đang khóc
    - `WARNING`: Trẻ ở một mình (chưa khóc)
    - `ATTENTION`: Trẻ đang khóc (có người lớn trông coi)
    - `SAFE`: An toàn (có người lớn chăm sóc)
    - `EMPTY`: Phòng trống (không phát hiện trẻ)
- **2 chế độ phân tích & Tối ưu băng thông trên Web/Mobile**:
  - **Phân tích Video**: Tự động nén video `> 2.5MB` ngay trên trình duyệt thành gói nhẹ (`384p` JPEG `0.5 FPS` + WAV `16kHz` mono) gửi qua `/api/upload-compressed` (fallback sang `/api/upload` chunk 1MB nếu cần), phát trực tiếp từ bộ nhớ máy bằng Blob URL và stream kết quả qua SSE (`/api/analyze/stream`). Tích hợp sẵn **8 video mẫu** trong `frontend/VIDEO_TEST/` (4 video giám sát chung + 4 video nguyên nhân tiếng khóc: `Burping`, `Need(Hungry)`, `Need(Ta_uot)`, `PainByColic`).
  - **Camera & Micro Realtime**: MediaPipe GPU bám khung hình tại máy 30 FPS; gửi ảnh nền siêu nhẹ `192px` JPEG quality `0.40` (~3KB) mỗi `~2.5s` và WebAudio `16kHz` (ring buffer 2s, chỉ gửi mỗi `>= 4s` khi RMS `>= 0.008`) tới `/api/analyze/frame`. Giao diện responsive hỗ trợ cả desktop và mobile.
- **Quản lý Quota Gemini thông minh (`backend/gemini_quota.py`)**:
  - Theo dõi token (`usage_metadata`), RPM/TPM trong 60 giây gần nhất và độ trễ trung bình tại `/api/quota`.
  - Tách chuỗi fallback độc lập có cross-fallback:
    - **Vision**: `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-3.6-flash` → `gemma-4-26b-a4b-it`
    - **Audio**: `gemini-3.1-flash-lite` → `gemini-3.5-flash-lite` → `gemini-4-hydrogen`
  - Tự động đọc `retryDelay` khi gặp lỗi `429`, liên kết các quota bucket dùng chung (`gemini-3.5-flash`/`gemini-3.6-flash`, `gemini-3.7-flash`/`gemini-3.8-flash`), giữ sticky model ổn định và chỉ cooldown ngắn `5s` cho lỗi `400`.

---

## 2. Kiến Trúc Hệ Thống

```text
+---------------------------------------------------------------------------------+
|                         Browser / Vercel Frontend (frontend/)                   |
|  - MediaPipe ObjectDetector (EfficientDet-Lite0 GPU/CPU): bám khung hình 30 FPS |
|  - Client Compressor (>2.5MB -> 384p JPEG + 16kHz WAV) & Blob URL playback      |
|  - Camera Realtime: 192px JPEG q0.40 (~3KB) + WebAudio 16kHz RMS gate           |
+---------------------------------------+-----------------------------------------+
                                        | HTTPS / SSE (step, audio_update, done)
                                        v
+---------------------------------------------------------------------------------+
|                      FastAPI Backend (backend/server.py)                        |
|                    (Render Free 512MB RAM / Docker / Local)                     |
|                                       |                                         |
|            Vision --------------------+-------------------- Audio               |
|              v                                                v                 |
|  [Google Gemini Vision API]                     [FFmpeg 16kHz + NumPy RMS VAD]  |
|  - gemini-3.5-flash-lite (default)                            |                 |
|  - Frame 1 fast-start + 2x2 Grid Batch 4        [Google Gemini Audio API]       |
|  - 384px JPEG q55 + Auto Fallback               - gemini-3.1-flash-lite         |
|  - (Optional: Roboflow Serverless)              - 1-shot <=25s / 2.5s window    |
|              |                                  - Non-blocking FIRST_COMPLETED  |
|              +---------> [Shared GeminiQuotaManager] <--------+                 |
|                                       |                                         |
|                                       v                                         |
|                      [AloneStateTracker & Risk Fusion]                          |
|                 (CRITICAL / WARNING / ATTENTION / SAFE / EMPTY)                 |
+---------------------------------------------------------------------------------+
```

---

## 3. Cấu Trúc Thư Mục

```text
Baby-Cry-Detection/
├── backend/
│   ├── server.py                   # FastAPI server, SSE stream (step/audio_update/done), upload/compressed, camera API, risk fusion
│   ├── cloud_vision.py             # Google Gemini Vision (single + 2x2 grid batch) & Roboflow Serverless option
│   ├── cloud_audio.py              # FFmpeg 16kHz extractor + NumPy RMS VAD + Gemini Audio 4-class cry classifier
│   ├── gemini_quota.py             # Theo dõi token/RPM/TPM, sticky model, shared quota bucket & cooldown 429
│   ├── benchmark_gemini_vision.py  # Script benchmark Gemini Vision trên các khung hình mẫu
│   ├── benchmark_hf_mivolo.py      # Script so sánh YOLOv11 cục bộ & MiVOLO v2 (HuggingFace)
│   ├── benchmark_roboflow.py       # Script benchmark các model Roboflow Serverless
│   ├── Dockerfile                  # Dockerfile backend (Python 3.11-slim + ffmpeg)
│   ├── requirements.txt            # Python dependencies siêu nhẹ (FastAPI, google-genai, OpenCV headless, NumPy)
│   └── .env.example                # Mẫu cấu hình biến môi trường
├── frontend/
│   ├── index.html                  # Giao diện web HTML5 (upload, 8 video mẫu, camera realtime, 3 thẻ KPI)
│   ├── css/style.css               # Thiết kế giao diện responsive (Desktop & Mobile)
│   ├── js/app.js                   # Hybrid MediaPipe 30 FPS tracker, nén video client, SSE overlay, WebAudio camera
│   ├── thumbnails/                 # Ảnh đại diện cho các video mẫu
│   └── VIDEO_TEST/                 # 8 video kiểm thử (yts4, mixkit, teacher, fromYout10s, Burping, Hungry, Ta_uot, PainByColic)
├── Dockerfile                      # Dockerfile thư mục gốc (build tương đương backend/Dockerfile)
├── render.yaml                     # Cấu hình Render Blueprint deploy
├── ARCHITECTURE.md                 # Tài liệu kiến trúc hệ thống
└── README.md
```

---

## 4. API Endpoints

| Method & Path | Mô tả | Đầu vào | Đầu ra |
| :--- | :--- | :--- | :--- |
| `GET /` | Phục vụ giao diện Frontend (`frontend/index.html`) nếu có, ngược lại trả trạng thái `/health` | - | HTML / JSON |
| `GET /health` | Kiểm tra tình trạng backend, provider Vision, trạng thái API key và snapshot quota | - | JSON status |
| `GET /api/quota` | Xem thống kê request, token, RPM/TPM 60s, độ trễ và cooldown từng model Gemini | - | JSON quota stats |
| `GET /api/examples` | Liệt kê danh sách video mẫu có sẵn trong `VIDEO_TEST/` | - | `{ examples: [...] }` |
| `POST /api/upload` | Tải video trực tiếp lên `temp_uploads/` (ghi theo chunk 1MB tiết kiệm RAM) | `file` (multipart) | `{ status, filename, path, size_mb }` |
| `POST /api/upload-compressed` | Nhận gói nén từ trình duyệt (các frame JPEG `384p` + `audio.wav` `16kHz` + `meta` JSON) | `filename`, `meta`, `frames[]`, `audio` | `{ status, filename, path, size_mb, compressed, frame_count }` |
| `GET /api/video` | Stream file video gốc trong `VIDEO_TEST/` hoặc `temp_uploads/` | `path` (query) | Video stream (`video/mp4`) |
| `GET /api/analyze/stream` | Phân tích video đa phương thức qua SSE (`overlay_only=1` mặc định trả JSON boxes nhẹ) | `video_path`, `overlay_only` (query) | SSE events: `step`, `audio_update`, `done` |
| `POST /api/analyze/frame` | Phân tích 1 khung hình + audio bất đồng bộ cho Camera Realtime | `frame`, `audio_b64`, `session_id`, `dt_sec`, `overlay_only` | JSON boxes, trạng thái audio & mức rủi ro |

---

## 5. Biến Môi Trường Chính

| Biến | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(bắt buộc)* | API Key Google Gemini dùng chung cho cả Vision và Audio |
| `VISION_PROVIDER` | `gemini` | Provider Vision: `gemini` (mặc định) hoặc `roboflow` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model Gemini mặc định chung (fallback cho Vision nếu không đặt `GEMINI_VISION_MODEL`) |
| `GEMINI_VISION_MODEL` | `gemini-3.5-flash-lite` | Model chính cho nhánh Vision |
| `GEMINI_AUDIO_MODEL` | `gemini-3.1-flash-lite` | Model chính cho nhánh Audio |
| `GEMINI_VISION_MODELS` | `gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.6-flash,gemma-4-26b-a4b-it` | Danh sách model fallback cho nhánh Vision |
| `GEMINI_AUDIO_MODELS` | `gemini-3.1-flash-lite,gemini-3.5-flash-lite,gemini-4-hydrogen` | Danh sách model fallback cho nhánh Audio |
| `GEMINI_VISION_MAX_SIDE` | `384` | Kích thước cạnh dài tối đa (px) khi gửi ảnh Vision |
| `GEMINI_VISION_JPEG_QUALITY` | `55` | Chất lượng nén JPEG (`35–85`) khi gửi ảnh Vision |
| `GEMINI_VISION_TIMEOUT_MS` | `10000` | Timeout gọi Gemini Vision đơn (tối thiểu `10000ms`) |
| `GEMINI_VISION_BATCH_TIMEOUT_MS` | `16000` | Timeout gọi Gemini Vision theo batch lưới |
| `GEMINI_AUDIO_TIMEOUT_MS` | `10000` | Timeout gọi Gemini Audio (tối thiểu `10000ms`) |
| `CLOUD_VIDEO_FPS` | `0.5` | Tần suất lấy mẫu frame gửi Gemini khi phân tích video (MediaPipe bám mượt 30 FPS trên frontend) |
| `FIRST_BATCH_SIZE` | `1` | Số khung hình ở batch đầu tiên để video hiển thị ngay |
| `VIDEO_BATCH_SIZE` | `4` | Số khung hình gộp trong 1 batch lưới (tối đa `6`) |
| `VIDEO_CONCURRENCY` | `2` | Số batch Vision xử lý song song (tối đa `4`) |
| `AUDIO_WINDOW_SEC` | `2.5` | Độ dài cửa sổ audio (giây) cho video dài |
| `AUDIO_SINGLE_SHOT_MAX_SEC` | `25.0` | Video ngắn hơn ngưỡng này chỉ gọi Gemini Audio 1 lần duy nhất |
| `AUDIO_COOLDOWN_SEC` | `3.0` | Khoảng nghỉ tối thiểu (giây) giữa 2 lần gọi Gemini Audio trên Camera Realtime |
| `CONF_THRESH` | `0.55` | Ngưỡng confidence tối thiểu để giữ bounding box |
| `IOU_THRESH` | `0.45` | Ngưỡng IoU loại bỏ box trùng lặp |
| `CRY_CONF_THRESH` | `0.60` | Ngưỡng confidence xác nhận tiếng khóc trẻ em |
| `SILENCE_RMS_THRESH` | `0.008` | Ngưỡng năng lượng RMS lọc im lặng cục bộ |
| `ADULT_CONFIRM_FRAMES` | `2` | Số khung hình liên tiếp có người lớn để xác nhận an toàn |
| `ALONE_GRACE_FRAMES` | `2` | Số khung hình đệm trước khi xác nhận trẻ đang ở một mình |

> Nếu sử dụng `VISION_PROVIDER=roboflow`, cấu hình thêm `ROBOFLOW_API_KEY`, `ROBOFLOW_MODEL_ID`, `ROBOFLOW_API_URL` (và tuỳ chọn `ROBOFLOW_ADULT_CLASSES`, `ROBOFLOW_BABY_CLASSES`).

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
# Mở file .env và điền GEMINI_API_KEY

uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

Sau khi khởi chạy, mở trình duyệt tại `http://localhost:8000` (backend tự mount sẵn giao diện từ thư mục `frontend/`).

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
2. Trên **Render Dashboard**, chọn **New → Blueprint** và chọn repository này (Render tự đọc `render.yaml` trỏ tới `./backend/Dockerfile` với `healthCheckPath: /health`).
3. Nhập biến bí mật `GEMINI_API_KEY` trong mục **Environment**.
4. *(Tuỳ chọn tách Frontend lên Vercel)*: Deploy thư mục `frontend/` lên Vercel và cấu hình URL backend qua `DEFAULT_API_BASE_URL` trong `frontend/js/app.js` hoặc truyền trực tiếp qua query string `?api=https://your-render-app.onrender.com`.
