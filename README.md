# BabeCry — Hệ Thống Giám Sát An Toàn Trẻ Em & Phân Loại Tiếng Khóc

Hệ thống **Giám Sát An Toàn Trẻ Em đa phương thức (Multi-Modal Infant Safety & Cry Analysis)** tối ưu cho triển khai nhẹ trên CPU/Cloud (không cần PyTorch hay GPU, chạy vừa gói miễn phí 512MB RAM của Render).

Hệ thống kết hợp **nhận diện hình ảnh thuần ONNX Runtime trên CPU** (`YOLO11n` + `SCRFD` + `FairFace` + `ByteTrack`) với **phân tích âm thanh qua RMS VAD + Google Gemini API**, giúp phát hiện tình huống trẻ ở một mình và chẩn đoán 4 nhóm nguyên nhân tiếng khóc theo thời gian thực.

---

## 1. Tính Năng Chính

- **Nhận diện Trẻ em & Người lớn (`TRE EM` / `NGUOI LON`)**: Pipeline 3 model ONNX chạy trực tiếp trên CPU kết hợp thuật toán theo dõi đa đối tượng **ByteTrack** (giữ ổn định ID và nhãn tuổi khi đối tượng tạm quay mặt đi, chống nhiễu ngoại lai). Hỗ trợ chuyển đổi linh hoạt sang `gemini` (batch vision) hoặc `roboflow` qua biến môi trường `VISION_PROVIDER`.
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
  - **Phân tích Video** (tải lên hoặc chọn video mẫu) stream kết quả từng bước qua **SSE (`/api/analyze/stream`)**.
  - **Camera & Micro Realtime** (`/api/analyze/frame`).
- **Quản lý Quota Gemini thông minh** (`gemini_quota.py`): Tự động theo dõi token (`usage_metadata`), nhận diện lỗi `429` + `retryDelay`, liên kết các quota bucket dùng chung và tự động fallback sang model dự phòng.

---

## 2. Kiến Trúc Hệ Thống & Cấu Trúc Model

```text
[Browser / Vercel Frontend]  <--- HTTPS / SSE --->  [FastAPI Backend (backend/server.py)]
       (frontend/)                                         |                     |
                                           Vision (CPU) ---+                     +--- Audio (Cloud)
                                                 v                                          v
                                   [ONNX Runtime Pipeline]                    [FFmpeg 16kHz + RMS VAD]
                                   1. yolo11n.onnx (Person)                                 |
                                   2. det_500m.onnx (Face)                    [Google Gemini Audio API]
                                   3. fairface.onnx (Age)                     (gemini-3.5-flash-lite +
                                   4. ByteTrack (ID & Role)                    Auto Fallback & Quota Mgr)
                                                 |                                          |
                                                 +------> [AloneStateTracker & Fusion] <----+
                                                          (CRITICAL / WARNING / ATTENTION / SAFE / EMPTY)
```

### A. Nhánh Vision — Thuần CPU ONNX Runtime (`backend/onnx_vision.py`)
| Thành phần | Model / Module | Kiến trúc | Chức năng |
| :--- | :--- | :--- | :--- |
| **Person Detector** | `backend/models/yolo11n.onnx` (~11 MB) | YOLO11n (COCO) | Phát hiện toàn bộ người (`person`) trong khung hình |
| **Face Detector** | `backend/models/det_500m.onnx` (~2.5 MB) | InsightFace SCRFD 500M (`640×640`) | Phát hiện khuôn mặt kèm 5 điểm landmarks |
| **Age Classifier** | `fairface.onnx` (~82 MB, tự tải khi build/chạy) | FairFace ResNet-34 (`224×224`) | Dự đoán xác suất 9 nhóm tuổi (`0-2` đến `70+`), so sánh với `AGE_CHILD_THRESH` (mặc định `20.0`) |
| **Tracker** | `backend/bytetrack.py` | ByteTrack (Kalman Filter + IoU 2 vòng) | Duy trì `track_id`, lọc nhiễu tuổi đột biến (`MAX_AGE_JUMP=12.0`) và giữ nhãn khi quay mặt |

> **Tuỳ chọn Vision Provider khác** (`backend/cloud_vision.py`): Có thể đặt `VISION_PROVIDER=gemini` (hỗ trợ multi-frame batching 384px JPEG q55) hoặc `VISION_PROVIDER=roboflow` (Serverless API).

### B. Nhánh Audio — RMS VAD + Gemini Audio (`backend/cloud_audio.py`)
1. **Tách âm thanh**: Dùng `ffmpeg` trích xuất audio `16kHz` mono trực tiếp (không cần `librosa` hay `moviepy`).
2. **RMS VAD cục bộ (NumPy)**: Lọc bỏ các đoạn im lặng dưới ngưỡng `SILENCE_RMS_THRESH` (mặc định `0.008`) để tiết kiệm quota API.
3. **Phân loại bằng Gemini**:
   - Video ngắn (`<= AUDIO_SINGLE_SHOT_MAX_SEC`, mặc định `25s`): tự chọn đoạn có năng lượng âm thanh cao nhất (tối đa `12s`) và gọi **1 lần duy nhất** (`analyze_video_audio_smart`).
   - Video dài hơn hoặc camera realtime: phân tích theo cửa sổ `AUDIO_WINDOW_SEC`.
   - Model mặc định: `gemini-3.5-flash-lite` với danh sách fallback tự động trong `backend/gemini_quota.py`.

---

## 3. Cấu Trúc Thư Mục

```text
Baby-Cry-Detection/
├── backend/
│   ├── server.py                   # FastAPI server, SSE stream, camera frame API, risk fusion
│   ├── onnx_vision.py              # Pipeline Vision ONNX (YOLO11n + SCRFD + FairFace)
│   ├── bytetrack.py                # Thuật toán theo dõi đa đối tượng ByteTrack
│   ├── cloud_vision.py             # Bộ điều phối Vision (ONNX / Gemini Batch / Roboflow)
│   ├── cloud_audio.py              # FFmpeg extractor + RMS VAD + Gemini Audio Classifier
│   ├── gemini_quota.py             # Quản lý token usage, cooldown 429 và model fallback
│   ├── models/
│   │   ├── yolo11n.onnx            # Trọng số YOLO11n detect người
│   │   └── det_500m.onnx           # Trọng số SCRFD detect khuôn mặt
│   ├── benchmark_gemini_vision.py  # Script đánh giá Gemini Vision
│   ├── benchmark_hf_mivolo.py      # Script đánh giá MiVOLO (HuggingFace)
│   ├── benchmark_roboflow.py       # Script đánh giá Roboflow
│   ├── Dockerfile                  # Dockerfile chính (tự tải fairface.onnx khi build)
│   ├── requirements.txt            # Python dependencies (không cần PyTorch)
│   └── .env.example                # Mẫu biến môi trường
├── frontend/
│   ├── index.html                  # Giao diện web HTML5 (upload, video mẫu, camera realtime)
│   ├── css/style.css               # Thiết kế giao diện
│   ├── js/app.js                   # Client SSE, upload, camera/mic capture, overlay bbox
│   ├── thumbnails/                 # Ảnh đại diện video mẫu
│   └── VIDEO_TEST/                 # Các video kiểm thử tích hợp sẵn
├── Dockerfile                      # Dockerfile rút gọn ở thư mục gốc
├── render.yaml                     # Cấu hình Render Blueprint deploy
├── ARCHITECTURE.md                 # Ghi chú kiến trúc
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
| `POST /api/upload` | Tải video lên `temp_uploads/` | `file` (multipart) | `{ status, filename, path, size_mb }` |
| `GET /api/video` | Stream file video gốc | `path` (query) | Video stream (`video/mp4`) |
| `GET /api/analyze/stream` | Phân tích video đa phương thức qua SSE | `video_path` (query) | SSE events (`step`, `done`) |
| `POST /api/analyze/frame` | Phân tích 1 khung hình + audio cho Camera Realtime | `frame`, `audio_b64`, `session_id`, `dt_sec` | JSON boxes, audio & risk status |

---

## 5. Biến Môi Trường Chính

| Biến | Mặc định (Code / `render.yaml`) | Mô tả |
| :--- | :--- | :--- |
| `VISION_PROVIDER` | `onnx` | Provider Vision: `onnx`, `auto`, `gemini`, hoặc `roboflow` |
| `AGE_CHILD_THRESH` | `20.0` | Ngưỡng tuổi phân loại `TRE EM` (`<= 20`) vs `NGUOI LON` (`> 20`) |
| `GEMINI_API_KEY` | *(bắt buộc cho Audio)* | API Key Google Gemini |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model Gemini mặc định cho Audio (và Vision nếu dùng `gemini`) |
| `CLOUD_VIDEO_FPS` | `0.8` | Số khung hình/giây trích xuất khi phân tích video (local có thể đặt `1.5`) |
| `AUDIO_WINDOW_SEC` | `5.0` | Độ dài cửa sổ audio (giây) cho video dài / camera (local có thể đặt `2.5`) |
| `AUDIO_SINGLE_SHOT_MAX_SEC` | `25.0` | Ngưỡng thời lượng video tối đa để gọi phân tích audio 1 lần duy nhất |
| `CONF_THRESH` | `0.55` | Ngưỡng confidence nhận diện người |
| `IOU_THRESH` | `0.45` | Ngưỡng IoU cho NMS |
| `CRY_CONF_THRESH` | `0.60` | Ngưỡng confidence xác nhận tiếng khóc |
| `SILENCE_RMS_THRESH` | `0.008` | Ngưỡng năng lượng RMS lọc im lặng |
| `ADULT_CONFIRM_FRAMES` | `3` | Số frame liên tiếp có người lớn để xác nhận an toàn |
| `ALONE_GRACE_FRAMES` | `3` | Số frame trễ trước khi kích hoạt cảnh báo trẻ ở một mình |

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
# Chỉnh .env: điền GEMINI_API_KEY và đặt VISION_PROVIDER=onnx
# (Lần chạy đầu tiên backend sẽ tự tải fairface.onnx vào backend/models/)

uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```
Truy cập giao diện tại `http://localhost:8000`.

### Chạy bằng Docker
```bash
docker build -f backend/Dockerfile -t babecry-api .
docker run -p 8000:8000 \
  -e VISION_PROVIDER=onnx \
  -e GEMINI_API_KEY=your_gemini_api_key \
  babecry-api
```

### Deploy lên Render (Blueprint)
1. Push repository lên GitHub.
2. Trên **Render Dashboard**, chọn **New → Blueprint** và chọn repository này (Render tự đọc file `render.yaml` trỏ tới `./backend/Dockerfile`).
3. Nhập biến bí mật `GEMINI_API_KEY` trong mục Environment.
4. *(Tuỳ chọn Frontend riêng trên Vercel)*: Deploy thư mục `frontend/` lên Vercel và trỏ URL backend qua `DEFAULT_API_BASE_URL` trong `frontend/js/app.js` hoặc truyền trực tiếp qua query string `?api=https://your-render-app.onrender.com`.
