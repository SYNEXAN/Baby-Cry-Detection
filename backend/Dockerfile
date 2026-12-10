FROM python:3.11-slim

# Install ffmpeg for fast video audio extraction and OpenCV runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./
COPY frontend/ ./frontend/

# Download FairFace ONNX weights during image build (keeps git repo lightweight)
RUN mkdir -p /app/models && \
    if [ ! -f /app/models/fairface.onnx ]; then \
      python -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/yakhyo/uniface-weights/resolve/main/fairface.onnx', '/app/models/fairface.onnx')"; \
    fi

ENV PORT=8000
ENV FRONTEND_DIR=/app/frontend
ENV VIDEO_TEST_DIR=/app/frontend/VIDEO_TEST
EXPOSE 8000

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
