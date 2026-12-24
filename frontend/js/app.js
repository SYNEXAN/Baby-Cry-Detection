/**
 * Frontend Application Script: app.js
 * Decoupled Architecture for Infant Safety & Cry Monitoring
 * Zero Emojis / Zero Icons Policy
 * Ready for Remote API Server (configure API_BASE_URL)
 */

// Base URL for Backend API calls (Cloud API Backend on Render/Railway or Localhost).
// Priority: 1) ?api=https://... query param (saved to localStorage), 2) localStorage, 3) DEFAULT_API_BASE_URL
// After deploying backend to Render/Railway, update DEFAULT_API_BASE_URL to your permanent HTTPS URL.
const DEFAULT_API_BASE_URL =
    window.location.protocol.startsWith("http") &&
    !window.location.hostname.includes("vercel.app") &&
    window.location.port !== "5500"
        ? window.location.origin
        : "https://baby-cry-detection.onrender.com";
const USE_LEGACY_KAGGLE_GIST = false;
const GIST_ID = "ec32a46e3fc303212389a970c68466aa";
const GIST_FILENAME = "babecry_api.json";
const GIST_API_ENDPOINT = `https://api.github.com/gists/${GIST_ID}`;
const GIST_RAW_URL = `https://gist.githubusercontent.com/Luan2004/${GIST_ID}/raw/${GIST_FILENAME}`;

const urlParams = new URLSearchParams(window.location.search);
const apiFromQuery = urlParams.get("api");
if (apiFromQuery) {
    localStorage.setItem("babecry_api_base_url", apiFromQuery.replace(/\/+$/, ""));
}
const savedApiUrl = localStorage.getItem("babecry_api_base_url");
const useSaved =
    savedApiUrl &&
    !(window.location.protocol === "https:" && savedApiUrl.startsWith("http://localhost"));
let API_BASE_URL = (useSaved ? savedApiUrl : DEFAULT_API_BASE_URL).replace(/\/+$/, "");

function extractApiUrlFromGistContent(rawText) {
    if (!rawText) return "";
    try {
        const parsed = JSON.parse(rawText);
        if (parsed && typeof parsed.api_url === "string") {
            return parsed.api_url.trim().replace(/\/+$/, "");
        }
    } catch (_) {
        const match = rawText.match(/https:\/\/[a-zA-Z0-9.-]+/);
        if (match) return match[0].trim().replace(/\/+$/, "");
    }
    return "";
}

async function syncApiBaseUrlFromGist() {
    if (!USE_LEGACY_KAGGLE_GIST || apiFromQuery) return;
    const fetchWithTimeout = (url) => {
        const opts = { cache: "no-store" };
        if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
            opts.signal = AbortSignal.timeout(4000);
        }
        return fetch(url, opts);
    };

    try {
        const resp = await fetchWithTimeout(GIST_API_ENDPOINT);
        if (resp.ok) {
            const gist = await resp.json();
            const content = gist?.files?.[GIST_FILENAME]?.content;
            const url = extractApiUrlFromGistContent(content);
            if (url) {
                API_BASE_URL = url;
                localStorage.setItem("babecry_api_base_url", url);
                return;
            }
        }
    } catch (err) {
        console.warn("Gist API lookup failed, trying raw gist:", err);
    }

    try {
        const resp = await fetchWithTimeout(`${GIST_RAW_URL}?t=${Date.now()}`);
        if (resp.ok) {
            const url = extractApiUrlFromGistContent(await resp.text());
            if (url) {
                API_BASE_URL = url;
                localStorage.setItem("babecry_api_base_url", url);
            }
        }
    } catch (err) {
        console.warn("Raw Gist lookup failed, using fallback API_BASE_URL:", err);
    }
}

// DOM Elements
const inputVideo = document.getElementById("inputVideo");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");

const outputFrame = document.getElementById("outputFrame");
const resultPlaceholder = document.getElementById("resultPlaceholder");
const resultViewer = document.getElementById("resultViewer");

// Output Video Controls Elements (Native video player controls)
const outputControls = document.getElementById("outputControls");
const outPlayPauseBtn = document.getElementById("outPlayPauseBtn");
const iconPlay = document.getElementById("iconPlay");
const iconPause = document.getElementById("iconPause");
const outSeekbar = document.getElementById("outSeekbar");
const outTimeText = document.getElementById("outTimeText");
const outFullscreenBtn = document.getElementById("outFullscreenBtn");

const addVideoBtn = document.getElementById("addVideoBtn");
const cameraBtn = document.getElementById("cameraBtn");
const switchCameraBtn = document.getElementById("switchCameraBtn");
const switchCameraLabel = document.getElementById("switchCameraLabel");
const runBtn = document.getElementById("runBtn");
const stopBtn = document.getElementById("stopBtn");
const statusBanner = document.getElementById("statusBanner");
const backendStatusDot = document.getElementById("backendStatusDot");

const visionStatus = document.getElementById("visionStatus");
const audioStatus = document.getElementById("audioStatus");
const causeStatus = document.getElementById("causeStatus");
const examplesGrid = document.getElementById("examplesGrid");

// State
let currentVideoPath = "";
let currentUploadedObjectUrl = "";
let outputPreviewSeq = 0;
let eventSource = null;
let isAnalyzing = false;
let cameraStream = null;
let isCameraActive = false;
let cameraFacingMode = "user"; // "user" (front) | "environment" (rear)
let cameraCurrentDeviceId = "";
let isSwitchingCamera = false;
let cameraLoopTimer = null;
let cameraAbortController = null;
let cameraCanvas = null;
let cameraAudioCtx = null;
let cameraAudioProcessor = null;
let cameraAudioSource = null;
let cameraPcmRing = new Float32Array(16000 * 2); // 2s rolling buffer at 16kHz
let cameraPcmFilled = 0;
let cameraSessionId = "cam_init";
let cameraLastFrameMs = 0;
let cameraLastAudioSentMs = 0;
let cameraFrameCount = 0;
let cameraDisplayedBoxes = [];
let cameraTargetBoxes = [];
let cameraBoxAnimRaf = null;
let cameraBoxAnimStartMs = 0;
const CAMERA_BOX_LERP_MS = 220;

// Hybrid Camera Realtime: Client-side 30 FPS MediaPipe Person Tracker + Background Gemini Role Classifier
const MP_TASKS_VISION_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
const MP_WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MP_OBJECT_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite";
let mpObjectDetector = null;
let mpInitPromise = null;
let mpRafId = null;
let mpLastVideoTime = -1;
let mpLastTimestampMs = 0;
let cameraMpTracks = [];
let cameraMpNextTrackId = 1;
let lastGeminiCameraBoxes = [];
let lastGeminiCameraMs = 0;

const DEFAULT_EXAMPLES = [
    {
        filename: "yts4.mp4",
        path: "VIDEO_TEST/yts4.mp4",
        thumbnail_url: "thumbnails/yts4.jpg"
    },
    {
        filename: "mixkit.mp4",
        path: "VIDEO_TEST/mixkit.mp4",
        thumbnail_url: "thumbnails/mixkit.jpg"
    },
    {
        filename: "280167556-female-teacher-checking-kids-d.mp4",
        path: "VIDEO_TEST/280167556-female-teacher-checking-kids-d.mp4",
        thumbnail_url: "thumbnails/280167556-female-teacher-checking-kids-d.jpg"
    },
    {
        filename: "fromYout10s.mp4",
        path: "VIDEO_TEST/fromYout10s.mp4",
        thumbnail_url: "thumbnails/fromYout10s.jpg"
    },
    {
        filename: "Burping.mp4",
        path: "VIDEO_TEST/Burping.mp4",
        thumbnail_url: "thumbnails/Burping.jpg"
    },
    {
        filename: "Need(Hungry).mp4",
        path: "VIDEO_TEST/Need(Hungry).mp4",
        thumbnail_url: "thumbnails/Need(Hungry).jpg"
    },
    {
        filename: "Need(Ta_uot).mp4",
        path: "VIDEO_TEST/Need(Ta_uot).mp4",
        thumbnail_url: "thumbnails/Need(Ta_uot).jpg"
    },
    {
        filename: "PainByColic.mp4",
        path: "VIDEO_TEST/PainByColic.mp4",
        thumbnail_url: "thumbnails/PainByColic.jpg"
    }
];

function renderExamples(examples) {
    examplesGrid.innerHTML = "";
    examples.forEach((ex, idx) => {
        const card = document.createElement("div");
        card.className = "example-card";
        card.innerHTML = `
            <div class="example-thumb-wrapper">
                <img class="example-thumb-img" src="${ex.thumbnail_url}" alt="${ex.filename}">
            </div>
            <div class="example-name">${ex.filename}</div>
        `;
        card.addEventListener("click", () => {
            selectExample(ex.path, card, ex.thumbnail_url);
        });
        examplesGrid.appendChild(card);

        // Auto-select first example video
        if (idx === 0 && !currentVideoPath) {
            selectExample(ex.path, card, ex.thumbnail_url);
        }
    });
}

// 1. Initial Load: Fetch Test Examples with Visual Thumbnails (fallback to static VIDEO_TEST/)
async function loadExamples() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/examples`);
        if (!response.ok) {
            renderExamples(DEFAULT_EXAMPLES);
            return;
        }
        const data = await response.json();
        const backendByName = new Map((data.examples || []).map(ex => [ex.filename, ex]));
        const examples = DEFAULT_EXAMPLES.map(ex => backendByName.get(ex.filename) || ex);
        renderExamples(examples);
    } catch (err) {
        console.warn("Backend unavailable, loading static VIDEO_TEST examples:", err);
        renderExamples(DEFAULT_EXAMPLES);
    }
}

function showOutputPreviewImage(imgUrl) {
    if (!imgUrl || isCameraActive) return;
    outputPreviewSeq += 1;
    const liveStage = document.getElementById("liveCameraStage");
    if (liveStage) liveStage.style.display = "none";
    resultPlaceholder.style.display = "none";
    outputFrame.src = imgUrl;
    outputFrame.style.display = "block";
}

function showOutputPreviewFromVideoUrl(videoUrl) {
    if (!videoUrl || isCameraActive) return;
    const reqSeq = ++outputPreviewSeq;
    const tempVid = document.createElement("video");
    tempVid.muted = true;
    tempVid.playsInline = true;
    tempVid.preload = "auto";
    tempVid.src = videoUrl;

    let done = false;
    const cleanup = () => {
        tempVid.onloadeddata = null;
        tempVid.onseeked = null;
        tempVid.onerror = null;
        tempVid.pause();
        tempVid.removeAttribute("src");
        tempVid.load();
    };
    const captureFrame = () => {
        if (done) return;
        done = true;
        try {
            if (reqSeq !== outputPreviewSeq || isCameraActive || isPlaybackStarted) return;
            const vw = tempVid.videoWidth;
            const vh = tempVid.videoHeight;
            if (vw > 0 && vh > 0) {
                const maxW = 640;
                const scale = vw > maxW ? (maxW / vw) : 1;
                const canvas = document.createElement("canvas");
                canvas.width = Math.max(2, Math.round(vw * scale));
                canvas.height = Math.max(2, Math.round(vh * scale));
                const ctx = canvas.getContext("2d");
                ctx.drawImage(tempVid, 0, 0, canvas.width, canvas.height);
                const dataUrl = canvas.toDataURL("image/jpeg", 0.8);
                if (reqSeq === outputPreviewSeq && !isCameraActive && !isPlaybackStarted) {
                    const liveStage = document.getElementById("liveCameraStage");
                    if (liveStage) liveStage.style.display = "none";
                    resultPlaceholder.style.display = "none";
                    outputFrame.src = dataUrl;
                    outputFrame.style.display = "block";
                }
            }
        } catch (err) {
            console.warn("First-frame preview capture skipped:", err);
        } finally {
            cleanup();
        }
    };

    const timer = setTimeout(() => {
        if (!done) {
            done = true;
            cleanup();
        }
    }, 4500);

    tempVid.onloadeddata = () => {
        if (tempVid.duration && Number.isFinite(tempVid.duration) && tempVid.duration > 0.1) {
            tempVid.onseeked = () => { clearTimeout(timer); captureFrame(); };
            try {
                tempVid.currentTime = Math.min(0.05, tempVid.duration / 4);
            } catch (_) {
                clearTimeout(timer);
                captureFrame();
            }
        } else {
            clearTimeout(timer);
            captureFrame();
        }
    };
    tempVid.onerror = () => {
        clearTimeout(timer);
        if (!done) {
            done = true;
            cleanup();
        }
    };
    tempVid.load();
}

// 2. Select an Example Video
function selectExample(path, cardElement, thumbnailUrl) {
    if (cameraStream) {
        stopCameraStream();
    }
    if (isAnalyzing) {
        stopAnalysis();
    }

    if (currentUploadedObjectUrl) {
        URL.revokeObjectURL(currentUploadedObjectUrl);
        currentUploadedObjectUrl = "";
    }
    currentVideoPath = path;

    // Highlight selected card
    document.querySelectorAll(".example-card").forEach(c => c.classList.remove("selected"));
    if (cardElement) {
        cardElement.classList.add("selected");
    }

    // Serve static VIDEO_TEST/ directly from Frontend/Vercel when available; uploaded videos come from backend
    inputVideo.srcObject = null;
    inputVideo.muted = false;
    inputVideo.controls = true;
    inputVideo.src = path.startsWith("VIDEO_TEST/")
        ? path
        : `${API_BASE_URL}/api/video?path=${encodeURIComponent(path)}`;
    if (thumbnailUrl) {
        inputVideo.poster = thumbnailUrl;
    }
    inputVideo.style.display = "block";
    dropzone.style.display = "none";
    inputVideo.load();

    resetOutputs();
    const displayName = path.split("/").pop() || path;
    statusBanner.className = "status-banner";
    statusBanner.style.backgroundColor = "#F1F5F9";
    statusBanner.style.color = "#475569";
    statusBanner.textContent = `SẴN SÀNG: Đã chọn video ${displayName}. Vui lòng bấm "Phân Tích Video".`;
    if (thumbnailUrl) {
        showOutputPreviewImage(thumbnailUrl);
    } else {
        showOutputPreviewFromVideoUrl(inputVideo.src);
    }
}

// 3. File Upload Handling
dropzone.addEventListener("click", () => {
    fileInput.click();
});

fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) {
        handleUploadFile(file);
    }
});

dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) {
        handleUploadFile(file);
    }
});

const CLIENT_COMPRESS_MIN_BYTES = 2.5 * 1024 * 1024; // Compress uploads larger than 2.5 MB
const CLIENT_COMPRESS_MAX_AUDIO_FILE_BYTES = 55 * 1024 * 1024; // Avoid decoding huge >55MB files in JS RAM
const CLIENT_COMPRESS_MAX_WIDTH = 384;
const CLIENT_COMPRESS_FPS = 0.5;
const CLIENT_COMPRESS_MAX_FRAMES = 120;

function encodePcm16WavBlob(float32Samples, sampleRate = 16000) {
    const numSamples = float32Samples.length;
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    const writeStr = (offset, str) => {
        for (let i = 0; i < str.length; i++) {
            view.setUint8(offset + i, str.charCodeAt(i));
        }
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, numSamples * 2, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i++) {
        const s = Math.max(-1, Math.min(1, float32Samples[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        offset += 2;
    }
    return new Blob([buffer], { type: "audio/wav" });
}

async function extractCompactAudioWav(file, durationSec) {
    if (file.size > CLIENT_COMPRESS_MAX_AUDIO_FILE_BYTES) {
        return { ok: false, blob: null };
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
        return { ok: false, blob: null };
    }

    let audioCtx = null;
    try {
        const arrayBuf = await file.arrayBuffer();
        audioCtx = new AudioCtx();
        const decoded = await audioCtx.decodeAudioData(arrayBuf.slice(0));
        const numCh = decoded.numberOfChannels || 1;
        const srcLen = decoded.length;
        const srcSr = decoded.sampleRate || 44100;

        // Mix down to mono
        const mono = new Float32Array(srcLen);
        for (let c = 0; c < numCh; c++) {
            const chData = decoded.getChannelData(c);
            const gain = 1 / numCh;
            for (let i = 0; i < srcLen; i++) {
                mono[i] += chData[i] * gain;
            }
        }

        // Downsample to 16kHz mono
        const pcm16k = downsampleTo16k(mono, srcSr);
        if (!pcm16k || pcm16k.length < 4000) {
            return { ok: true, blob: null };
        }

        // Skip uploading silent audio (saves bandwidth)
        let sumSq = 0;
        for (let i = 0; i < pcm16k.length; i += 4) {
            sumSq += pcm16k[i] * pcm16k[i];
        }
        const rms = Math.sqrt(sumSq / Math.max(1, Math.ceil(pcm16k.length / 4)));
        if (rms < 0.005) {
            return { ok: true, blob: null };
        }

        // For short videos (<= 25s), keep the most active 12s clip (~380 KB max)
        let finalPcm = pcm16k;
        const maxClipSamples = (durationSec > 0 && durationSec <= 25) ? (16000 * 12) : (16000 * 60);
        if (pcm16k.length > maxClipSamples) {
            let bestStart = 0;
            let bestEnergy = -1;
            const step = 16000;
            for (let start = 0; start <= pcm16k.length - maxClipSamples; start += step) {
                let energy = 0;
                for (let j = start; j < start + maxClipSamples; j += 16) {
                    energy += pcm16k[j] * pcm16k[j];
                }
                if (energy > bestEnergy) {
                    bestEnergy = energy;
                    bestStart = start;
                }
            }
            finalPcm = pcm16k.subarray(bestStart, bestStart + maxClipSamples);
        }

        return { ok: true, blob: encodePcm16WavBlob(finalPcm, 16000) };
    } catch (err) {
        // EncodingError commonly means video has no audio track (safe to continue without audio)
        if (err && err.name === "EncodingError") {
            return { ok: true, blob: null };
        }
        console.warn("Client audio decode skipped:", err);
        return { ok: false, blob: null };
    } finally {
        if (audioCtx) {
            try { await audioCtx.close(); } catch (_) {}
        }
    }
}

async function compressVideoToBundle(file, objectUrl, onProgress) {
    if (file.size <= CLIENT_COMPRESS_MIN_BYTES) {
        return null;
    }

    const tempVid = document.createElement("video");
    tempVid.muted = true;
    tempVid.playsInline = true;
    tempVid.preload = "auto";
    tempVid.src = objectUrl;

    try {
        await new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(new Error("Metadata timeout")), 6000);
            tempVid.onloadedmetadata = () => { clearTimeout(timer); resolve(); };
            tempVid.onerror = () => { clearTimeout(timer); reject(new Error("Video decode unsupported")); };
            tempVid.load();
        });

        const duration = tempVid.duration;
        const vw = tempVid.videoWidth;
        const vh = tempVid.videoHeight;
        if (!Number.isFinite(duration) || duration <= 0.1 || vw <= 0 || vh <= 0) {
            return null;
        }

        // Compute timestamps at 1.0 FPS (capped at max frames)
        const targetCount = Math.min(CLIENT_COMPRESS_MAX_FRAMES, Math.max(1, Math.ceil(duration * CLIENT_COMPRESS_FPS)));
        const stepSec = targetCount > 1 ? (duration / targetCount) : duration;
        const timestamps = [];
        for (let i = 0; i < targetCount; i++) {
            const t = Math.min(Math.max(0.04, i * stepSec + 0.04), Math.max(0.04, duration - 0.05));
            timestamps.push(Number(t.toFixed(2)));
        }

        const outW = Math.min(CLIENT_COMPRESS_MAX_WIDTH, vw);
        const outH = Math.max(2, Math.round((vh / vw) * outW));
        const canvas = document.createElement("canvas");
        canvas.width = outW;
        canvas.height = outH;
        const ctx = canvas.getContext("2d");

        const seekTo = (tSec) => new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
                tempVid.onseeked = null;
                reject(new Error("Seek timeout"));
            }, 3000);
            tempVid.onseeked = () => {
                clearTimeout(timer);
                tempVid.onseeked = null;
                resolve();
            };
            tempVid.currentTime = tSec;
        });

        const frames = [];
        let totalBytes = 0;
        for (let i = 0; i < timestamps.length; i++) {
            await seekTo(timestamps[i]);
            ctx.drawImage(tempVid, 0, 0, outW, outH);
            const blob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.55));
            if (!blob) continue;
            frames.push(blob);
            totalBytes += blob.size;
            if (typeof onProgress === "function") {
                onProgress(Math.round(((i + 1) / timestamps.length) * 85));
            }
        }

        if (frames.length === 0) {
            return null;
        }

        if (typeof onProgress === "function") onProgress(90);
        const audioRes = await extractCompactAudioWav(file, duration);
        if (!audioRes.ok) {
            // Preserve audio fidelity by falling back to direct upload when audio cannot be decoded in JS
            return null;
        }
        if (audioRes.blob) {
            totalBytes += audioRes.blob.size;
        }
        if (typeof onProgress === "function") onProgress(100);

        // Only use compressed bundle if it significantly reduces upload size
        if (totalBytes >= file.size * 0.75) {
            return null;
        }

        return {
            meta: {
                duration_sec: Number(duration.toFixed(2)),
                fps: Number((frames.length / Math.max(0.1, duration)).toFixed(3)),
                timestamps: timestamps.slice(0, frames.length),
                has_audio: Boolean(audioRes.blob),
            },
            frames,
            audioBlob: audioRes.blob,
            totalBytes,
        };
    } catch (err) {
        console.warn("Client video compression skipped, falling back to direct upload:", err);
        return null;
    } finally {
        tempVid.pause();
        tempVid.removeAttribute("src");
        tempVid.load();
    }
}

function uploadCompressedBundleWithProgress(fileName, bundle, onProgress) {
    return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        const formData = new FormData();
        formData.append("filename", fileName);
        formData.append("meta", JSON.stringify(bundle.meta));
        bundle.frames.forEach((blob, idx) => {
            formData.append("frames", blob, `${String(idx).padStart(4, "0")}.jpg`);
        });
        if (bundle.audioBlob) {
            formData.append("audio", bundle.audioBlob, "audio.wav");
        }

        xhr.open("POST", `${API_BASE_URL}/api/upload-compressed`, true);

        xhr.upload.onprogress = (e) => {
            if (e.lengthComputable && typeof onProgress === "function") {
                const pct = Math.min(100, Math.round((e.loaded / e.total) * 100));
                onProgress(pct, e.loaded, e.total);
            }
        };

        xhr.onload = () => {
            if (xhr.status >= 200 && xhr.status < 300) {
                try {
                    resolve(JSON.parse(xhr.responseText));
                } catch (_) {
                    reject(new Error("Phản hồi JSON từ server không hợp lệ."));
                }
            } else {
                reject(new Error(`Lỗi HTTP ${xhr.status} khi tải lên gói video nén.`));
            }
        };

        xhr.onerror = () => reject(new Error("Lỗi kết nối mạng khi tải lên video nén."));
        xhr.onabort = () => reject(new Error("Đã huỷ tải lên video."));
        xhr.send(formData);
    });
}

function uploadFileWithProgress(file, onProgress) {
    return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        const formData = new FormData();
        formData.append("file", file);

        xhr.open("POST", `${API_BASE_URL}/api/upload`, true);

        xhr.upload.onprogress = (e) => {
            if (e.lengthComputable && typeof onProgress === "function") {
                const pct = Math.min(100, Math.round((e.loaded / e.total) * 100));
                onProgress(pct, e.loaded, e.total);
            }
        };

        xhr.onload = () => {
            if (xhr.status >= 200 && xhr.status < 300) {
                try {
                    resolve(JSON.parse(xhr.responseText));
                } catch (parseErr) {
                    reject(new Error("Phản hồi JSON từ server không hợp lệ."));
                }
            } else {
                reject(new Error(`Lỗi HTTP ${xhr.status} khi tải lên video.`));
            }
        };

        xhr.onerror = () => reject(new Error("Lỗi kết nối mạng khi tải lên video."));
        xhr.onabort = () => reject(new Error("Đã huỷ tải lên video."));
        xhr.send(formData);
    });
}

async function handleUploadFile(file) {
    if (cameraStream) {
        stopCameraStream();
    }
    if (isAnalyzing) {
        stopAnalysis();
    }

    // Unselect examples
    document.querySelectorAll(".example-card").forEach(c => c.classList.remove("selected"));

    // Preview immediately from local browser memory (0ms, no re-downloading from Render)
    if (currentUploadedObjectUrl) {
        URL.revokeObjectURL(currentUploadedObjectUrl);
    }
    currentUploadedObjectUrl = URL.createObjectURL(file);
    currentVideoPath = "";

    inputVideo.srcObject = null;
    inputVideo.muted = false;
    inputVideo.controls = true;
    inputVideo.poster = "";
    inputVideo.src = currentUploadedObjectUrl;
    inputVideo.style.display = "block";
    dropzone.style.display = "none";
    inputVideo.load();
    resetOutputs();
    // Show first frame immediately in Output viewer (especially helpful on mobile where Input panel is hidden)
    showOutputPreviewFromVideoUrl(currentUploadedObjectUrl);

    const origMB = (file.size / (1024 * 1024)).toFixed(2);
    runBtn.disabled = true;
    statusBanner.className = "status-banner";
    statusBanner.style.backgroundColor = "#F1F5F9";
    statusBanner.style.color = "#475569";

    try {
        let compressedBundle = null;
        if (file.size > CLIENT_COMPRESS_MIN_BYTES) {
            statusBanner.textContent = `ĐANG NÉN VIDEO (384p) ĐỂ TẢI NHANH HƠN: ${file.name} (${origMB} MB — 0%)...`;
            compressedBundle = await compressVideoToBundle(file, currentUploadedObjectUrl, (pct) => {
                statusBanner.textContent = `ĐANG NÉN VIDEO (384p) ĐỂ TẢI NHANH HƠN: ${file.name} (${origMB} MB — ${pct}%)...`;
            });
        }

        let data = null;
        if (compressedBundle) {
            const compMB = (compressedBundle.totalBytes / (1024 * 1024)).toFixed(2);
            statusBanner.textContent = `ĐANG TẢI LÊN (${origMB} MB → ${compMB} MB): 0%...`;
            try {
                data = await uploadCompressedBundleWithProgress(file.name, compressedBundle, (pct, loaded, total) => {
                    const loadedMB = (loaded / (1024 * 1024)).toFixed(2);
                    const totMB = (total / (1024 * 1024)).toFixed(2);
                    if (pct >= 100) {
                        statusBanner.textContent = `ĐANG LƯU TRÊN SERVER (${origMB} MB → ${compMB} MB — 100%)...`;
                    } else {
                        statusBanner.textContent = `ĐANG TẢI LÊN (${origMB} MB → ${compMB} MB): ${loadedMB} / ${totMB} MB (${pct}%)...`;
                    }
                });
            } catch (bundleErr) {
                console.warn("Compressed upload failed, falling back to direct upload:", bundleErr);
                compressedBundle = null;
            }
        }

        if (!data) {
            statusBanner.textContent = `ĐANG TẢI LÊN: ${file.name} (0.00 / ${origMB} MB — 0%)...`;
            data = await uploadFileWithProgress(file, (pct, loaded, total) => {
                const loadedMB = (loaded / (1024 * 1024)).toFixed(2);
                const totMB = (total / (1024 * 1024)).toFixed(2);
                if (pct >= 100) {
                    statusBanner.textContent = `ĐANG LƯU TRÊN SERVER: ${file.name} (${totMB} MB — 100%)...`;
                } else {
                    statusBanner.textContent = `ĐANG TẢI LÊN: ${file.name} (${loadedMB} / ${totMB} MB — ${pct}%)...`;
                }
            });
        }

        currentVideoPath = data.path;
        runBtn.disabled = false;
        if (compressedBundle) {
            const compMB = (compressedBundle.totalBytes / (1024 * 1024)).toFixed(2);
            statusBanner.textContent = `SẴN SÀNG: Đã nén & tải lên ${data.filename} (${origMB} MB → ${compMB} MB). Bấm "Phân Tích Video".`;
        } else {
            statusBanner.textContent = `SẴN SÀNG: Đã tải lên thành công ${data.filename}. Vui lòng bấm "Phân Tích Video".`;
        }
        return true;
    } catch (err) {
        console.error("Upload failed:", err);
        runBtn.disabled = false;
        statusBanner.textContent = `LỖI: Không thể tải lên video. Vui lòng thử lại.`;
        return false;
    }
}

// 3b. Real-Time Computer Camera Capture & Live Analysis
function updateSwitchCameraButtonUI() {
    if (!switchCameraBtn) return;
    if (!isCameraActive) {
        switchCameraBtn.style.display = "none";
        switchCameraBtn.disabled = false;
        return;
    }
    switchCameraBtn.style.display = "inline-flex";
    switchCameraBtn.disabled = isSwitchingCamera;
    const isRear = cameraFacingMode === "environment";
    if (switchCameraLabel) {
        switchCameraLabel.textContent = isSwitchingCamera
            ? "Đang đổi..."
            : (isRear ? "Cam Trước" : "Cam Sau");
    }
    switchCameraBtn.title = isRear
        ? "Đang dùng camera sau — bấm để chuyển sang camera trước"
        : "Đang dùng camera trước — bấm để chuyển sang camera sau";
}

function resetCameraButton() {
    if (cameraBtn) {
        cameraBtn.textContent = "Bật Camera";
        cameraBtn.classList.remove("camera-active");
    }
    updateSwitchCameraButtonUI();
}

function downsampleTo16k(inputFloat32, inputSampleRate) {
    if (inputSampleRate === 16000) return inputFloat32;
    const ratio = inputSampleRate / 16000;
    const outLen = Math.floor(inputFloat32.length / ratio);
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
        out[i] = inputFloat32[Math.floor(i * ratio)];
    }
    return out;
}

function appendAudioToRing(samples16k) {
    const cap = cameraPcmRing.length;
    if (samples16k.length >= cap) {
        cameraPcmRing.set(samples16k.subarray(samples16k.length - cap));
        cameraPcmFilled = cap;
        return;
    }
    const shift = samples16k.length;
    cameraPcmRing.copyWithin(0, shift);
    cameraPcmRing.set(samples16k, cap - shift);
    cameraPcmFilled = Math.min(cap, cameraPcmFilled + shift);
}

function getCameraAudioBase64() {
    if (cameraPcmFilled < 4000) return "";
    const slice = cameraPcmRing.subarray(cameraPcmRing.length - cameraPcmFilled);
    const bytes = new Uint8Array(slice.buffer, slice.byteOffset, slice.byteLength);
    let binary = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
}

let lastDrawnOverlayBoxes = [];

function clearCameraOverlay() {
    lastDrawnOverlayBoxes = [];
    cameraDisplayedBoxes = [];
    cameraTargetBoxes = [];
    if (cameraBoxAnimRaf) {
        cancelAnimationFrame(cameraBoxAnimRaf);
        cameraBoxAnimRaf = null;
    }
    const canvas = document.getElementById("cameraOverlayCanvas");
    if (canvas) {
        const ctx = canvas.getContext("2d");
        if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
}

function drawCameraOverlayBoxes(boxes) {
    lastDrawnOverlayBoxes = Array.isArray(boxes) ? boxes : [];
    const video = document.getElementById("liveOutputVideo");
    const canvas = document.getElementById("cameraOverlayCanvas");
    if (!video || !canvas) return;

    const canvasRect = canvas.getBoundingClientRect();
    const videoRect = video.getBoundingClientRect();
    if (canvasRect.width <= 0 || canvasRect.height <= 0 || videoRect.width <= 0 || videoRect.height <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round(canvasRect.width * dpr);
    const ch = Math.round(canvasRect.height * dpr);
    if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
    }

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);
    if (!Array.isArray(boxes) || boxes.length === 0) return;

    // Fallback to inputVideo dimensions if liveOutputVideo metadata is not ready yet
    const vw = video.videoWidth || (!isCameraActive && inputVideo ? inputVideo.videoWidth : 0) || videoRect.width;
    const vh = video.videoHeight || (!isCameraActive && inputVideo ? inputVideo.videoHeight : 0) || videoRect.height;
    const containerAspect = videoRect.width / videoRect.height;
    const videoAspect = vw / vh;

    let drawW, drawH, offsetX, offsetY;
    if (videoAspect > containerAspect) {
        drawW = videoRect.width;
        drawH = videoRect.width / videoAspect;
        offsetX = (videoRect.left - canvasRect.left);
        offsetY = (videoRect.top - canvasRect.top) + (videoRect.height - drawH) / 2;
    } else {
        drawH = videoRect.height;
        drawW = videoRect.height * videoAspect;
        offsetX = (videoRect.left - canvasRect.left) + (videoRect.width - drawW) / 2;
        offsetY = (videoRect.top - canvasRect.top);
    }

    const isCompact = drawW < 360;
    const fontSize = isCompact ? 11 : 13;
    const labelH = isCompact ? 17 : 20;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.font = `600 ${fontSize}px system-ui, -apple-system, sans-serif`;
    ctx.lineWidth = isCompact ? 2 : 2.5;

    for (const b of boxes) {
        const x1 = offsetX + b.x1 * drawW;
        const y1 = offsetY + b.y1 * drawH;
        const bw = (b.x2 - b.x1) * drawW;
        const bh = (b.y2 - b.y1) * drawH;
        if (bw <= 2 || bh <= 2) continue;

        const isPending = b.role === "pending";
        const isAdult = b.role === "adult";
        const color = isPending ? "#38BDF8" : (isAdult ? "#00FFA3" : "#FF3232");
        const idStr = (typeof b.track_id === "number") ? ` #${b.track_id}` : "";
        const ageStr = (typeof b.age === "number" && Number.isFinite(b.age)) ? ` ~${Math.round(b.age)}t` : "";
        const roleLabel = isPending ? "DANG XAC DINH" : (isAdult ? "NGUOI LON" : "TRE EM");
        const label = `${roleLabel}${idStr}${ageStr} ${Math.round((b.conf || 0.85) * 100)}%`;

        ctx.strokeStyle = color;
        ctx.strokeRect(x1, y1, bw, bh);

        const tw = ctx.measureText(label).width;
        const badgeW = tw + 8;
        const lx = Math.max(offsetX, Math.min(offsetX + drawW - badgeW, x1));
        const ly = Math.max(offsetY, y1 - labelH);
        ctx.fillStyle = color;
        ctx.fillRect(lx, ly, badgeW, labelH);
        ctx.fillStyle = "#000000";
        ctx.fillText(label, lx + 4, ly + labelH - (isCompact ? 4 : 6));
    }
    ctx.restore();
}

function redrawOverlayOnResize() {
    if (lastDrawnOverlayBoxes.length === 0) return;
    const liveStage = document.getElementById("liveCameraStage");
    if (!liveStage || liveStage.style.display === "none") return;
    drawCameraOverlayBoxes(lastDrawnOverlayBoxes);
}

function stopCameraStream() {
    isCameraActive = false;
    isSwitchingCamera = false;
    cameraCurrentDeviceId = "";
    updateSwitchCameraButtonUI();
    if (mpRafId) {
        cancelAnimationFrame(mpRafId);
        mpRafId = null;
    }
    mpLastVideoTime = -1;
    cameraMpTracks = [];
    lastGeminiCameraBoxes = [];
    lastGeminiCameraMs = 0;
    if (cameraLoopTimer) {
        clearTimeout(cameraLoopTimer);
        cameraLoopTimer = null;
    }
    if (cameraAbortController) {
        try { cameraAbortController.abort(); } catch (_) {}
        cameraAbortController = null;
    }
    if (cameraAudioProcessor) {
        try { cameraAudioProcessor.disconnect(); } catch (_) {}
        cameraAudioProcessor = null;
    }
    if (cameraAudioSource) {
        try { cameraAudioSource.disconnect(); } catch (_) {}
        cameraAudioSource = null;
    }
    if (cameraAudioCtx) {
        try { cameraAudioCtx.close(); } catch (_) {}
        cameraAudioCtx = null;
    }
    cameraPcmFilled = 0;
    cameraLastFrameMs = 0;
    cameraFrameCount = 0;
    cameraDisplayedBoxes = [];
    cameraTargetBoxes = [];
    if (cameraBoxAnimRaf) {
        cancelAnimationFrame(cameraBoxAnimRaf);
        cameraBoxAnimRaf = null;
    }

    const liveStage = document.getElementById("liveCameraStage");
    const liveVid = document.getElementById("liveOutputVideo");
    if (liveVid) liveVid.srcObject = null;
    if (liveStage) liveStage.style.display = "none";
    clearCameraOverlay();
    if (visionStatus) visionStatus.textContent = "-";
    if (audioStatus) audioStatus.textContent = "-";
    if (causeStatus) causeStatus.textContent = "-";

    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }
    inputVideo.srcObject = null;
    inputVideo.muted = false;
    inputVideo.controls = true;
    stopBtn.disabled = !isAnalyzing;
    runBtn.disabled = isAnalyzing;
    resetCameraButton();
}

function computeCameraAudioRms() {
    if (cameraPcmFilled < 1600) return 0;
    let sumSq = 0;
    for (let i = 0; i < cameraPcmFilled; i++) {
        const v = cameraPcmRing[i];
        sumSq += v * v;
    }
    return Math.sqrt(sumSq / cameraPcmFilled);
}

function animateCameraOverlayTo(newBoxes) {
    const prevBoxes = cameraDisplayedBoxes.length > 0 ? cameraDisplayedBoxes : newBoxes;
    cameraTargetBoxes = newBoxes || [];
    cameraBoxAnimStartMs = performance.now();
    if (cameraBoxAnimRaf) {
        cancelAnimationFrame(cameraBoxAnimRaf);
        cameraBoxAnimRaf = null;
    }

    const tick = (now) => {
        if (!isCameraActive) return;
        const alpha = Math.min(1, (now - cameraBoxAnimStartMs) / CAMERA_BOX_LERP_MS);
        const blended = interpolateStepBoxes(
            { current_time_sec: 0, boxes: prevBoxes },
            { current_time_sec: 1, boxes: cameraTargetBoxes },
            alpha
        );
        cameraDisplayedBoxes = blended;
        drawCameraOverlayBoxes(blended);
        if (alpha < 1) {
            cameraBoxAnimRaf = requestAnimationFrame(tick);
        } else {
            cameraDisplayedBoxes = cameraTargetBoxes;
            cameraBoxAnimRaf = null;
        }
    };
    cameraBoxAnimRaf = requestAnimationFrame(tick);
}

function computeBoxIoU(a, b) {
    const ix1 = Math.max(a.x1, b.x1);
    const iy1 = Math.max(a.y1, b.y1);
    const ix2 = Math.min(a.x2, b.x2);
    const iy2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
    const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
    const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
    const union = areaA + areaB - inter;
    return union > 0 ? inter / union : 0;
}

function boxCenterDist(a, b) {
    const acx = (a.x1 + a.x2) * 0.5;
    const acy = (a.y1 + a.y2) * 0.5;
    const bcx = (b.x1 + b.x2) * 0.5;
    const bcy = (b.y1 + b.y2) * 0.5;
    return Math.hypot(acx - bcx, acy - bcy);
}

async function initCameraMediaPipe() {
    if (mpObjectDetector) return mpObjectDetector;
    if (mpInitPromise) return mpInitPromise;

    mpInitPromise = (async () => {
        try {
            const visionPkg = await import(MP_TASKS_VISION_URL);
            const { FilesetResolver, ObjectDetector } = visionPkg;
            const fileset = await FilesetResolver.forVisionTasks(MP_WASM_ROOT);
            try {
                mpObjectDetector = await ObjectDetector.createFromOptions(fileset, {
                    baseOptions: {
                        modelAssetPath: MP_OBJECT_MODEL_URL,
                        delegate: "GPU",
                    },
                    runningMode: "VIDEO",
                    scoreThreshold: 0.70,
                    maxResults: 6,
                    categoryAllowlist: ["person"],
                });
            } catch (gpuErr) {
                console.warn("MediaPipe GPU delegate unavailable, falling back to CPU:", gpuErr);
                mpObjectDetector = await ObjectDetector.createFromOptions(fileset, {
                    baseOptions: {
                        modelAssetPath: MP_OBJECT_MODEL_URL,
                        delegate: "CPU",
                    },
                    runningMode: "VIDEO",
                    scoreThreshold: 0.70,
                    maxResults: 6,
                    categoryAllowlist: ["person"],
                });
            }
            return mpObjectDetector;
        } catch (err) {
            console.warn("MediaPipe ObjectDetector init failed (using server-only camera mode):", err);
            mpInitPromise = null;
            return null;
        }
    })();

    return mpInitPromise;
}

function updateMpTracksWithDetections(dets, nowMs) {
    const usedTracks = new Set();
    const updatedTracks = [];

    for (const det of dets) {
        let bestIdx = -1;
        let bestScore = -1e9;
        for (let i = 0; i < cameraMpTracks.length; i++) {
            if (usedTracks.has(i)) continue;
            const tr = cameraMpTracks[i];
            const iou = computeBoxIoU(det, tr);
            const dist = boxCenterDist(det, tr);
            if (iou >= 0.15 || dist < 0.28) {
                const score = iou * 2.0 - dist;
                if (score > bestScore) {
                    bestScore = score;
                    bestIdx = i;
                }
            }
        }

        if (bestIdx >= 0) {
            usedTracks.add(bestIdx);
            const tr = cameraMpTracks[bestIdx];
            // Responsive EMA (0.72 new) for instant tracking with zero jitter
            const alpha = 0.72;
            tr.x1 = tr.x1 + (det.x1 - tr.x1) * alpha;
            tr.y1 = tr.y1 + (det.y1 - tr.y1) * alpha;
            tr.x2 = tr.x2 + (det.x2 - tr.x2) * alpha;
            tr.y2 = tr.y2 + (det.y2 - tr.y2) * alpha;
            tr.mpConf = det.score;
            tr.misses = 0;
            tr.lastSeenAt = nowMs;
            updatedTracks.push(tr);
        } else {
            // New person track: try inheriting role from a fresh Gemini detection if overlapping
            let initRole = "pending";
            let initConf = det.score;
            if (nowMs - lastGeminiCameraMs < 5000 && lastGeminiCameraBoxes.length > 0) {
                let bestG = null;
                let bestGScore = -1e9;
                for (const g of lastGeminiCameraBoxes) {
                    const iou = computeBoxIoU(det, g);
                    const dist = boxCenterDist(det, g);
                    if (iou >= 0.15 || dist < 0.30) {
                        const sc = iou * 2.0 - dist;
                        if (sc > bestGScore) {
                            bestGScore = sc;
                            bestG = g;
                        }
                    }
                }
                if (bestG) {
                    initRole = bestG.role;
                    initConf = bestG.conf || det.score;
                }
            }
            updatedTracks.push({
                id: cameraMpNextTrackId++,
                x1: det.x1,
                y1: det.y1,
                x2: det.x2,
                y2: det.y2,
                role: initRole,
                conf: initConf,
                mpConf: det.score,
                roleUpdatedAt: initRole === "pending" ? 0 : nowMs,
                lastSeenAt: nowMs,
                misses: 0,
                geminiMisses: 0,
                geminiRejected: false,
            });
        }
    }

    // Keep recently-seen tracks briefly (up to 6 frames ~200ms) to avoid single-frame flicker
    for (let i = 0; i < cameraMpTracks.length; i++) {
        if (usedTracks.has(i)) continue;
        const tr = cameraMpTracks[i];
        tr.misses += 1;
        if (tr.misses <= 6) {
            updatedTracks.push(tr);
        }
    }

    cameraMpTracks = updatedTracks;
}

function mergeGeminiRolesIntoMpTracks(geminiBoxes) {
    const nowMs = Date.now();
    lastGeminiCameraBoxes = Array.isArray(geminiBoxes) ? geminiBoxes : [];
    lastGeminiCameraMs = nowMs;
    if (cameraMpTracks.length === 0) return;

    const usedTracks = new Set();
    for (const g of lastGeminiCameraBoxes) {
        let bestIdx = -1;
        let bestScore = -1e9;
        for (let i = 0; i < cameraMpTracks.length; i++) {
            if (usedTracks.has(i)) continue;
            const tr = cameraMpTracks[i];
            const iou = computeBoxIoU(g, tr);
            const dist = boxCenterDist(g, tr);
            if (iou >= 0.08 || dist < 0.40) {
                const sc = iou * 2.5 - dist;
                if (sc > bestScore) {
                    bestScore = sc;
                    bestIdx = i;
                }
            }
        }
        if (bestIdx >= 0) {
            usedTracks.add(bestIdx);
            cameraMpTracks[bestIdx].role = g.role;
            cameraMpTracks[bestIdx].conf = g.conf || cameraMpTracks[bestIdx].mpConf;
            cameraMpTracks[bestIdx].roleUpdatedAt = nowMs;
            cameraMpTracks[bestIdx].geminiMisses = 0;
            cameraMpTracks[bestIdx].geminiRejected = false;
        }
    }

    // Suppress unconfirmed tracks if Gemini confirms no person is there
    for (let i = 0; i < cameraMpTracks.length; i++) {
        if (usedTracks.has(i)) continue;
        const tr = cameraMpTracks[i];
        tr.geminiMisses = (tr.geminiMisses || 0) + 1;
        if (tr.role === "pending") {
            if (lastGeminiCameraBoxes.length === 0 || tr.geminiMisses >= 1) {
                tr.geminiRejected = true;
            }
        } else if (lastGeminiCameraBoxes.length === 0 || tr.geminiMisses >= 2) {
            tr.role = "pending";
            tr.roleUpdatedAt = 0;
            tr.geminiRejected = true;
        }
    }
}

function runCameraMediaPipeLoop() {
    if (!isCameraActive || !mpObjectDetector) {
        mpRafId = null;
        return;
    }

    const liveVid = document.getElementById("liveOutputVideo");
    const captureVid = (liveVid && liveVid.readyState >= 2 && liveVid.videoWidth > 0) ? liveVid : inputVideo;

    if (captureVid && captureVid.readyState >= 2 && captureVid.videoWidth > 0) {
        if (captureVid.currentTime !== mpLastVideoTime) {
            mpLastVideoTime = captureVid.currentTime;
            const nowMs = Date.now();
            const tsMs = Math.max(mpLastTimestampMs + 1, Math.round(performance.now()));
            mpLastTimestampMs = tsMs;
            try {
                const result = mpObjectDetector.detectForVideo(captureVid, tsMs);
                const vw = captureVid.videoWidth;
                const vh = captureVid.videoHeight;
                const dets = [];
                if (result && Array.isArray(result.detections)) {
                    for (const d of result.detections) {
                        const bb = d.boundingBox;
                        if (!bb || bb.width <= 4 || bb.height <= 4) continue;
                        const score = (d.categories && d.categories[0]) ? d.categories[0].score : 0.7;
                        dets.push({
                            x1: Math.max(0, Math.min(1, bb.originX / vw)),
                            y1: Math.max(0, Math.min(1, bb.originY / vh)),
                            x2: Math.max(0, Math.min(1, (bb.originX + bb.width) / vw)),
                            y2: Math.max(0, Math.min(1, (bb.originY + bb.height) / vh)),
                            score,
                        });
                    }
                }
                updateMpTracksWithDetections(dets, nowMs);

                // Show Gemini-confirmed tracks + high-confidence (>=0.70) pending tracks while waiting for Gemini
                const renderBoxes = cameraMpTracks
                    .filter((tr) =>
                        (tr.role !== "pending" && (nowMs - (tr.roleUpdatedAt || 0) < 6000)) ||
                        (tr.role === "pending" && !tr.geminiRejected)
                    )
                    .map((tr) => ({
                        role: tr.role,
                        conf: tr.role === "pending" ? tr.mpConf : (tr.conf || tr.mpConf),
                        x1: tr.x1,
                        y1: tr.y1,
                        x2: tr.x2,
                        y2: tr.y2,
                    }));

                // If MediaPipe momentarily missed a tiny occluded baby that Gemini just saw (<3.5s), show Gemini box
                if (nowMs - lastGeminiCameraMs < 3500 && lastGeminiCameraBoxes.length > 0) {
                    for (const g of lastGeminiCameraBoxes) {
                        const alreadyCovered = renderBoxes.some(
                            (rb) => computeBoxIoU(rb, g) >= 0.15 || boxCenterDist(rb, g) < 0.22
                        );
                        if (!alreadyCovered) {
                            renderBoxes.push(g);
                        }
                    }
                }

                drawCameraOverlayBoxes(renderBoxes);
            } catch (mpErr) {
                console.warn("MediaPipe frame detect error:", mpErr);
            }
        }
    }

    if (isCameraActive) {
        mpRafId = requestAnimationFrame(runCameraMediaPipeLoop);
    } else {
        mpRafId = null;
    }
}

async function runCameraRealtimeLoop() {
    if (!isCameraActive || !cameraStream) return;
    let frameHadError = false;
    const reqStartMs = Date.now();

    const liveVid = document.getElementById("liveOutputVideo");
    const captureVid = (liveVid && liveVid.readyState >= 2 && liveVid.videoWidth > 0) ? liveVid : inputVideo;

    try {
        if (captureVid && captureVid.readyState >= 2 && captureVid.videoWidth > 0) {
            if (!cameraCanvas) {
                cameraCanvas = document.createElement("canvas");
            }
            // Ultra-lightweight 192px JPEG q0.40 (~3KB) for fastest mobile/cloud upload while keeping full Gemini accuracy
            const maxW = 192;
            const scale = captureVid.videoWidth > maxW ? (maxW / captureVid.videoWidth) : 1;
            cameraCanvas.width = Math.round(captureVid.videoWidth * scale);
            cameraCanvas.height = Math.round(captureVid.videoHeight * scale);
            const ctx = cameraCanvas.getContext("2d");
            ctx.drawImage(captureVid, 0, 0, cameraCanvas.width, cameraCanvas.height);

            const blob = await new Promise(res => cameraCanvas.toBlob(res, "image/jpeg", 0.40));
            if (blob && isCameraActive) {
                const formData = new FormData();
                formData.append("frame", blob, "frame.jpg");
                const nowMs = Date.now();
                // Skip audio on Frame 1 (instant first box!) and skip uploading silent 171KB PCM
                if (cameraFrameCount > 0 && (nowMs - cameraLastAudioSentMs >= 4000)) {
                    if (computeCameraAudioRms() >= 0.008) {
                        const audioB64 = getCameraAudioBase64();
                        if (audioB64) {
                            formData.append("audio_b64", audioB64);
                            cameraLastAudioSentMs = nowMs;
                        }
                    } else {
                        cameraLastAudioSentMs = nowMs;
                    }
                }
                const dtSec = cameraLastFrameMs ? Math.min(4.0, (nowMs - cameraLastFrameMs) / 1000) : 0.5;
                cameraLastFrameMs = nowMs;
                formData.append("session_id", cameraSessionId);
                formData.append("dt_sec", dtSec.toFixed(3));
                formData.append("overlay_only", "1");

                cameraAbortController = new AbortController();
                const resp = await fetch(`${API_BASE_URL}/api/analyze/frame`, {
                    method: "POST",
                    body: formData,
                    signal: cameraAbortController.signal,
                });

                if (!resp.ok) {
                    statusBanner.className = "status-banner";
                    statusBanner.style.backgroundColor = "#FEE2E2";
                    statusBanner.style.color = "#991B1B";
                    const msg = `LỖI CAMERA (HTTP ${resp.status}): Không thể phân tích khung hình.`;
                    statusBanner.textContent = msg;
                    resultPlaceholder.textContent = msg;
                    stopCameraStream();
                    return;
                }

                if (isCameraActive) {
                    const data = await resp.json();
                    cameraFrameCount += 1;

                    resultPlaceholder.style.display = "none";
                    if (Array.isArray(data.boxes)) {
                        if (data.vision_ok !== false) {
                            if (mpObjectDetector) {
                                // MediaPipe owns 30 FPS box positions; Gemini updates semantic adult/baby roles
                                mergeGeminiRolesIntoMpTracks(data.boxes);
                            } else {
                                animateCameraOverlayTo(data.boxes);
                            }
                        }
                    } else if (data.frame_b64) {
                        outputFrame.style.display = "block";
                        outputFrame.src = `data:image/jpeg;base64,${data.frame_b64}`;
                    }

                    statusBanner.className = "status-banner active";
                    statusBanner.style.backgroundColor = data.color;
                    statusBanner.style.color = "#FFFFFF";
                    statusBanner.innerHTML = `
                        <div class="banner-title">${data.title}</div>
                        <div class="banner-desc">${data.description}</div>
                    `;
                    visionStatus.textContent = data.vision_text;
                    audioStatus.textContent = data.audio_text;
                    causeStatus.textContent = data.cause_text;
                }
            }
        }
    } catch (err) {
        if (err.name !== "AbortError") {
            frameHadError = true;
            console.warn("Realtime camera frame error:", err);
            if (isCameraActive) {
                statusBanner.className = "status-banner";
                statusBanner.style.backgroundColor = "#FEE2E2";
                statusBanner.style.color = "#991B1B";
                const msg = `LỖI KẾT NỐI CAMERA: Không gọi được backend (${API_BASE_URL}). Đang thử lại...`;
                statusBanner.textContent = msg;
                if (outputFrame.style.display === "none") {
                    resultPlaceholder.textContent = msg;
                }
            }
        }
    }

    if (isCameraActive) {
        // Smart RPM pacing (~2.0s cycle) prevents hitting Gemini Free Tier RPM limits (which cause 8s fallback stalls)
        const elapsedMs = Date.now() - reqStartMs;
        let delay;
        if (frameHadError) {
            delay = 1000;
        } else if (!captureVid || captureVid.readyState < 2 || captureVid.videoWidth <= 0) {
            delay = 40;
        } else {
            // When 30 FPS MediaPipe tracker is active, Gemini only needs to refresh roles every ~2.5s
            const targetCycleMs = mpObjectDetector ? 2500 : 2000;
            delay = Math.max(150, targetCycleMs - elapsedMs);
        }
        cameraLoopTimer = setTimeout(runCameraRealtimeLoop, delay);
    }
}

async function acquireCameraStream(facingMode, withAudio = true, preferredDeviceId = "") {
    const baseVideo = { width: { ideal: 640 }, height: { ideal: 480 } };
    const videoConstraints = preferredDeviceId
        ? { ...baseVideo, deviceId: { exact: preferredDeviceId } }
        : { ...baseVideo, facingMode: { ideal: facingMode } };

    if (withAudio) {
        try {
            return await navigator.mediaDevices.getUserMedia({
                video: videoConstraints,
                audio: true,
            });
        } catch (_) {
            // Fallback to video-only if microphone permission is denied or unavailable
        }
    }
    return await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
    });
}

async function acquireVideoStreamForSwitch(targetFacingMode, prevDeviceId = "") {
    const baseVideo = { width: { ideal: 640 }, height: { ideal: 480 } };

    // 1. Try exact facingMode first (most reliable on iOS Safari & Android Chrome)
    try {
        return await navigator.mediaDevices.getUserMedia({
            video: { ...baseVideo, facingMode: { exact: targetFacingMode } },
            audio: false,
        });
    } catch (_) {
        // Continue to deviceId / ideal fallbacks
    }

    // 2. Enumerate video inputs to pick an alternate camera deviceId if available
    if (navigator.mediaDevices && typeof navigator.mediaDevices.enumerateDevices === "function") {
        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const videoInputs = devices.filter(d => d.kind === "videoinput");
            if (videoInputs.length > 1) {
                const wantRear = targetFacingMode === "environment";
                const labelRegex = wantRear
                    ? /(back|rear|environment|sau)/i
                    : /(front|user|face|trước)/i;
                const matched =
                    videoInputs.find(d => d.deviceId && d.deviceId !== prevDeviceId && labelRegex.test(d.label || "")) ||
                    videoInputs.find(d => d.deviceId && d.deviceId !== prevDeviceId);
                if (matched) {
                    return await navigator.mediaDevices.getUserMedia({
                        video: { ...baseVideo, deviceId: { exact: matched.deviceId } },
                        audio: false,
                    });
                }
            }
        } catch (_) {
            // Fall through to ideal constraint
        }
    }

    // 3. Final fallback: ideal facingMode
    return await navigator.mediaDevices.getUserMedia({
        video: { ...baseVideo, facingMode: { ideal: targetFacingMode } },
        audio: false,
    });
}

async function switchCamera() {
    if (!isCameraActive || isSwitchingCamera) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;

    const prevFacingMode = cameraFacingMode;
    const prevDeviceId = cameraCurrentDeviceId;
    const targetFacingMode = prevFacingMode === "environment" ? "user" : "environment";

    isSwitchingCamera = true;
    updateSwitchCameraButtonUI();

    const existingAudioTracks = cameraStream ? cameraStream.getAudioTracks() : [];

    // Stop current video tracks first so mobile hardware releases the active camera before opening the other lens
    if (cameraStream) {
        cameraStream.getVideoTracks().forEach(track => track.stop());
    }

    let newVideoStream = null;
    try {
        newVideoStream = await acquireVideoStreamForSwitch(targetFacingMode, prevDeviceId);
    } catch (err) {
        console.warn("Switch camera failed, restoring previous camera:", err);
        try {
            newVideoStream = await acquireCameraStream(prevFacingMode, false, prevDeviceId);
        } catch (restoreErr) {
            console.error("Failed to restore camera:", restoreErr);
            isSwitchingCamera = false;
            stopCameraStream();
            statusBanner.className = "status-banner";
            statusBanner.style.backgroundColor = "#FEE2E2";
            statusBanner.style.color = "#991B1B";
            statusBanner.textContent = "LỖI: Không thể chuyển đổi camera. Vui lòng bật lại camera.";
            return;
        }
    }

    if (!isCameraActive) {
        // User stopped camera while switch was in progress
        newVideoStream.getTracks().forEach(t => t.stop());
        isSwitchingCamera = false;
        updateSwitchCameraButtonUI();
        return;
    }

    const newVideoTrack = newVideoStream.getVideoTracks()[0];
    if (newVideoTrack) {
        const settings = typeof newVideoTrack.getSettings === "function" ? newVideoTrack.getSettings() : {};
        cameraCurrentDeviceId = settings.deviceId || "";
        if (settings.facingMode === "user" || settings.facingMode === "environment") {
            cameraFacingMode = settings.facingMode;
        } else if (!prevDeviceId || cameraCurrentDeviceId !== prevDeviceId) {
            cameraFacingMode = targetFacingMode;
        }
    }

    cameraStream = new MediaStream([
        ...(newVideoTrack ? [newVideoTrack] : []),
        ...existingAudioTracks,
    ]);

    // Reset tracker boxes so boxes from the previous camera lens do not linger
    mpLastVideoTime = -1;
    cameraMpTracks = [];
    lastGeminiCameraBoxes = [];
    clearCameraOverlay();

    inputVideo.srcObject = cameraStream;
    inputVideo.play().catch(() => {});

    const liveVid = document.getElementById("liveOutputVideo");
    if (liveVid) {
        liveVid.srcObject = cameraStream;
        try { await liveVid.play(); } catch (_) {}
    }

    isSwitchingCamera = false;
    updateSwitchCameraButtonUI();
}

async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert("Trình duyệt không hỗ trợ truy cập Camera.");
        return;
    }

    if (isAnalyzing) {
        stopAnalysis();
    }

    try {
        cameraStream = await acquireCameraStream(cameraFacingMode, true);
        const activeVideoTrack = cameraStream.getVideoTracks()[0];
        if (activeVideoTrack && typeof activeVideoTrack.getSettings === "function") {
            const settings = activeVideoTrack.getSettings();
            cameraCurrentDeviceId = settings.deviceId || "";
            if (settings.facingMode === "user" || settings.facingMode === "environment") {
                cameraFacingMode = settings.facingMode;
            }
        }

        document.querySelectorAll(".example-card").forEach(c => c.classList.remove("selected"));
        currentVideoPath = "";

        inputVideo.src = "";
        inputVideo.poster = "";
        inputVideo.srcObject = cameraStream;
        inputVideo.muted = true;
        inputVideo.controls = false;
        inputVideo.style.display = "block";
        dropzone.style.display = "none";
        // Non-fatal on mobile where #inputPanel is hidden (liveOutputVideo plays the visible stream)
        inputVideo.play().catch(() => {});

        if (cameraStream.getAudioTracks().length > 0) {
            try {
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                cameraAudioCtx = new AudioCtx();
                cameraAudioSource = cameraAudioCtx.createMediaStreamSource(cameraStream);
                cameraAudioProcessor = cameraAudioCtx.createScriptProcessor(4096, 1, 1);
                cameraAudioProcessor.onaudioprocess = (e) => {
                    if (!isCameraActive) return;
                    const ch0 = e.inputBuffer.getChannelData(0);
                    appendAudioToRing(downsampleTo16k(ch0, cameraAudioCtx.sampleRate));
                };
                cameraAudioSource.connect(cameraAudioProcessor);
                cameraAudioProcessor.connect(cameraAudioCtx.destination);
            } catch (audioErr) {
                console.warn("WebAudio capture unavailable:", audioErr);
            }
        }

        isCameraActive = true;
        cameraSessionId = `cam_${Date.now()}`;
        cameraLastFrameMs = Date.now();
        cameraLastAudioSentMs = 0;
        cameraFrameCount = 0;
        cameraDisplayedBoxes = [];
        cameraTargetBoxes = [];
        runBtn.disabled = true;
        stopBtn.disabled = false;

        if (cameraBtn) {
            cameraBtn.textContent = "Tắt Camera";
            cameraBtn.classList.add("camera-active");
        }
        updateSwitchCameraButtonUI();

        resetOutputs();
        const liveStage = document.getElementById("liveCameraStage");
        const liveVid = document.getElementById("liveOutputVideo");
        if (liveStage && liveVid) {
            clearCameraOverlay();
            liveVid.pause();
            liveVid.removeAttribute("src");
            liveVid.autoplay = true;
            liveVid.muted = true;
            liveVid.srcObject = cameraStream;
            await liveVid.play();
            liveStage.style.display = "block";
            resultPlaceholder.style.display = "none";
            outputFrame.style.display = "none";
        } else {
            resultPlaceholder.textContent = "Đang kết nối camera trực tiếp (Realtime)...";
        }
        statusBanner.className = "status-banner";
        statusBanner.style.backgroundColor = "#FEF3C7";
        statusBanner.style.color = "#92400E";
        statusBanner.textContent = "CAMERA REALTIME: Đang khởi động bộ bám khung hình 30 FPS & kết nối hệ thống AI...";

        // Start 30 FPS client-side MediaPipe tracker in parallel with background Gemini role/audio loop
        initCameraMediaPipe().then((detector) => {
            if (detector && isCameraActive && !mpRafId) {
                mpLastVideoTime = -1;
                mpRafId = requestAnimationFrame(runCameraMediaPipeLoop);
            }
        });
        runCameraRealtimeLoop();
    } catch (err) {
        console.error("Camera access error:", err);
        stopCameraStream();
        statusBanner.textContent = "LỖI: Không thể mở camera máy tính. Vui lòng kiểm tra quyền truy cập camera.";
    }
}

// Output Audio Synchronization Helpers
function getOutputAudioEl() {
    return document.getElementById("outputAudio");
}

function prepareOutputAudio(videoUrl) {
    const audioEl = getOutputAudioEl();
    if (!audioEl) return;
    if (audioEl.src !== videoUrl) {
        audioEl.src = videoUrl;
        audioEl.load();
    }
    audioEl.currentTime = 0;
}

function syncOutputAudio(timeSec, shouldPlay) {
    const audioEl = getOutputAudioEl();
    if (!audioEl || !audioEl.src) return;
    if (typeof timeSec === "number" && Number.isFinite(timeSec)) {
        if (Math.abs((audioEl.currentTime || 0) - timeSec) > 0.45) {
            try { audioEl.currentTime = Math.max(0, timeSec); } catch (_) {}
        }
    }
    if (shouldPlay && !isPaused) {
        if (audioEl.paused) {
            audioEl.play().catch(() => {});
        }
    } else if (!audioEl.paused) {
        audioEl.pause();
    }
}

function stopOutputAudio(resetTime = false) {
    const audioEl = getOutputAudioEl();
    if (!audioEl) return;
    if (!audioEl.paused) audioEl.pause();
    if (resetTime) {
        try { audioEl.currentTime = 0; } catch (_) {}
    }
}

// 4. Reset Outputs
function stopVideoOverlayLoop() {
    if (videoOverlayRaf) {
        cancelAnimationFrame(videoOverlayRaf);
        videoOverlayRaf = null;
    }
}

function resetOutputs() {
    stopOutputAudio(true);
    stopVideoOverlayLoop();
    clearCameraOverlay();
    isVideoOverlayMode = false;
    lastOverlayStepIdx = -1;
    outputFrame.style.display = "none";
    outputFrame.src = "";
    const liveStage = document.getElementById("liveCameraStage");
    const liveVid = document.getElementById("liveOutputVideo");
    if (liveStage && !isCameraActive) {
        if (liveVid) {
            liveVid.pause();
            liveVid.removeAttribute("src");
            liveVid.load();
        }
        liveStage.style.display = "none";
    }
    resultPlaceholder.style.display = "block";
    resultPlaceholder.textContent = 'Chưa có khung hình nhận diện. Vui lòng chọn video và bấm "Phân Tích Video".';

    if (statusBanner) {
        statusBanner.className = "status-banner";
        statusBanner.style.backgroundColor = "#F1F5F9";
        statusBanner.style.color = "#475569";
        statusBanner.textContent = "TRẠNG THÁI: Vui lòng chọn video mẫu bên dưới hoặc tải lên video để phân tích.";
    }
    visionStatus.textContent = "-";
    audioStatus.textContent = "-";
    causeStatus.textContent = "-";

    bufferedSteps = [];
    currentPlayIdx = 0;
    isPlaybackStarted = false;
    isAutoBuffering = false;
    isPaused = true;
    if (playbackInterval) {
        clearInterval(playbackInterval);
        playbackInterval = null;
    }
    if (iconPlay && iconPause) {
        iconPlay.style.display = "block";
        iconPause.style.display = "none";
    }
    if (outPlayPauseBtn) {
        outPlayPauseBtn.title = "Tiếp tục";
    }
    if (outSeekbar) {
        outSeekbar.value = 0;
        outSeekbar.max = 100;
    }
    if (outTimeText) {
        const dur = (inputVideo && Number.isFinite(inputVideo.duration)) ? inputVideo.duration : 0;
        outTimeText.textContent = `0:00 / ${formatTime(dur)}`;
    }
}

let bufferedSteps = [];
let playbackInterval = null;
let currentPlayIdx = 0;
let isAutoBuffering = false;
// Style B: Wait for Frame 1 from Gemini (~2s) so NGUOI LON / TRE EM roles are known at 0:00,
// then MediaPipe GPU tracks every video frame smoothly at 30 FPS with zero stalling!
const INITIAL_PREBUFFER_STEPS = 1;
const BUFFER_PAUSE_AHEAD_SEC = 0.45;
const BUFFER_RESUME_AHEAD_SEC = 1.4;
let isPlaybackStarted = false;
let isPaused = false;
let isUserDraggingSeekBar = false;
let isVideoOverlayMode = false;
let videoOverlayRaf = null;
let lastOverlayStepIdx = -1;
let videoMpTracks = [];
let videoMpNextTrackId = 1;
let videoMpLastTime = -1;
let videoMpLastRenderedBoxes = [];

// Time formatting helper: m:ss (matches native video controls)
function formatTime(seconds) {
    if (!seconds || !Number.isFinite(seconds) || seconds < 0) return "0:00";
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${String(secs).padStart(2, "0")}`;
}

// Update Output Control Bar UI
function updateControlsUI(step, idx) {
    if (!step) return;
    const total = bufferedSteps.length;
    if (total > 0) {
        outSeekbar.max = Math.max(1, total - 1);
        if (!isUserDraggingSeekBar) {
            outSeekbar.value = idx;
        }
    }

    const curTime = step.current_time_sec || 0;
    let totalDuration = inputVideo.duration;
    if (!totalDuration || isNaN(totalDuration) || totalDuration === Infinity) {
        if (bufferedSteps.length > 0) {
            const lastStep = bufferedSteps[bufferedSteps.length - 1];
            totalDuration = lastStep.current_time_sec || curTime;
        } else {
            totalDuration = curTime;
        }
    }

    outTimeText.textContent = `${formatTime(curTime)} / ${formatTime(totalDuration)}`;
}

// 5. Start Streaming Analysis with Buffer Strategy
function startAnalysis() {
    if (!currentVideoPath) {
        alert("Vui lòng chọn video mẫu hoặc tải lên video trước khi phân tích.");
        return;
    }

    if (isAnalyzing) return;

    isAnalyzing = true;
    runBtn.disabled = true;
    stopBtn.disabled = false;

    // Reset buffer state
    stopVideoOverlayLoop();
    isVideoOverlayMode = false;
    lastOverlayStepIdx = -1;
    videoMpTracks = [];
    videoMpLastTime = -1;
    videoMpLastRenderedBoxes = [];
    bufferedSteps = [];
    currentPlayIdx = 0;
    isPlaybackStarted = false;
    isPaused = false;
    // Warm up MediaPipe GPU tracker in parallel while Gemini processes Frame 1
    initCameraMediaPipe();
    if (playbackInterval) {
        clearInterval(playbackInterval);
        playbackInterval = null;
    }
    if (outSeekbar) {
        outSeekbar.value = 0;
    }
    if (iconPlay && iconPause) {
        iconPlay.style.display = "block";
        iconPause.style.display = "none";
    }

    // Keep first-frame preview visible in output viewer while waiting for Batch 1 (avoids blank flicker)
    const liveStageBefore = document.getElementById("liveCameraStage");
    if (liveStageBefore) liveStageBefore.style.display = "none";
    clearCameraOverlay();
    const hasPreview = outputFrame && outputFrame.getAttribute("src") && outputFrame.style.display !== "none";
    if (hasPreview) {
        resultPlaceholder.style.display = "none";
    } else {
        resultPlaceholder.style.display = "block";
        resultPlaceholder.textContent = "Đang phân tích và phát trực tiếp từng khung hình...";
        outputFrame.style.display = "none";
        outputFrame.src = "";
    }

    // Keep input video paused until first frame arrives
    inputVideo.pause();
    inputVideo.currentTime = 0;

    statusBanner.className = "status-banner active";
    statusBanner.style.backgroundColor = "#2563EB";
    statusBanner.style.color = "#FFFFFF";
    statusBanner.innerHTML = `
        <div class="banner-title">[TRỰC TIẾP] Đang phân tích video...</div>
        <div class="banner-desc">Khung hình kết quả sẽ hiển thị ngay khi backend xử lý xong batch đầu tiên.</div>
    `;

    const streamUrl = `${API_BASE_URL}/api/analyze/stream?video_path=${encodeURIComponent(currentVideoPath)}&overlay_only=1`;
    const mediaUrl = currentUploadedObjectUrl
        ? currentUploadedObjectUrl
        : currentVideoPath.startsWith("VIDEO_TEST/")
            ? currentVideoPath
            : `${API_BASE_URL}/api/video?path=${encodeURIComponent(currentVideoPath)}`;
    if (inputVideo && !inputVideo.paused) {
        inputVideo.pause();
    }

    // Preload native output video paused at 0:00 (do NOT autoplay while hidden waiting for first SSE frame)
    const liveVid = document.getElementById("liveOutputVideo");
    if (liveVid) {
        liveVid.autoplay = false;
        liveVid.pause();
        liveVid.srcObject = null;
        liveVid.muted = false;
        liveVid.src = mediaUrl;
        liveVid.currentTime = 0;
        liveVid.load();
    }
    prepareOutputAudio(mediaUrl);
    eventSource = new EventSource(streamUrl);

    eventSource.onmessage = (event) => {
        try {
            const data = JSON.parse(event.data);

            if (data.event === "done") {
                if (eventSource) {
                    eventSource.close();
                    eventSource = null;
                }
                if (!isPlaybackStarted && bufferedSteps.length > 0) {
                    isVideoOverlayMode = Array.isArray(bufferedSteps[0].boxes) && !bufferedSteps[0].frame_b64;
                    startPlayback();
                } else if (isAutoBuffering && !isPaused) {
                    isAutoBuffering = false;
                    const lv = document.getElementById("liveOutputVideo");
                    if (lv && !lv.ended) lv.play().catch(() => {});
                }
                if (outputControls && !isVideoOverlayMode) {
                    outSeekbar.max = Math.max(1, bufferedSteps.length - 1);
                }
                return;
            }

            if (data.event === "audio_update") {
                // Backfill audio & cry diagnosis onto buffered steps that were emitted while audio was still pending
                for (const st of bufferedSteps) {
                    const wasPending = !st.audio_text || st.audio_text.includes("Đang phân tích");
                    if (wasPending || data.is_short_video) {
                        st.audio_text = data.audio_text;
                        st.cause_text = data.cause_text;
                        st.probabilities = data.probabilities || st.probabilities;
                        if (data.is_cry) {
                            st.badge = data.badge;
                            st.color = data.color;
                            st.title = data.title;
                            st.description = data.description;
                        }
                    }
                }
                if (audioStatus) audioStatus.textContent = data.audio_text;
                if (causeStatus) causeStatus.textContent = data.cause_text;
                if (data.is_cry && statusBanner) {
                    statusBanner.className = "status-banner active";
                    statusBanner.style.backgroundColor = data.color || "#DC2626";
                    statusBanner.style.color = "#FFFFFF";
                    statusBanner.innerHTML = `
                        <div class="banner-title">${data.title}</div>
                        <div class="banner-desc">${data.description}</div>
                    `;
                }
                return;
            }

            if (data.event === "step") {
                bufferedSteps.push(data);
                if (!isPlaybackStarted) {
                    isVideoOverlayMode = Array.isArray(data.boxes) && !data.frame_b64;
                    // Wait for Batch 1 (2 steps = ~2s runway) before starting playback so Batch 2 arrives in time
                    if (bufferedSteps.length >= INITIAL_PREBUFFER_STEPS) {
                        startPlayback();
                    }
                } else {
                    if (!isVideoOverlayMode) {
                        outSeekbar.max = Math.max(1, bufferedSteps.length - 1);
                    } else if (isAutoBuffering && !isPaused) {
                        const lv = document.getElementById("liveOutputVideo");
                        const latestT = data.current_time_sec || 0;
                        if (lv && latestT >= (lv.currentTime || 0) + BUFFER_RESUME_AHEAD_SEC) {
                            isAutoBuffering = false;
                            if (!lv.ended) lv.play().catch(() => {});
                        }
                    }
                }
            }
        } catch (err) {
            console.error("Error processing SSE message:", err);
        }
    };

    eventSource.onerror = (err) => {
        console.warn("SSE connection closed:", err);
        if (eventSource) {
            eventSource.close();
            eventSource = null;
        }
        if (!isPlaybackStarted && bufferedSteps.length > 0) {
            isVideoOverlayMode = Array.isArray(bufferedSteps[0].boxes) && !bufferedSteps[0].frame_b64;
            startPlayback();
        } else if (isAutoBuffering && !isPaused) {
            isAutoBuffering = false;
            const lv = document.getElementById("liveOutputVideo");
            if (lv && !lv.ended) lv.play().catch(() => {});
        }
    };
}

// 6. Playback from Buffer (60 FPS Interpolated Canvas Overlay or Base64 Fallback)
function findStepIndexForTime(timeSec) {
    if (bufferedSteps.length === 0) return -1;
    let bestIdx = 0;
    for (let i = 0; i < bufferedSteps.length; i++) {
        const t = bufferedSteps[i].current_time_sec || 0;
        if (t <= timeSec + 0.15) {
            bestIdx = i;
        } else {
            break;
        }
    }
    return bestIdx;
}

function interpolateStepBoxes(stepA, stepB, timeSec) {
    const boxesA = stepA.boxes || [];
    if (!stepB) return boxesA;
    const tA = stepA.current_time_sec || 0;
    const tB = stepB.current_time_sec || 0;
    const span = tB - tA;
    if (span <= 0.05 || span > 2.5 || timeSec <= tA) return boxesA;
    const alpha = Math.max(0, Math.min(1, (timeSec - tA) / span));
    const boxesB = stepB.boxes || [];
    if (boxesA.length === 0) return alpha > 0.65 ? boxesB : [];
    if (boxesB.length === 0) return alpha < 0.65 ? boxesA : [];

    const usedB = new Set();
    const out = [];
    for (const a of boxesA) {
        const acx = (a.x1 + a.x2) * 0.5;
        const acy = (a.y1 + a.y2) * 0.5;
        let bestIdx = -1;
        let bestDist = 0.28;
        for (let j = 0; j < boxesB.length; j++) {
            if (usedB.has(j) || boxesB[j].role !== a.role) continue;
            const b = boxesB[j];
            const dist = Math.hypot((b.x1 + b.x2) * 0.5 - acx, (b.y1 + b.y2) * 0.5 - acy);
            if (dist < bestDist) {
                bestDist = dist;
                bestIdx = j;
            }
        }
        if (bestIdx >= 0) {
            usedB.add(bestIdx);
            const b = boxesB[bestIdx];
            out.push({
                ...a,
                x1: a.x1 + (b.x1 - a.x1) * alpha,
                y1: a.y1 + (b.y1 - a.y1) * alpha,
                x2: a.x2 + (b.x2 - a.x2) * alpha,
                y2: a.y2 + (b.y2 - a.y2) * alpha,
            });
        } else if (alpha < 0.7) {
            out.push(a);
        }
    }
    if (alpha > 0.55) {
        for (let j = 0; j < boxesB.length; j++) {
            if (!usedB.has(j)) out.push(boxesB[j]);
        }
    }
    return out;
}

function renderStepMetadata(data) {
    statusBanner.className = "status-banner active";
    statusBanner.style.backgroundColor = data.color || "#059669";
    statusBanner.style.color = "#FFFFFF";
    statusBanner.innerHTML = `
        <div class="banner-title">${data.title}</div>
        <div class="banner-desc">${data.description}</div>
    `;

    visionStatus.textContent = data.vision_text;
    audioStatus.textContent = data.audio_text;
    causeStatus.textContent = data.cause_text;
}

function updateVideoMpOverlayBoxes(liveVid, geminiBoxes) {
    if (!mpObjectDetector || !liveVid || liveVid.readyState < 2 || liveVid.videoWidth <= 0) {
        return geminiBoxes;
    }

    const gBoxes = Array.isArray(geminiBoxes) ? geminiBoxes : [];
    if (liveVid.currentTime === videoMpLastTime && videoMpLastRenderedBoxes.length > 0) {
        return videoMpLastRenderedBoxes;
    }

    // If video jumped (seek/loop), reset tracks cleanly
    if (videoMpLastTime >= 0 && Math.abs(liveVid.currentTime - videoMpLastTime) > 1.2) {
        videoMpTracks = [];
    }
    videoMpLastTime = liveVid.currentTime;

    const tsMs = Math.max(mpLastTimestampMs + 1, Math.round(performance.now()));
    mpLastTimestampMs = tsMs;
    const vw = liveVid.videoWidth;
    const vh = liveVid.videoHeight;

    let dets = [];
    try {
        const result = mpObjectDetector.detectForVideo(liveVid, tsMs);
        if (result && Array.isArray(result.detections)) {
            for (const d of result.detections) {
                const bb = d.boundingBox;
                if (!bb || bb.width <= 4 || bb.height <= 4) continue;
                const score = (d.categories && d.categories[0]) ? d.categories[0].score : 0.7;
                dets.push({
                    x1: Math.max(0, Math.min(1, bb.originX / vw)),
                    y1: Math.max(0, Math.min(1, bb.originY / vh)),
                    x2: Math.max(0, Math.min(1, (bb.originX + bb.width) / vw)),
                    y2: Math.max(0, Math.min(1, (bb.originY + bb.height) / vh)),
                    score,
                });
            }
        }
    } catch (mpErr) {
        console.warn("MediaPipe video detect error:", mpErr);
        return gBoxes;
    }

    // 1. Update persistent video MediaPipe tracks (30 FPS smooth position tracking)
    const usedTracks = new Set();
    const nextTracks = [];
    for (const det of dets) {
        let bestIdx = -1;
        let bestScore = -1e9;
        for (let i = 0; i < videoMpTracks.length; i++) {
            if (usedTracks.has(i)) continue;
            const tr = videoMpTracks[i];
            const iou = computeBoxIoU(det, tr);
            const dist = boxCenterDist(det, tr);
            if (iou >= 0.15 || dist < 0.28) {
                const sc = iou * 2.0 - dist;
                if (sc > bestScore) {
                    bestScore = sc;
                    bestIdx = i;
                }
            }
        }
        if (bestIdx >= 0) {
            usedTracks.add(bestIdx);
            const tr = videoMpTracks[bestIdx];
            const alpha = 0.75;
            tr.x1 = tr.x1 + (det.x1 - tr.x1) * alpha;
            tr.y1 = tr.y1 + (det.y1 - tr.y1) * alpha;
            tr.x2 = tr.x2 + (det.x2 - tr.x2) * alpha;
            tr.y2 = tr.y2 + (det.y2 - tr.y2) * alpha;
            tr.mpConf = det.score;
            tr.misses = 0;
            nextTracks.push(tr);
        } else {
            nextTracks.push({
                id: videoMpNextTrackId++,
                x1: det.x1,
                y1: det.y1,
                x2: det.x2,
                y2: det.y2,
                role: "pending",
                conf: det.score,
                mpConf: det.score,
                misses: 0,
            });
        }
    }
    for (let i = 0; i < videoMpTracks.length; i++) {
        if (usedTracks.has(i)) continue;
        const tr = videoMpTracks[i];
        tr.misses += 1;
        if (tr.misses <= 5) nextTracks.push(tr);
    }
    videoMpTracks = nextTracks;

    // 2. Sync semantic NGUOI LON / TRE EM roles from Gemini onto MediaPipe tracks
    const usedGemini = new Set();
    for (const tr of videoMpTracks) {
        let bestG = -1;
        let bestScore = -1e9;
        for (let j = 0; j < gBoxes.length; j++) {
            if (usedGemini.has(j)) continue;
            const g = gBoxes[j];
            const iou = computeBoxIoU(tr, g);
            const dist = boxCenterDist(tr, g);
            if (iou >= 0.08 || dist < 0.36) {
                const sc = iou * 2.5 - dist;
                if (sc > bestScore) {
                    bestScore = sc;
                    bestG = j;
                }
            }
        }
        if (bestG >= 0) {
            usedGemini.add(bestG);
            tr.role = gBoxes[bestG].role;
            tr.conf = gBoxes[bestG].conf || tr.mpConf;
        }
    }

    // 3. Build final boxes: 30 FPS MediaPipe boxes + any occluded baby box only Gemini detected
    const out = videoMpTracks
        .filter((tr) => tr.role !== "pending")
        .map((tr) => ({
            role: tr.role,
            conf: tr.conf || tr.mpConf,
            x1: tr.x1,
            y1: tr.y1,
            x2: tr.x2,
            y2: tr.y2,
        }));

    for (let j = 0; j < gBoxes.length; j++) {
        if (usedGemini.has(j)) continue;
        const g = gBoxes[j];
        const covered = out.some((b) => computeBoxIoU(b, g) >= 0.15 || boxCenterDist(b, g) < 0.20);
        if (!covered) {
            out.push(g);
        }
    }

    videoMpLastRenderedBoxes = out.length > 0 ? out : gBoxes;
    return videoMpLastRenderedBoxes;
}

function runVideoOverlayTick() {
    if (!isVideoOverlayMode || isCameraActive) return;
    const liveVid = document.getElementById("liveOutputVideo");
    if (!liveVid) return;

    const curTime = liveVid.currentTime || 0;
    const dur = (Number.isFinite(liveVid.duration) && liveVid.duration > 0)
        ? liveVid.duration
        : ((inputVideo && Number.isFinite(inputVideo.duration)) ? inputVideo.duration : 0);

    const useMpHybrid = Boolean(mpObjectDetector);

    // Fallback-only adaptive auto-buffering when MediaPipe is unavailable;
    // with MediaPipe GPU 30 FPS active, video plays continuously without ever pausing for network!
    if (!useMpHybrid && eventSource && bufferedSteps.length > 0 && !isPaused) {
        const latestAnalyzedTime = bufferedSteps[bufferedSteps.length - 1].current_time_sec || 0;
        if (!isAutoBuffering && curTime > latestAnalyzedTime + BUFFER_PAUSE_AHEAD_SEC && !liveVid.ended) {
            isAutoBuffering = true;
            if (!liveVid.paused) liveVid.pause();
            statusBanner.className = "status-banner active";
            statusBanner.style.backgroundColor = "#2563EB";
            statusBanner.style.color = "#FFFFFF";
            statusBanner.innerHTML = `
                <div class="banner-title">[ĐỒNG BỘ] Đang chờ khung hình AI tiếp theo...</div>
                <div class="banner-desc">Đã phân tích tới ${formatTime(latestAnalyzedTime)} — tự động phát tiếp ngay khi batch mới về.</div>
            `;
        } else if (isAutoBuffering && latestAnalyzedTime >= curTime + BUFFER_RESUME_AHEAD_SEC) {
            isAutoBuffering = false;
            lastOverlayStepIdx = -1;
            if (!liveVid.ended) liveVid.play().catch(() => {});
        }
    }

    const idx = findStepIndexForTime(curTime);
    if (idx >= 0) {
        const step = bufferedSteps[idx];
        const nextStep = (idx + 1 < bufferedSteps.length) ? bufferedSteps[idx + 1] : null;
        const geminiBoxes = interpolateStepBoxes(step, nextStep, curTime);
        const finalBoxes = useMpHybrid
            ? updateVideoMpOverlayBoxes(liveVid, geminiBoxes)
            : geminiBoxes;
        drawCameraOverlayBoxes(finalBoxes);
        if (!isAutoBuffering && idx !== lastOverlayStepIdx) {
            lastOverlayStepIdx = idx;
            renderStepMetadata(step);
        }
    }

    if (outSeekbar && dur > 0) {
        outSeekbar.max = Math.round(dur * 10);
        if (!isUserDraggingSeekBar) {
            outSeekbar.value = Math.round(curTime * 10);
        }
    }
    if (outTimeText) {
        outTimeText.textContent = `${formatTime(curTime)} / ${formatTime(dur)}`;
    }

    if (!isPaused && !liveVid.ended) {
        videoOverlayRaf = requestAnimationFrame(runVideoOverlayTick);
    } else if (liveVid.ended) {
        pausePlayback();
    }
}

function startPlayback() {
    if (isPlaybackStarted) return;
    isPlaybackStarted = true;

    resultPlaceholder.style.display = "none";
    if (isVideoOverlayMode) {
        const liveStage = document.getElementById("liveCameraStage");
        const liveVid = document.getElementById("liveOutputVideo");
        outputFrame.style.display = "none";
        if (liveStage) liveStage.style.display = "block";
        if (liveVid) {
            liveVid.pause();
            try { liveVid.currentTime = 0; } catch (_) {}
        }
        lastOverlayStepIdx = -1;
        if (bufferedSteps.length > 0) {
            renderStepMetadata(bufferedSteps[0]);
            drawCameraOverlayBoxes(bufferedSteps[0].boxes || []);
            lastOverlayStepIdx = 0;
        }
    } else {
        outputFrame.style.display = "block";
        if (outSeekbar) {
            outSeekbar.max = Math.max(1, bufferedSteps.length - 1);
        }
    }

    resumePlayback();
}

function resumePlayback() {
    if (bufferedSteps.length === 0) return;
    isPaused = false;
    isAutoBuffering = false;
    if (playbackInterval) {
        clearInterval(playbackInterval);
        playbackInterval = null;
    }

    if (iconPlay && iconPause) {
        iconPlay.style.display = "none";
        iconPause.style.display = "block";
    }
    if (outPlayPauseBtn) {
        outPlayPauseBtn.title = "Tạm dừng";
    }
    if (resultViewer) {
        resultViewer.classList.add("playing");
    }

    if (isVideoOverlayMode) {
        const liveVid = document.getElementById("liveOutputVideo");
        if (liveVid) {
            if (liveVid.ended) {
                liveVid.currentTime = 0;
                lastOverlayStepIdx = -1;
                videoMpTracks = [];
                videoMpLastTime = -1;
                videoMpLastRenderedBoxes = [];
            }
            liveVid.play().catch(() => {});
        }
        stopVideoOverlayLoop();
        videoOverlayRaf = requestAnimationFrame(runVideoOverlayTick);
        return;
    }

    // If reached end, restart from beginning
    if (currentPlayIdx >= bufferedSteps.length) {
        currentPlayIdx = 0;
    }

    const scheduleNextFrame = () => {
        if (isPaused) return;
        if (currentPlayIdx < bufferedSteps.length) {
            const step = bufferedSteps[currentPlayIdx];
            renderStep(step);
            updateControlsUI(step, currentPlayIdx);
            syncOutputAudio(step.current_time_sec, true);

            const nextStep = bufferedSteps[currentPlayIdx + 1];
            let delayMs = 80;
            if (nextStep && typeof step.current_time_sec === "number" && typeof nextStep.current_time_sec === "number") {
                const dtMs = Math.round((nextStep.current_time_sec - step.current_time_sec) * 1000);
                if (dtMs > 0) delayMs = Math.min(1500, Math.max(25, dtMs));
            }
            currentPlayIdx++;
            playbackInterval = setTimeout(scheduleNextFrame, delayMs);
        } else {
            // Reached current buffer end: pause audio so sound stays synced with frames
            stopOutputAudio(false);
            if (!eventSource) {
                pausePlayback();
            } else {
                playbackInterval = setTimeout(scheduleNextFrame, 50);
            }
        }
    };
    scheduleNextFrame();
}

function pausePlayback() {
    isPaused = true;
    isAutoBuffering = false;
    stopOutputAudio(false);
    stopVideoOverlayLoop();
    if (isVideoOverlayMode) {
        const liveVid = document.getElementById("liveOutputVideo");
        if (liveVid && !liveVid.paused) liveVid.pause();
    }
    if (playbackInterval) {
        clearInterval(playbackInterval);
        playbackInterval = null;
    }
    if (iconPlay && iconPause) {
        iconPlay.style.display = "block";
        iconPause.style.display = "none";
    }
    if (outPlayPauseBtn) {
        outPlayPauseBtn.title = "Tiếp tục";
    }
    if (resultViewer) {
        resultViewer.classList.remove("playing");
    }
}

function renderStep(data) {
    if (data.frame_b64) {
        outputFrame.src = `data:image/jpeg;base64,${data.frame_b64}`;
    }
    renderStepMetadata(data);
}

// 7. Stop Analysis
function stopAnalysis() {
    stopOutputAudio(true);
    stopVideoOverlayLoop();
    if (isVideoOverlayMode) {
        const liveVid = document.getElementById("liveOutputVideo");
        if (liveVid && !liveVid.paused) liveVid.pause();
    }
    if (eventSource) {
        eventSource.close();
        eventSource = null;
    }
    if (playbackInterval) {
        clearInterval(playbackInterval);
        playbackInterval = null;
    }
    isAnalyzing = false;
    isPaused = true;
    runBtn.disabled = false;
    stopBtn.disabled = true;
    if (iconPlay && iconPause) {
        iconPlay.style.display = "block";
        iconPause.style.display = "none";
    }
    if (outPlayPauseBtn) {
        outPlayPauseBtn.title = "Tiếp tục";
    }
    if (resultViewer) {
        resultViewer.classList.remove("playing");
    }
}

// Control Bar & Interaction Event Listeners
outPlayPauseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (!isAnalyzing && bufferedSteps.length === 0) {
        if (!runBtn.disabled && currentVideoPath) startAnalysis();
        return;
    }
    if (isPaused) {
        resumePlayback();
    } else {
        pausePlayback();
    }
});

outputFrame.addEventListener("click", () => {
    if (!isAnalyzing && bufferedSteps.length === 0) {
        if (!runBtn.disabled && currentVideoPath) startAnalysis();
        return;
    }
    if (isPaused) {
        resumePlayback();
    } else {
        pausePlayback();
    }
});

inputVideo.addEventListener("loadedmetadata", () => {
    if (inputVideo.duration && Number.isFinite(inputVideo.duration)) {
        if (outTimeText) {
            outTimeText.textContent = `0:00 / ${formatTime(inputVideo.duration)}`;
        }
    }
});

const liveCameraStageEl = document.getElementById("liveCameraStage");
if (liveCameraStageEl) {
    liveCameraStageEl.addEventListener("click", () => {
        if (isCameraActive || !isVideoOverlayMode) return;
        if (isPaused) {
            resumePlayback();
        } else {
            pausePlayback();
        }
    });
}

const outMuteBtn = document.getElementById("outMuteBtn");
const iconVolOn = document.getElementById("iconVolOn");
const iconVolOff = document.getElementById("iconVolOff");
if (outMuteBtn) {
    outMuteBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const audioEl = getOutputAudioEl();
        const liveVid = document.getElementById("liveOutputVideo");
        const nextMuted = isVideoOverlayMode && liveVid
            ? !liveVid.muted
            : (audioEl ? !audioEl.muted : false);
        if (audioEl) audioEl.muted = nextMuted;
        if (liveVid && !isCameraActive) liveVid.muted = nextMuted;
        if (iconVolOn && iconVolOff) {
            iconVolOn.style.display = nextMuted ? "none" : "block";
            iconVolOff.style.display = nextMuted ? "block" : "none";
        }
    });
}

if (outFullscreenBtn) {
    outFullscreenBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const target = document.getElementById("outputPanel") || resultViewer;
        if (!document.fullscreenElement) {
            target.requestFullscreen().catch(() => {});
        } else {
            document.exitFullscreen().catch(() => {});
        }
    });
}

outSeekbar.addEventListener("input", () => {
    isUserDraggingSeekBar = true;
    if (isVideoOverlayMode) {
        const liveVid = document.getElementById("liveOutputVideo");
        const targetSec = parseFloat(outSeekbar.value) / 10.0;
        if (liveVid && Number.isFinite(targetSec)) {
            liveVid.currentTime = targetSec;
            const idx = findStepIndexForTime(targetSec);
            if (idx >= 0) {
                drawCameraOverlayBoxes(bufferedSteps[idx].boxes || []);
                renderStepMetadata(bufferedSteps[idx]);
                lastOverlayStepIdx = idx;
            }
            const dur = Number.isFinite(liveVid.duration) ? liveVid.duration : 0;
            if (outTimeText) outTimeText.textContent = `${formatTime(targetSec)} / ${formatTime(dur)}`;
        }
        return;
    }
    const idx = parseInt(outSeekbar.value, 10);
    if (idx >= 0 && idx < bufferedSteps.length) {
        const step = bufferedSteps[idx];
        renderStep(step);
        updateControlsUI(step, idx);
    }
});

outSeekbar.addEventListener("change", () => {
    isUserDraggingSeekBar = false;
    if (isVideoOverlayMode) {
        const liveVid = document.getElementById("liveOutputVideo");
        const targetSec = parseFloat(outSeekbar.value) / 10.0;
        if (liveVid && Number.isFinite(targetSec)) {
            liveVid.currentTime = targetSec;
        }
        return;
    }
    const idx = parseInt(outSeekbar.value, 10);
    if (idx >= 0 && idx < bufferedSteps.length) {
        currentPlayIdx = idx;
        const step = bufferedSteps[idx];
        renderStep(step);
        updateControlsUI(step, idx);
        syncOutputAudio(step.current_time_sec, !isPaused);
    }
});

// Action Button Event Bindings
if (addVideoBtn) {
    addVideoBtn.addEventListener("click", () => {
        fileInput.value = "";
        fileInput.click();
    });
}
if (cameraBtn) {
    cameraBtn.addEventListener("click", () => {
        if (isCameraActive) {
            stopCameraStream();
            statusBanner.className = "status-banner";
            statusBanner.style.backgroundColor = "#F1F5F9";
            statusBanner.style.color = "#475569";
            statusBanner.textContent = "TRẠNG THÁI: Đã tắt camera.";
        } else {
            startCamera();
        }
    });
}
if (switchCameraBtn) {
    switchCameraBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        switchCamera();
    });
}
runBtn.addEventListener("click", startAnalysis);
stopBtn.addEventListener("click", () => {
    if (isCameraActive) {
        stopCameraStream();
        statusBanner.className = "status-banner";
        statusBanner.style.backgroundColor = "#F1F5F9";
        statusBanner.style.color = "#475569";
        statusBanner.textContent = "TRẠNG THÁI: Đã dừng camera.";
    } else {
        stopAnalysis();
    }
});

async function checkBackendHealth() {
    if (!backendStatusDot) return false;
    try {
        const opts = { cache: "no-store" };
        if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
            opts.signal = AbortSignal.timeout(4000);
        }
        const resp = await fetch(`${API_BASE_URL}/health`, opts);
        if (resp.ok) {
            backendStatusDot.classList.remove("disconnected");
            backendStatusDot.classList.add("connected");
            backendStatusDot.title = `Đã kết nối backend (${API_BASE_URL})`;
            return true;
        }
    } catch (_) {}

    backendStatusDot.classList.remove("connected");
    backendStatusDot.classList.add("disconnected");
    backendStatusDot.title = `Mất kết nối backend (${API_BASE_URL}) - Bấm để kiểm tra lại`;
    return false;
}

if (backendStatusDot) {
    backendStatusDot.addEventListener("click", async () => {
        backendStatusDot.title = "Đang kiểm tra kết nối backend...";
        await syncApiBaseUrlFromGist();
        await checkBackendHealth();
    });
}

// Keep overlay boxes pixel-aligned on resize, orientation change, fullscreen, and metadata load
const liveOutputVideoEl = document.getElementById("liveOutputVideo");
if (liveOutputVideoEl) {
    liveOutputVideoEl.addEventListener("loadedmetadata", redrawOverlayOnResize);
    liveOutputVideoEl.addEventListener("resize", redrawOverlayOnResize);
}
if (typeof ResizeObserver !== "undefined" && liveCameraStageEl) {
    const overlayResizeObserver = new ResizeObserver(() => {
        requestAnimationFrame(redrawOverlayOnResize);
    });
    overlayResizeObserver.observe(liveCameraStageEl);
    if (liveOutputVideoEl) overlayResizeObserver.observe(liveOutputVideoEl);
}
window.addEventListener("resize", () => requestAnimationFrame(redrawOverlayOnResize));
window.addEventListener("orientationchange", () => {
    requestAnimationFrame(redrawOverlayOnResize);
    setTimeout(redrawOverlayOnResize, 180);
});
document.addEventListener("fullscreenchange", () => {
    requestAnimationFrame(redrawOverlayOnResize);
    setTimeout(redrawOverlayOnResize, 120);
});
document.addEventListener("webkitfullscreenchange", () => {
    requestAnimationFrame(redrawOverlayOnResize);
    setTimeout(redrawOverlayOnResize, 120);
});

// Initialize on DOM Ready
document.addEventListener("DOMContentLoaded", async () => {
    await syncApiBaseUrlFromGist();
    checkBackendHealth();
    setInterval(checkBackendHealth, 15000);
    loadExamples();
});
