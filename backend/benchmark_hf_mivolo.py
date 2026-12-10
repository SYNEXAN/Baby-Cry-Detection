#!/usr/bin/env python3
"""
Benchmark & compare:
1. Custom local model: Baby-Cry-Detection/models/YOLOv11-Full-Body.pt
2. Hugging Face 2-stage model: iitolstykh/YOLO-Face-Person-Detector + Sam-Apostel/mivolo-v2-age-onnx

Runs on the exact same sampled frames (seed=42) as benchmark_roboflow.py,
saves annotated images, JSON metrics, and a side-by-side HTML comparison report.
"""

import argparse
import html
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image
from ultralytics import YOLO

COLOR_ADULT = (163, 255, 0)  # Neon Green-Cyan (BGR)
COLOR_BABY = (50, 50, 255)   # Coral-Red (BGR)
COLOR_FACE = (255, 220, 0)   # Cyan-ish outline for matched face

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sample_random_frames(video_path: Path, num_frames: int, seed: int) -> List[Dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    rng = random.Random(seed)
    k = min(num_frames, total_frames)
    chosen_indices = sorted(rng.sample(range(total_frames), k))

    samples: List[Dict[str, Any]] = []
    for fidx in chosen_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        samples.append(
            {
                "video": video_path.name,
                "video_stem": video_path.stem,
                "frame_idx": fidx,
                "timestamp_sec": round(fidx / fps, 2),
                "frame_bgr": frame,
            }
        )
    cap.release()
    return samples


def compute_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def face_in_person_score(face_box: Tuple[int, int, int, int], person_box: Tuple[int, int, int, int]) -> float:
    fx1, fy1, fx2, fy2 = face_box
    px1, py1, px2, py2 = person_box
    ix1, iy1 = max(fx1, px1), max(fy1, py1)
    ix2, iy2 = min(fx2, px2), min(fy2, py2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    face_area = max(1, (fx2 - fx1) * (fy2 - fy1))
    containment = inter / face_area
    if containment < 0.5:
        return 0.0
    # Prefer faces located in the upper half of the person box
    face_cy = 0.5 * (fy1 + fy2)
    person_h = max(1, py2 - py1)
    rel_y = (face_cy - py1) / person_h
    if rel_y > 0.65:
        return 0.0
    # Higher score for better containment and higher position near head
    return containment * (1.0 - 0.5 * max(0.0, rel_y))


def preprocess_mivolo_crop(crop_bgr: Optional[np.ndarray], target_size: int = 384) -> np.ndarray:
    if crop_bgr is None or crop_bgr.size == 0:
        arr = np.zeros((target_size, target_size, 3), dtype=np.float32)
    else:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        img.thumbnail((target_size, target_size), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
        paste_pos = ((target_size - img.width) // 2, (target_size - img.height) // 2)
        canvas.paste(img, paste_pos)
        arr = np.asarray(canvas, dtype=np.float32) / 255.0

    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))


def safe_crop(frame_bgr: np.ndarray, box: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, box[0]))
    y1 = max(0, min(h - 1, box[1]))
    x2 = max(x1 + 1, min(w, box[2]))
    y2 = max(y1 + 1, min(h, box[3]))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return frame_bgr[y1:y2, x1:x2]


class MiVOLOv2Detector:
    def __init__(self, age_thresh: float = 15.0, det_conf: float = 0.40, det_iou: float = 0.45):
        self.age_thresh = age_thresh
        self.det_conf = det_conf
        self.det_iou = det_iou

        mivolo_path = hf_hub_download("Sam-Apostel/mivolo-v2-age-onnx", "mivolo_v2_age.onnx")
        yolo_pf_path = hf_hub_download("iitolstykh/YOLO-Face-Person-Detector", "yolov8x_person_face.pt")

        self.yolo = YOLO(yolo_pf_path)
        self.session = ort.InferenceSession(mivolo_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_age(self, face_bgr: Optional[np.ndarray], body_bgr: Optional[np.ndarray]) -> float:
        face_t = preprocess_mivolo_crop(face_bgr)
        body_t = preprocess_mivolo_crop(body_bgr)
        combined = np.concatenate([face_t, body_t], axis=0)[None, ...].astype(np.float32)
        out = self.session.run(None, {self.input_name: combined})
        return float(out[0][0][0])

    def detect_frame(self, frame_bgr: np.ndarray) -> Tuple[List[Dict[str, Any]], float]:
        t0 = time.perf_counter()
        results = self.yolo.predict(
            frame_bgr, conf=self.det_conf, iou=self.det_iou, verbose=False
        )[0]

        persons: List[Dict[str, Any]] = []
        faces: List[Dict[str, Any]] = []

        if results.boxes is not None and len(results.boxes) > 0:
            xyxy = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls_id in zip(xyxy, confs, clss):
                coords = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                item = {"coords": coords, "conf": float(conf)}
                if cls_id == 0:
                    persons.append(item)
                elif cls_id == 1:
                    faces.append(item)

        # Pair faces to persons greedily by containment/head-position score
        pair_candidates: List[Tuple[float, int, int]] = []
        for fi, f in enumerate(faces):
            for pi, p in enumerate(persons):
                score = face_in_person_score(f["coords"], p["coords"])
                if score > 0:
                    pair_candidates.append((score, pi, fi))
        pair_candidates.sort(key=lambda x: x[0], reverse=True)

        person_to_face: Dict[int, int] = {}
        used_faces = set()
        for _, pi, fi in pair_candidates:
            if pi not in person_to_face and fi not in used_faces:
                person_to_face[pi] = fi
                used_faces.add(fi)

        detections: List[Dict[str, Any]] = []

        # 1. All detected persons (with or without matched face)
        for pi, p in enumerate(persons):
            body_crop = safe_crop(frame_bgr, p["coords"])
            face_box = faces[person_to_face[pi]]["coords"] if pi in person_to_face else None
            face_crop = safe_crop(frame_bgr, face_box) if face_box is not None else None
            age = self.predict_age(face_crop, body_crop)
            role = "baby" if age < self.age_thresh else "adult"
            detections.append(
                {
                    "role": role,
                    "coords": p["coords"],
                    "face_coords": face_box,
                    "conf": round(p["conf"], 3),
                    "age": round(age, 1),
                    "mode": "face+body" if face_crop is not None else "body_only",
                }
            )

        # 2. Unmatched faces (e.g. close-up shot where body box wasn't detected)
        for fi, f in enumerate(faces):
            if fi in used_faces:
                continue
            face_crop = safe_crop(frame_bgr, f["coords"])
            if face_crop is None:
                continue
            age = self.predict_age(face_crop, None)
            role = "baby" if age < self.age_thresh else "adult"
            detections.append(
                {
                    "role": role,
                    "coords": f["coords"],
                    "face_coords": f["coords"],
                    "conf": round(f["conf"], 3),
                    "age": round(age, 1),
                    "mode": "face_only",
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return detections, latency_ms


class CustomYOLODetector:
    def __init__(self, weights_path: Path, conf_thresh: float = 0.55, iou_thresh: float = 0.45):
        self.model = YOLO(str(weights_path))
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh

    def detect_frame(self, frame_bgr: np.ndarray) -> Tuple[List[Dict[str, Any]], float]:
        t0 = time.perf_counter()
        results = self.model.predict(
            frame_bgr, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False
        )[0]

        detections: List[Dict[str, Any]] = []
        if results.boxes is not None and len(results.boxes) > 0:
            xyxy = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy().astype(int)
            for box, conf, cls_id in zip(xyxy, confs, clss):
                raw_name = str(self.model.names.get(cls_id, cls_id)).lower()
                role = "adult" if "adult" in raw_name else "baby"
                detections.append(
                    {
                        "role": role,
                        "coords": (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                        "face_coords": None,
                        "conf": round(float(conf), 3),
                        "age": None,
                        "mode": raw_name,
                    }
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return detections, latency_ms


def draw_annotated(frame_bgr: np.ndarray, detections: List[Dict[str, Any]], header: str) -> np.ndarray:
    canvas = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = det["coords"]
        role = det["role"]
        conf = det["conf"]
        age = det.get("age")
        color = COLOR_ADULT if role == "adult" else COLOR_BABY
        label_name = "NGUOI LON" if role == "adult" else "TRE EM"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        if det.get("face_coords") is not None and det["face_coords"] != det["coords"]:
            fx1, fy1, fx2, fy2 = det["face_coords"]
            cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), COLOR_FACE, 1)

        if age is not None:
            tag = f"{label_name} ({age:.1f}y) {int(conf * 100)}%"
        else:
            tag = f"{label_name} {int(conf * 100)}%"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 8, ty), color, -1)
        cv2.putText(canvas, tag, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 32), (18, 22, 30), -1)
    cv2.putText(canvas, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def build_html_report(
    out_dir: Path,
    model_names: List[str],
    summary: List[Dict[str, Any]],
    per_video: List[Dict[str, Any]],
    frames_meta: List[Dict[str, Any]],
    results_map: Dict[Tuple[str, str, int], Dict[str, Any]],
) -> Path:
    rows_summary = []
    for s in summary:
        rows_summary.append(
            f"<tr>"
            f"<td><b>{html.escape(s['model'])}</b></td>"
            f"<td>{s['avg_latency_ms']:.1f} ms</td>"
            f"<td>{s['total_adults']}</td>"
            f"<td>{s['total_babies']}</td>"
            f"<td>{s['frames_with_any_det']}/{s['total_frames']}</td>"
            f"<td>{s['alone_frames']}</td>"
            f"<td>{s['avg_conf']:.3f}</td>"
            f"</tr>"
        )

    rows_pv = []
    for pv in per_video:
        rows_pv.append(
            f"<tr>"
            f"<td>{html.escape(pv['video'])}</td>"
            f"<td><b>{html.escape(pv['model'])}</b></td>"
            f"<td>{pv['avg_latency_ms']:.1f} ms</td>"
            f"<td>{pv['total_adults']}</td>"
            f"<td>{pv['total_babies']}</td>"
            f"<td>{pv['alone_frames']}/{pv['total_frames']}</td>"
            f"</tr>"
        )

    frame_sections = []
    for fm in frames_meta:
        vname = fm["video"]
        fidx = fm["frame_idx"]
        ts = fm["timestamp_sec"]
        cards = []
        for m in model_names:
            rec = results_map[(m, vname, fidx)]
            rel_img = Path(rec["image_path"]).relative_to(out_dir).as_posix()
            ages = [f"{'NL' if d['role']=='adult' else 'TE'}:{d['age']}y" for d in rec["detections"] if d.get("age") is not None]
            age_str = f" | Ages: {', '.join(ages)}" if ages else ""
            cards.append(
                f"<div class='card'>"
                f"<div class='card-title'>{html.escape(m)}</div>"
                f"<div class='card-meta'>Adult: <b>{rec['adults']}</b> | Baby: <b>{rec['babies']}</b> | {rec['latency_ms']:.0f}ms{html.escape(age_str)}</div>"
                f"<a href='{html.escape(rel_img)}' target='_blank'><img src='{html.escape(rel_img)}' loading='lazy'/></a>"
                f"</div>"
            )
        frame_sections.append(
            f"<div class='frame-block'>"
            f"<h3>{html.escape(vname)} — Frame #{fidx} ({ts:.2f}s)</h3>"
            f"<div class='grid'>{''.join(cards)}</div>"
            f"</div>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>BabeCry Benchmark: Custom YOLOv11 vs Hugging Face MiVOLO v2</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
  h1, h2, h3 {{ color: #f8fafc; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0 28px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 10px 14px; border-bottom: 1px solid #334155; text-align: left; font-size: 14px; }}
  th {{ background: #334155; color: #f8fafc; }}
  .frame-block {{ margin-bottom: 32px; background: #1e293b; padding: 16px; border-radius: 10px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }}
  .card {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; }}
  .card-title {{ font-weight: 700; color: #38bdf8; margin-bottom: 4px; }}
  .card-meta {{ font-size: 13px; color: #cbd5e1; margin-bottom: 8px; }}
  .card img {{ width: 100%; border-radius: 6px; display: block; }}
</style>
</head>
<body>
<h1>So Sánh Model: Custom YOLOv11-Full-Body vs Hugging Face MiVOLO v2</h1>
<h2>1. Tổng hợp toàn bộ (20 frames)</h2>
<table>
  <tr><th>Model</th><th>Avg Latency (CPU)</th><th>Total Adult</th><th>Total Baby</th><th>Frames Detected</th><th>Alone Frames</th><th>Avg Conf</th></tr>
  {''.join(rows_summary)}
</table>
<h2>2. Chi tiết theo từng Video</h2>
<table>
  <tr><th>Video</th><th>Model</th><th>Avg Latency</th><th>Adults</th><th>Babies</th><th>Alone Frames</th></tr>
  {''.join(rows_pv)}
</table>
<h2>3. So sánh trực quan từng Frame</h2>
{''.join(frame_sections)}
</body>
</html>
"""
    report_path = out_dir / "compare_hf.html"
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--videos",
        nargs="+",
        default=[
            "/home/luan/Code/BabeCry/frontend/VIDEO_TEST/280167556-female-teacher-checking-kids-d.mp4",
            "/home/luan/Code/BabeCry/frontend/VIDEO_TEST/fromYout10s.mp4",
        ],
    )
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--age-thresh", type=float, default=15.0)
    parser.add_argument("--output-dir", default="/home/luan/Code/BabeCry/output")
    parser.add_argument(
        "--custom-weights",
        default="/home/luan/Code/BabeCry/Baby-Cry-Detection/models/YOLOv11-Full-Body.pt",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sample identical frames as benchmark_roboflow.py
    all_samples: List[Dict[str, Any]] = []
    for vp in args.videos:
        samples = sample_random_frames(Path(vp), args.frames, args.seed)
        all_samples.extend(samples)
        print(f"Sampled {len(samples)} frames from {Path(vp).name}: {[s['frame_idx'] for s in samples]}")

    detectors = [
        ("custom_yolov11_full_body", CustomYOLODetector(Path(args.custom_weights), conf_thresh=0.55, iou_thresh=0.45)),
        ("hf_mivolo_v2", MiVOLOv2Detector(age_thresh=args.age_thresh, det_conf=0.40, det_iou=0.45)),
    ]

    all_records: List[Dict[str, Any]] = []
    results_map: Dict[Tuple[str, str, int], Dict[str, Any]] = {}

    for model_name, detector in detectors:
        model_dir = out_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Running {model_name} on {len(all_samples)} frames ===")

        for idx, s in enumerate(all_samples, 1):
            dets, latency_ms = detector.detect_frame(s["frame_bgr"])
            adults = sum(1 for d in dets if d["role"] == "adult")
            babies = sum(1 for d in dets if d["role"] == "baby")
            alone = babies > 0 and adults == 0

            header = f"{model_name} | {s['video']} f{s['frame_idx']} | Adult:{adults} Baby:{babies} | {latency_ms:.0f}ms"
            annotated = draw_annotated(s["frame_bgr"], dets, header)
            img_path = model_dir / f"{s['video_stem']}_f{s['frame_idx']:04d}.jpg"
            cv2.imwrite(str(img_path), annotated)

            rec = {
                "model": model_name,
                "video": s["video"],
                "frame_idx": s["frame_idx"],
                "timestamp_sec": s["timestamp_sec"],
                "latency_ms": latency_ms,
                "adults": adults,
                "babies": babies,
                "alone": alone,
                "detections": dets,
                "image_path": str(img_path),
            }
            all_records.append(rec)
            results_map[(model_name, s["video"], s["frame_idx"])] = rec
            print(f"  [{idx:02d}/{len(all_samples)}] {s['video']} f{s['frame_idx']:04d}: Adult={adults}, Baby={babies}, {latency_ms:.0f}ms")

    # Aggregate summary
    model_names = [m for m, _ in detectors]
    summary = []
    per_video = []
    video_names = [Path(vp).name for vp in args.videos]

    for m in model_names:
        recs = [r for r in all_records if r["model"] == m]
        all_confs = [d["conf"] for r in recs for d in r["detections"]]
        summary.append(
            {
                "model": m,
                "total_frames": len(recs),
                "avg_latency_ms": round(sum(r["latency_ms"] for r in recs) / max(1, len(recs)), 1),
                "total_adults": sum(r["adults"] for r in recs),
                "total_babies": sum(r["babies"] for r in recs),
                "frames_with_any_det": sum(1 for r in recs if r["adults"] + r["babies"] > 0),
                "alone_frames": sum(1 for r in recs if r["alone"]),
                "avg_conf": round(sum(all_confs) / max(1, len(all_confs)), 3),
            }
        )
        for vn in video_names:
            vrecs = [r for r in recs if r["video"] == vn]
            per_video.append(
                {
                    "video": vn,
                    "model": m,
                    "total_frames": len(vrecs),
                    "avg_latency_ms": round(sum(r["latency_ms"] for r in vrecs) / max(1, len(vrecs)), 1),
                    "total_adults": sum(r["adults"] for r in vrecs),
                    "total_babies": sum(r["babies"] for r in vrecs),
                    "alone_frames": sum(1 for r in vrecs if r["alone"]),
                }
            )

    out_json = out_dir / "results_hf.json"
    out_json.write_text(
        json.dumps(
            {
                "config": {
                    "videos": args.videos,
                    "frames_per_video": args.frames,
                    "seed": args.seed,
                    "age_thresh": args.age_thresh,
                },
                "summary": summary,
                "per_video": per_video,
                "frames": all_records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    frames_meta = [
        {"video": s["video"], "frame_idx": s["frame_idx"], "timestamp_sec": s["timestamp_sec"]}
        for s in all_samples
    ]
    report_path = build_html_report(out_dir, model_names, summary, per_video, frames_meta, results_map)

    print("\n=== SUMMARY ===")
    for s in summary:
        print(s)
    print("\n=== PER VIDEO ===")
    for pv in per_video:
        print(pv)
    print(f"\nSaved JSON: {out_json}")
    print(f"Saved HTML: {report_path}")


if __name__ == "__main__":
    main()
