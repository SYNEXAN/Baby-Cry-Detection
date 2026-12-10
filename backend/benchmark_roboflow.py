#!/usr/bin/env python3
"""
Benchmark & compare multiple Roboflow Serverless models on sampled video frames.
Saves annotated images grouped by model name, plus JSON and side-by-side HTML report.
"""

import argparse
import base64
import html
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np
from dotenv import load_dotenv

# Ensure we can import helpers from backend/cloud_vision.py
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from cloud_vision import (  # noqa: E402
    COLOR_ADULT,
    COLOR_BABY,
    DEFAULT_ADULT_LABELS,
    DEFAULT_BABY_LABELS,
    deduplicate_person_boxes,
)

COLOR_UNMAPPED = (0, 215, 255)  # Yellow-Orange for classes not mapped to adult/baby


def safe_model_dirname(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.strip().strip("/"))


def classify_label(raw_class: str, adult_labels: set, baby_labels: set) -> Optional[str]:
    norm = raw_class.strip().lower().replace("-", "_")
    if norm in baby_labels or any(tok in norm for tok in ("baby", "child", "kid", "infant", "toddler", "tre")):
        return "baby"
    if norm in adult_labels or any(tok in norm for tok in ("adult", "teacher", "parent", "nguoi")):
        return "adult"
    return None


def sample_random_frames(video_path: Path, num_frames: int, seed: int) -> List[Dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if total_frames <= 0:
        # Fallback: count frames sequentially
        frames_all = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_all.append((idx, frame))
            idx += 1
        cap.release()
        rng = random.Random(seed)
        chosen = sorted(rng.sample(frames_all, min(num_frames, len(frames_all))), key=lambda x: x[0])
        return [
            {
                "video": video_path.name,
                "video_stem": video_path.stem,
                "frame_idx": i,
                "timestamp_sec": round(i / fps, 2),
                "frame_bgr": f,
            }
            for i, f in chosen
        ]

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


def draw_boxes_detailed(
    frame_bgr: np.ndarray,
    mapped_boxes: List[Dict[str, Any]],
    unmapped_boxes: List[Dict[str, Any]],
    header_text: str,
) -> np.ndarray:
    canvas = frame_bgr.copy()

    for item in mapped_boxes:
        x1, y1, x2, y2 = item["coords"]
        role = item["role"]
        conf = item["conf"]
        raw_cls = item["raw_class"]
        label_name = "NGUOI LON" if role == "adult" else "TRE EM"
        color = COLOR_ADULT if role == "adult" else COLOR_BABY

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        tag = f"{label_name} ({raw_cls}) {int(conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
        cv2.putText(canvas, tag, (x1 + 4, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    for item in unmapped_boxes:
        x1, y1, x2, y2 = item["coords"]
        conf = item["conf"]
        raw_cls = item["raw_class"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_UNMAPPED, 2)
        tag = f"[OTHER:{raw_cls}] {int(conf * 100)}%"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), COLOR_UNMAPPED, -1)
        cv2.putText(canvas, tag, (x1 + 4, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # Top banner with model + stats
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(canvas, header_text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def infer_one(
    api_url: str,
    api_key: str,
    model_id: str,
    img_b64: str,
    h: int,
    w: int,
    conf_thresh: float,
    iou_thresh: float,
    adult_labels: set,
    baby_labels: set,
) -> Dict[str, Any]:
    url = f"{api_url}/{model_id}"
    params = {
        "api_key": api_key,
        "confidence": round(conf_thresh * 100, 1) if conf_thresh <= 1.0 else conf_thresh,
        "overlap": round(iou_thresh * 100, 1) if iou_thresh <= 1.0 else iou_thresh,
    }
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            resp = client.post(
                url,
                params=params,
                content=img_b64,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": False,
            "error": str(exc),
            "latency_ms": latency_ms,
            "mapped_boxes": [],
            "unmapped_boxes": [],
            "raw_classes": [],
        }

    mapped_boxes: List[Dict[str, Any]] = []
    unmapped_boxes: List[Dict[str, Any]] = []
    raw_classes: List[str] = []

    for pred in data.get("predictions", []):
        conf = float(pred.get("confidence", 0.0))
        if conf < conf_thresh:
            continue
        raw_cls = str(pred.get("class", ""))
        raw_classes.append(raw_cls)

        cx = float(pred.get("x", 0.0))
        cy = float(pred.get("y", 0.0))
        bw = float(pred.get("width", 0.0))
        bh = float(pred.get("height", 0.0))

        x1 = max(0, min(w - 1, int(cx - bw / 2)))
        y1 = max(0, min(h - 1, int(cy - bh / 2)))
        x2 = max(0, min(w - 1, int(cx + bw / 2)))
        y2 = max(0, min(h - 1, int(cy + bh / 2)))
        if x2 <= x1 or y2 <= y1:
            continue

        role = classify_label(raw_cls, adult_labels, baby_labels)
        box = {
            "coords": (x1, y1, x2, y2),
            "conf": conf,
            "role": role,
            "raw_class": raw_cls,
        }
        if role is None:
            unmapped_boxes.append(box)
        else:
            mapped_boxes.append(box)

    mapped_boxes = deduplicate_person_boxes(mapped_boxes, iou_thresh=iou_thresh)
    return {
        "ok": True,
        "error": None,
        "latency_ms": latency_ms,
        "mapped_boxes": mapped_boxes,
        "unmapped_boxes": unmapped_boxes,
        "raw_classes": raw_classes,
    }


def build_html_report(
    output_dir: Path,
    models: List[str],
    samples: List[Dict[str, Any]],
    results_grid: Dict[Tuple[str, int], Dict[str, Any]],
    summary_rows: List[Dict[str, Any]],
) -> Path:
    html_path = output_dir / "compare.html"
    parts: List[str] = [
        "<!DOCTYPE html><html lang='vi'><head><meta charset='utf-8'>",
        "<title>Roboflow Model Comparison</title>",
        "<style>",
        "body{font-family:system-ui,-apple-system,sans-serif;background:#111;color:#eee;margin:20px;}",
        "table{border-collapse:collapse;width:100%;margin-bottom:28px;background:#1b1b1b;}",
        "th,td{border:1px solid #333;padding:8px 10px;text-align:left;vertical-align:top;font-size:13px;}",
        "th{background:#252525;position:sticky;top:0;}",
        "img{width:100%;max-width:440px;border-radius:4px;display:block;margin-bottom:4px;}",
        ".ok{color:#7CFC00;} .err{color:#ff5555;} .meta{color:#aaa;font-size:12px;}",
        "</style></head><body>",
        "<h1>Roboflow Models Comparison</h1>",
        "<h2>Tổng quan theo Model</h2>",
        "<table><thead><tr>"
        "<th>Model ID</th><th>OK / Total</th><th>Avg Latency (ms)</th>"
        "<th>Total Adult</th><th>Total Baby</th><th>Unmapped</th>"
        "<th>Avg Conf</th><th>Frames Alone</th><th>Raw Classes</th>"
        "</tr></thead><tbody>",
    ]

    for row in summary_rows:
        parts.append(
            f"<tr>"
            f"<td><b>{html.escape(row['model_id'])}</b></td>"
            f"<td>{row['ok_frames']}/{row['total_frames']}</td>"
            f"<td>{row['avg_latency_ms']}</td>"
            f"<td>{row['total_adults']}</td>"
            f"<td>{row['total_babies']}</td>"
            f"<td>{row['total_unmapped']}</td>"
            f"<td>{row['avg_conf']}</td>"
            f"<td>{row['alone_frames']}</td>"
            f"<td>{html.escape(', '.join(row['raw_classes']) or '-')}</td>"
            f"</tr>"
        )
    parts.append("</tbody></table>")

    parts.append("<h2>So sánh từng Frame (Side-by-Side)</h2>")
    parts.append("<table><thead><tr><th>Frame</th>")
    for m in models:
        parts.append(f"<th>{html.escape(m)}</th>")
    parts.append("</tr></thead><tbody>")

    for s_idx, sample in enumerate(samples):
        parts.append(
            f"<tr><td><b>{html.escape(sample['video'])}</b><br>"
            f"frame #{sample['frame_idx']}<br>"
            f"<span class='meta'>t = {sample['timestamp_sec']}s</span></td>"
        )
        for m in models:
            res = results_grid[(m, s_idx)]
            rel_img = res["rel_image_path"]
            if res["ok"]:
                info = (
                    f"Adult: <b>{res['adult_count']}</b> | Baby: <b>{res['baby_count']}</b>"
                    f" | Unmapped: {res['unmapped_count']} | {res['latency_ms']}ms"
                )
                parts.append(
                    f"<td><a href='{html.escape(rel_img)}' target='_blank'>"
                    f"<img src='{html.escape(rel_img)}' loading='lazy'></a>"
                    f"<div class='meta'>{info}</div></td>"
                )
            else:
                parts.append(f"<td class='err'>ERROR: {html.escape(res['error'] or '')}</td>")
        parts.append("</tr>")

    parts.append("</tbody></table></body></html>")
    html_path.write_text("\n".join(parts), encoding="utf-8")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark & compare Roboflow models on random video frames.")
    parser.add_argument("--videos", nargs="+", required=True, help="Paths to input video files")
    parser.add_argument("--models", nargs="+", required=True, help="Roboflow model IDs (e.g. project/version)")
    parser.add_argument("--frames", type=int, default=10, help="Number of random frames per video (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible frame sampling")
    parser.add_argument("--conf", type=float, default=0.55, help="Confidence threshold (default: 0.55)")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU/overlap threshold (default: 0.45)")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--workers", type=int, default=6, help="Max concurrent HTTP requests (default: 6)")
    args = parser.parse_args()

    load_dotenv(SCRIPT_DIR / ".env")
    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    api_url = os.getenv("ROBOFLOW_API_URL", "https://serverless.roboflow.com").rstrip("/")
    if not api_key:
        raise SystemExit("ROBOFLOW_API_KEY not found in backend/.env")

    adult_labels = set(DEFAULT_ADULT_LABELS)
    baby_labels = set(DEFAULT_BABY_LABELS)

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample frames from all videos
    samples: List[Dict[str, Any]] = []
    for v_i, v_str in enumerate(args.videos):
        v_path = Path(v_str).resolve()
        v_samples = sample_random_frames(v_path, args.frames, seed=args.seed + v_i * 100)
        print(f"[Sampled] {v_path.name}: {len(v_samples)} frames -> {[s['frame_idx'] for s in v_samples]}")
        samples.extend(v_samples)

    # Pre-encode JPEGs once (identical payload for every model)
    encoded_samples: List[Tuple[str, int, int]] = []
    for s in samples:
        frame = s["frame_bgr"]
        h, w = frame.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            raise RuntimeError(f"Failed to JPEG-encode frame {s['frame_idx']} of {s['video']}")
        encoded_samples.append((base64.b64encode(buf.tobytes()).decode("ascii"), h, w))

    # Create model subdirectories
    model_dirs: Dict[str, Path] = {}
    for m in args.models:
        mdir = output_dir / safe_model_dirname(m)
        mdir.mkdir(parents=True, exist_ok=True)
        model_dirs[m] = mdir

    # 2. Run inference concurrently
    jobs = [(m, s_idx) for m in args.models for s_idx in range(len(samples))]
    results_grid: Dict[Tuple[str, int], Dict[str, Any]] = {}

    print(f"\nRunning {len(jobs)} inferences ({len(args.models)} models x {len(samples)} frames)...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {}
        for m, s_idx in jobs:
            img_b64, h, w = encoded_samples[s_idx]
            fut = pool.submit(
                infer_one,
                api_url,
                api_key,
                m,
                img_b64,
                h,
                w,
                args.conf,
                args.iou,
                adult_labels,
                baby_labels,
            )
            future_map[fut] = (m, s_idx)

        done_cnt = 0
        for fut in as_completed(future_map):
            m, s_idx = future_map[fut]
            res = fut.result()
            sample = samples[s_idx]

            adult_cnt = sum(1 for b in res["mapped_boxes"] if b["role"] == "adult")
            baby_cnt = sum(1 for b in res["mapped_boxes"] if b["role"] == "baby")
            unmapped_cnt = len(res["unmapped_boxes"])
            is_alone = baby_cnt > 0 and adult_cnt == 0
            confs = [b["conf"] for b in res["mapped_boxes"]]
            avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0

            header = (
                f"{m} | {sample['video_stem'][:22]} f#{sample['frame_idx']} ({sample['timestamp_sec']}s) "
                f"| Adult:{adult_cnt} Baby:{baby_cnt} Oth:{unmapped_cnt} | {res['latency_ms']}ms"
            )
            if not res["ok"]:
                header = f"{m} | ERROR: {(res['error'] or '')[:60]}"

            annotated = draw_boxes_detailed(
                sample["frame_bgr"],
                res["mapped_boxes"],
                res["unmapped_boxes"],
                header,
            )

            img_filename = f"{sample['video_stem']}_f{sample['frame_idx']:04d}.jpg"
            img_path = model_dirs[m] / img_filename
            cv2.imwrite(str(img_path), annotated)

            results_grid[(m, s_idx)] = {
                "model_id": m,
                "video": sample["video"],
                "frame_idx": sample["frame_idx"],
                "timestamp_sec": sample["timestamp_sec"],
                "ok": res["ok"],
                "error": res["error"],
                "latency_ms": res["latency_ms"],
                "adult_count": adult_cnt,
                "baby_count": baby_cnt,
                "unmapped_count": unmapped_cnt,
                "is_alone": is_alone,
                "avg_conf": avg_conf,
                "confs": confs,
                "raw_classes": res["raw_classes"],
                "rel_image_path": f"{safe_model_dirname(m)}/{img_filename}",
            }
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(jobs):
                print(f"  Progress: {done_cnt}/{len(jobs)}")

    # 3. Aggregate stats
    summary_rows: List[Dict[str, Any]] = []
    per_video_rows: List[Dict[str, Any]] = []
    video_names = list(dict.fromkeys(s["video"] for s in samples))

    for m in args.models:
        m_items = [results_grid[(m, i)] for i in range(len(samples))]
        ok_items = [r for r in m_items if r["ok"]]
        all_confs = [c for r in ok_items for c in r["confs"]]
        raw_cls_counts: Dict[str, int] = {}
        for r in ok_items:
            for c in r["raw_classes"]:
                raw_cls_counts[c] = raw_cls_counts.get(c, 0) + 1

        summary_rows.append(
            {
                "model_id": m,
                "output_dir": str(model_dirs[m]),
                "ok_frames": len(ok_items),
                "total_frames": len(m_items),
                "avg_latency_ms": round(sum(r["latency_ms"] for r in ok_items) / len(ok_items), 1) if ok_items else 0.0,
                "total_adults": sum(r["adult_count"] for r in ok_items),
                "total_babies": sum(r["baby_count"] for r in ok_items),
                "total_unmapped": sum(r["unmapped_count"] for r in ok_items),
                "frames_with_any_det": sum(1 for r in ok_items if (r["adult_count"] + r["baby_count"]) > 0),
                "alone_frames": sum(1 for r in ok_items if r["is_alone"]),
                "avg_conf": round(sum(all_confs) / len(all_confs), 3) if all_confs else 0.0,
                "raw_classes": [f"{k}({v})" for k, v in sorted(raw_cls_counts.items(), key=lambda x: -x[1])],
                "errors": list({r["error"] for r in m_items if r["error"]}),
            }
        )

        for vname in video_names:
            v_items = [r for r in m_items if r["video"] == vname]
            v_ok = [r for r in v_items if r["ok"]]
            v_confs = [c for r in v_ok for c in r["confs"]]
            per_video_rows.append(
                {
                    "video": vname,
                    "model_id": m,
                    "ok_frames": len(v_ok),
                    "total_frames": len(v_items),
                    "avg_latency_ms": round(sum(r["latency_ms"] for r in v_ok) / len(v_ok), 1) if v_ok else 0.0,
                    "total_adults": sum(r["adult_count"] for r in v_ok),
                    "total_babies": sum(r["baby_count"] for r in v_ok),
                    "total_unmapped": sum(r["unmapped_count"] for r in v_ok),
                    "frames_with_any_det": sum(1 for r in v_ok if (r["adult_count"] + r["baby_count"]) > 0),
                    "alone_frames": sum(1 for r in v_ok if r["is_alone"]),
                    "avg_conf": round(sum(v_confs) / len(v_confs), 3) if v_confs else 0.0,
                }
            )

    # Save JSON + HTML
    json_path = output_dir / "results.json"
    json_payload = {
        "config": {
            "videos": [str(Path(v).resolve()) for v in args.videos],
            "models": args.models,
            "frames_per_video": args.frames,
            "seed": args.seed,
            "conf_thresh": args.conf,
            "iou_thresh": args.iou,
        },
        "summary": summary_rows,
        "per_video": per_video_rows,
        "frames": [results_grid[(m, i)] for m in args.models for i in range(len(samples))],
    }
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path = build_html_report(output_dir, args.models, samples, results_grid, summary_rows)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary_rows, indent=2, ensure_ascii=False))
    print("\n=== PER VIDEO ===")
    print(json.dumps(per_video_rows, indent=2, ensure_ascii=False))
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved HTML: {html_path}")


if __name__ == "__main__":
    main()
