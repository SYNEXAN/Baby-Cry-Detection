#!/usr/bin/env python3
"""
Benchmark Gemini Vision models (e.g. gemini-3.5-flash, gemini-3.5-flash-lite)
on the exact same 20 sampled frames as benchmark_hf_mivolo.py, save annotated
images under output/<model_name>/, and build a combined HTML comparison report
alongside custom_yolov11_full_body and hf_mivolo_v2.
"""

import argparse
import html
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
load_dotenv(SCRIPT_DIR / ".env")

from cloud_vision import CloudVisionDetector  # noqa: E402


def sample_random_frames(video_path: Path, num_frames: int, seed: int) -> List[Dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    rng = random.Random(seed)
    chosen_indices = sorted(rng.sample(range(total_frames), min(num_frames, total_frames)))
    samples = []
    for fidx in chosen_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if ok and frame is not None:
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


def resize_max_side(frame_bgr, max_side: int):
    h, w = frame_bgr.shape[:2]
    if max(h, w) <= max_side:
        return frame_bgr
    scale = max_side / float(max(h, w))
    return cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def draw_header(img, text: str):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (18, 22, 30), -1)
    cv2.putText(out, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def run_one(model_name: str, sample: Dict[str, Any], max_side: int, conf_thresh: float, out_dir: Path) -> Dict[str, Any]:
    os.environ["VISION_PROVIDER"] = "gemini"
    os.environ["GEMINI_MODELS"] = model_name
    det = CloudVisionDetector()
    det.gemini_models = [model_name]

    frame = sample["frame_bgr"]
    inp = resize_max_side(frame, max_side) if max_side > 0 else frame

    t0 = time.perf_counter()
    annotated_small, info = det.detect_frame(inp, conf_thresh=conf_thresh)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    header = f"{model_name} | {sample['video']} f{sample['frame_idx']} | Adult:{info['adult_count']} Baby:{info['baby_count']} | {latency_ms:.0f}ms"
    annotated = draw_header(annotated_small, header)

    model_dir = out_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    img_path = model_dir / f"{sample['video_stem']}_f{sample['frame_idx']:04d}.jpg"
    cv2.imwrite(str(img_path), annotated)

    return {
        "model": model_name,
        "video": sample["video"],
        "frame_idx": sample["frame_idx"],
        "timestamp_sec": sample["timestamp_sec"],
        "latency_ms": latency_ms,
        "adults": info["adult_count"],
        "babies": info["baby_count"],
        "alone": info["is_alone"],
        "detections": info["boxes"],
        "image_path": str(img_path),
    }


def build_combined_html(out_dir: Path, gemini_records: List[Dict[str, Any]], gemini_models: List[str], samples: List[Dict[str, Any]]) -> Path:
    all_records = list(gemini_records)
    model_order: List[str] = []

    hf_json = out_dir / "results_hf.json"
    if hf_json.exists():
        hf_data = json.loads(hf_json.read_text(encoding="utf-8"))
        for r in hf_data.get("frames", []):
            all_records.append(r)
            if r["model"] not in model_order:
                model_order.append(r["model"])

    for m in gemini_models:
        if m not in model_order:
            model_order.append(m)

    rec_map: Dict[Tuple[str, str, int], Dict[str, Any]] = {
        (r["model"], r["video"], r["frame_idx"]): r for r in all_records
    }

    videos = list(dict.fromkeys(s["video"] for s in samples))

    rows_summary = []
    rows_pv = []
    for m in model_order:
        recs = [r for r in all_records if r["model"] == m]
        if not recs:
            continue
        avg_lat = sum(r["latency_ms"] for r in recs) / len(recs)
        tot_a = sum(r["adults"] for r in recs)
        tot_b = sum(r["babies"] for r in recs)
        alone = sum(1 for r in recs if r["alone"])
        rows_summary.append(
            f"<tr><td><b>{html.escape(m)}</b></td><td>{avg_lat:.0f} ms</td>"
            f"<td>{tot_a}</td><td>{tot_b}</td><td>{alone}/{len(recs)}</td></tr>"
        )
        for v in videos:
            vr = [r for r in recs if r["video"] == v]
            if not vr:
                continue
            rows_pv.append(
                f"<tr><td>{html.escape(v)}</td><td><b>{html.escape(m)}</b></td>"
                f"<td>{sum(r['latency_ms'] for r in vr)/len(vr):.0f} ms</td>"
                f"<td>{sum(r['adults'] for r in vr)}</td>"
                f"<td>{sum(r['babies'] for r in vr)}</td>"
                f"<td>{sum(1 for r in vr if r['alone'])}/{len(vr)}</td></tr>"
            )

    sections = []
    for s in samples:
        cards = []
        for m in model_order:
            rec = rec_map.get((m, s["video"], s["frame_idx"]))
            if not rec:
                continue
            rel_img = Path(rec["image_path"]).relative_to(out_dir).as_posix()
            cards.append(
                f"<div class='card'>"
                f"<div class='card-title'>{html.escape(m)}</div>"
                f"<div class='card-meta'>Adult: <b>{rec['adults']}</b> | Baby: <b>{rec['babies']}</b> | {rec['latency_ms']:.0f}ms</div>"
                f"<a href='{html.escape(rel_img)}' target='_blank'><img src='{html.escape(rel_img)}' loading='lazy'/></a>"
                f"</div>"
            )
        sections.append(
            f"<div class='frame-block'>"
            f"<h3>{html.escape(s['video'])} — Frame #{s['frame_idx']} ({s['timestamp_sec']:.2f}s)</h3>"
            f"<div class='grid'>{''.join(cards)}</div></div>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>BabeCry Benchmark: Custom YOLO vs MiVOLO v2 vs Gemini Vision</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
  h1, h2, h3 {{ color: #f8fafc; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0 28px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 10px 14px; border-bottom: 1px solid #334155; text-align: left; font-size: 14px; }}
  th {{ background: #334155; color: #f8fafc; }}
  .frame-block {{ margin-bottom: 32px; background: #1e293b; padding: 16px; border-radius: 10px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }}
  .card {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; }}
  .card-title {{ font-weight: 700; color: #38bdf8; margin-bottom: 4px; }}
  .card-meta {{ font-size: 13px; color: #cbd5e1; margin-bottom: 8px; }}
  .card img {{ width: 100%; border-radius: 6px; display: block; }}
</style>
</head>
<body>
<h1>So Sánh 4 Model: Custom YOLOv11 vs MiVOLO v2 vs Gemini Vision</h1>
<h2>1. Tổng hợp (20 frames)</h2>
<table>
  <tr><th>Model</th><th>Avg Latency</th><th>Total Adult</th><th>Total Baby</th><th>Alone Frames</th></tr>
  {''.join(rows_summary)}
</table>
<h2>2. Chi tiết theo từng Video</h2>
<table>
  <tr><th>Video</th><th>Model</th><th>Avg Latency</th><th>Adults</th><th>Babies</th><th>Alone Frames</th></tr>
  {''.join(rows_pv)}
</table>
<h2>3. So sánh trực quan từng Frame</h2>
{''.join(sections)}
</body>
</html>
"""
    path = out_dir / "compare_all.html"
    path.write_text(doc, encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gemini-3.5-flash", "gemini-3.5-flash-lite"])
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
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.55)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="/home/luan/Code/BabeCry/output")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples: List[Dict[str, Any]] = []
    for vp in args.videos:
        samples.extend(sample_random_frames(Path(vp), args.frames, args.seed))

    records: List[Dict[str, Any]] = []
    for model_name in args.models:
        print(f"\n=== Running {model_name} on {len(samples)} frames (max_side={args.max_side}) ===")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_one, model_name, s, args.max_side, args.conf, out_dir) for s in samples]
            for fut in as_completed(futs):
                r = fut.result()
                records.append(r)
                print(f"  {r['video']} f{r['frame_idx']:04d}: Adult={r['adults']}, Baby={r['babies']}, {r['latency_ms']:.0f}ms")

    records.sort(key=lambda x: (x["model"], x["video"], x["frame_idx"]))
    out_json = out_dir / "results_gemini.json"
    out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    html_path = build_combined_html(out_dir, records, args.models, samples)

    print("\n=== SUMMARY ===")
    for m in args.models:
        mr = [r for r in records if r["model"] == m]
        for v in dict.fromkeys(s["video"] for s in samples):
            vr = [r for r in mr if r["video"] == v]
            print(
                f"  {m:22s} | {v[:30]:30s} | Avg {sum(r['latency_ms'] for r in vr)/len(vr):5.0f}ms | "
                f"Adult={sum(r['adults'] for r in vr):2d} Baby={sum(r['babies'] for r in vr):2d} Alone={sum(1 for r in vr if r['alone'])}"
            )
    print(f"\nSaved JSON: {out_json}")
    print(f"Saved HTML: {html_path}")


if __name__ == "__main__":
    main()
