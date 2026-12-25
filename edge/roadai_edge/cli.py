"""Command line: run the road-damage model on a recorded video, a webcam or a stream."""

from __future__ import annotations

import argparse
import signal
import sys
from datetime import datetime
from pathlib import Path

from .pipeline import DEFAULT_MODEL, DEFAULT_OUT, RunConfig, StopRequested, run
from .records import CAPTURE_SOURCES


def parse_time(text: str) -> datetime:
    """ISO 8601 with a UTC offset, e.g. 2026-12-25T10:30:00+05:30 or 2026-12-25T05:00:00Z."""
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise argparse.ArgumentTypeError("--start-time needs a UTC offset, e.g. 2026-12-25T10:30:00+05:30")
    return dt


def positive(kind):
    def check(text: str):
        value = kind(text)
        if value <= 0:
            raise argparse.ArgumentTypeError("must be greater than 0")
        return value
    return check


def unit_interval(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="roadai-edge",
        description="Run the RoadAI road-damage model on a video file, webcam or stream and write ontology events.",
    )
    p.add_argument("--source", required=True, help="video file, webcam index (0) or stream URL (rtsp://...)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="ONNX model (default: the model in the Android app's assets)")
    p.add_argument("--model-card", type=Path, help="trained-model card JSON (found automatically through manifest.json when possible)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for run outputs (default: edge/runs)")
    p.add_argument("--name", help="run folder name (default: <date>_<time>_<source>)")
    p.add_argument("--fps", type=positive(float), help="process about this many frames per second (default: every frame); "
                   "use 15 to match the phone")
    p.add_argument("--conf", type=unit_interval, default=0.25, help="confidence threshold (default 0.25, the app's)")
    p.add_argument("--iou", type=unit_interval, default=0.45, help="NMS IoU threshold (default 0.45, the app's)")
    p.add_argument("--max-det", type=positive(int), default=300, help="most boxes per frame (default 300)")
    p.add_argument("--threads", type=positive(int), help="ONNX Runtime CPU threads (default: ONNX Runtime decides)")
    p.add_argument("--start-time", type=parse_time, help="wall-clock time of the video's first frame, with UTC offset; "
                   "without it, frames of a recorded video have no capture timestamp")
    p.add_argument("--capture-source", choices=CAPTURE_SOURCES,
                   help="where the footage came from (default: IMPORTED_VIDEO for files, OTHER for live sources)")
    p.add_argument("--capture-device", dest="capture_device_model", help="camera or phone model that recorded it, e.g. SM-M356B")
    p.add_argument("--annotated-video", action="store_true", help="write annotated.mp4 with the boxes drawn")
    p.add_argument("--save-frames", action="store_true", help="save an annotated JPEG of every frame with a detection")
    p.add_argument("--clean-frames", type=positive(float), metavar="SECONDS",
                   help="every SECONDS of video, save the frame without boxes plus the model's boxes as a YOLO "
                        "pre-label, in clean/ (training data; frames can show faces and number plates)")
    p.add_argument("--max-frames", type=positive(int), help="stop after this many processed frames")
    live = p.add_mutually_exclusive_group()
    live.add_argument("--live", dest="live", action="store_true", default=None,
                      help="keep only the newest frame (default for webcams and streams; on a file, replays it in real time)")
    live.add_argument("--no-live", dest="live", action="store_false", help="read every frame, even from a live source")
    p.add_argument("--quiet", action="store_true", help="no progress lines")
    return p


def print_summary(result) -> None:
    s = result.summary
    c, t, tp = s["counts"], s["timing_ms"], s["throughput"]
    skipped = ", ".join(f"{k.lower().replace('_', ' ')} {v}" for k, v in c["frames_skipped"].items() if v) or "none"
    by_type = ", ".join(f"{k} {v}" for k, v in c["detections_by_type"].items())
    print(f"\nSession {s['inspection_session']['label']}: {s['inspection_session']['final_state']} ({s['inspection_session']['reason']})")
    print(f"Source:     {s['video_stream']['source_name']}  {s['video_stream']['width_px']}x{s['video_stream']['height_px']}"
          f"  {s['video_stream']['frame_rate'] or '?'} FPS")
    print(f"Model:      {s['model_version']['artifact_name']}  {s['model_version']['precision_mode']}"
          f"  {s['model_version']['input_dimensions'][-1]} px")
    print(f"Frames:     {c['frames_read']} read, {c['frames_processed']} processed, skipped: {skipped}"
          + (f", {c['inference_runs_failed']} failed" if c["inference_runs_failed"] else ""))
    print(f"Detections: {c['detections']} in {c['frames_with_detections']} frames ({by_type})")
    if s["outputs"].get("clean_frames_dir"):
        print(f"Clean:      {c['clean_frames_saved']} frames with YOLO pre-labels in {s['outputs']['clean_frames_dir']}/ (review before training)")
    if t["model_total_ms"]["count"]:
        m = t["model_total_ms"]
        rt = f", {tp['realtime_factor']}x real time" if tp["realtime_factor"] else ""
        print(f"Speed:      model {m['p50']} ms per frame (p50), {tp['frames_per_second']} FPS overall{rt} on this computer")
    if c["frames_processed"] and s["sampling"]["capture_timestamps"].startswith("unavailable"):
        print("Note:       no --start-time, so detections carry the video offset but no capture time.")
    print(f"Output:     {result.out_dir}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = RunConfig(
        source=args.source,
        model=args.model.expanduser(),
        out_root=args.out.expanduser(),
        target_fps=args.fps,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        threads=args.threads,
        start_time=args.start_time,
        capture_source=args.capture_source,
        capture_device_model=args.capture_device_model,
        annotated_video=args.annotated_video,
        save_frames=args.save_frames,
        clean_frames_s=args.clean_frames,
        max_frames=args.max_frames,
        live=args.live,
        model_card=args.model_card.expanduser() if args.model_card else None,
        run_name=args.name,
        progress=not args.quiet,
    )
    if not cfg.model.exists():
        print(f"Model not found: {cfg.model}\nExport it first (ml/training/README.md, 'After training'):\n"
              "  ml/.venv/bin/python ml/speed_check/export_models.py --clean --sizes 416 --no-int8 \\\n"
              "      --models rdd_yolo11n=~/Downloads/roadai/export/yolo11n_best.pt", file=sys.stderr)
        return 2
    def on_sigterm(_signum, _frame):
        raise StopRequested("SIGTERM")

    # A service manager stops the agent with SIGTERM: end the session as INTERRUPTED and still write run.json.
    signal.signal(signal.SIGTERM, on_sigterm)
    try:
        result = run(cfg)
    except (OSError, RuntimeError, ValueError) as exc:  # missing file, run folder already exists, bad model
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, StopRequested):  # stopped while loading, before any frame was read
        print("Stopped before processing started.", file=sys.stderr)
        return 130
    print_summary(result)
    if result.summary["counts"]["frames_processed"] == 0:
        print("Warning: no frames were processed.", file=sys.stderr)
        return 1
    return 130 if result.final_state == "INTERRUPTED" else 0
