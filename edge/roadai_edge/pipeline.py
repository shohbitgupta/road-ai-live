"""The processing loop: frames in, ontology records out, with timing for every stage."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import __version__
from .detector import Detector, sha256_file
from .output import RunWriter, annotate
from .records import (
    CAPTURE_SOURCES,
    Labeler,
    check_taxonomy,
    check_transition,
    configuration_record,
    detection_record,
    envelope,
    frame_record,
    inference_run_record,
    iso_utc,
    model_version_record,
    new_id,
    session_label,
    stable_id,
    utc_now,
)
from .sources import FrameSampler, VideoSource

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO_ROOT / "mobile/benchmark/app/src/main/assets/models/rdd_yolo11n_416_fp32.onnx"
DEFAULT_OUT = REPO_ROOT / "edge/runs"
ACTOR = f"roadai-edge/{__version__}"


class StopRequested(Exception):
    """Raised by a signal handler (cli.py turns SIGTERM into this) to end the session cleanly."""


@dataclass
class RunConfig:
    source: str
    model: Path = DEFAULT_MODEL
    out_root: Path = DEFAULT_OUT
    target_fps: float | None = None  # None: every frame
    conf: float = 0.25  # the app's operating point
    iou: float = 0.45
    max_det: int = 300
    threads: int | None = None
    start_time: datetime | None = None  # wall-clock time of the first frame of a recorded video
    capture_source: str | None = None
    capture_device_model: str | None = None
    annotated_video: bool = False
    save_frames: bool = False
    clean_frames_s: float | None = None  # save an unaltered frame + YOLO pre-label every this many seconds of video
    max_frames: int | None = None  # stop after this many processed frames
    live: bool | None = None
    model_card: Path | None = None
    run_name: str | None = None
    progress: bool = True


@dataclass
class RunResult:
    out_dir: Path
    summary: dict
    final_state: str


# --------------------------------------------------------------------------- helpers
def processing_device(threads: int | None) -> dict:
    """The computer running the agent. The id is a hash of the network card address: stable, but no hostname."""
    return {
        "device_id": stable_id("device", str(uuid.getnode())),
        "device_type": "COMPUTER",
        "platform": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "intra_op_threads": threads,
    }


def git_revision() -> dict:
    try:
        rev = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        if rev.returncode == 0:
            return {"commit": rev.stdout.strip(), "uncommitted_changes": bool(dirty.stdout.strip())}
    except (OSError, subprocess.SubprocessError):
        pass
    return {"commit": None, "uncommitted_changes": None}


def stage_stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    a = np.asarray(values)
    return {
        "count": len(a),
        "mean": round(float(a.mean()), 2),
        "p50": round(float(np.percentile(a, 50)), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
        "p99": round(float(np.percentile(a, 99)), 2),
        "max": round(float(a.max()), 2),
    }


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")[:40] or "source"


class Session:
    """InspectionSession lifecycle (ontology 7.3): every change is an event with actor, time and reason."""

    def __init__(self, writer: RunWriter, session_id: str) -> None:
        self.writer, self.session_id, self.state = writer, session_id, None
        self.history: list[dict] = []

    def move(self, new: str, reason: str) -> None:
        check_transition(self.state, new)
        change = {"previous_state": self.state, "new_state": new, "actor": ACTOR, "reason": reason, "changed_at": utc_now()}
        self.writer.write(envelope("session_state_change", self.session_id, change))
        self.history.append(change)
        self.state = new


# --------------------------------------------------------------------------- main loop
def run(cfg: RunConfig) -> RunResult:
    started = datetime.now(timezone.utc)
    session_id = new_id()
    labels = Labeler()

    detector = Detector(cfg.model, cfg.conf, cfg.iou, cfg.max_det, cfg.threads, cfg.model_card)
    info = detector.info
    check_taxonomy(info.class_names)
    source = VideoSource(cfg.source, cfg.live)
    capture_source = cfg.capture_source or ("IMPORTED_VIDEO" if source.kind == "FILE" else "OTHER")
    if capture_source not in CAPTURE_SOURCES:
        raise ValueError(f"capture source must be one of {CAPTURE_SOURCES}")
    really_live = source.kind != "FILE"

    name = cfg.run_name or f"{started.astimezone():%Y%m%d_%H%M%S}_{slug(Path(source.name).stem)}"
    video_fps = cfg.target_fps or source.fps or 10.0
    writer = RunWriter(cfg.out_root / name, cfg.annotated_video, cfg.save_frames, video_fps,
                       clean_frames=bool(cfg.clean_frames_s), class_names=info.class_names)
    session = Session(writer, session_id)
    device = processing_device(cfg.threads)
    model_version = model_version_record(info)
    configuration = configuration_record(detector.configuration())
    mv_id, cfg_id = model_version["model_version_id"], configuration["inference_configuration_id"]
    stream_id = new_id()
    stream = {"video_stream_id": stream_id, **source.describe()}
    if source.kind == "FILE":
        stream["source_checksum_sha256"] = sha256_file(source.path)

    inspection = {
        "inspection_session_id": session_id,
        "label": session_label(started),
        "capture_source": capture_source,
        "capture_device_model": cfg.capture_device_model,
        "processing_device": device,
        "operator_id": None,
        "vehicle_id": None,
        "started_at": iso_utc(started),
        # What this run keeps besides events (BR-20). The source video is never copied.
        "evidence_policy": {
            "annotated_snapshots": cfg.save_frames,
            "annotated_video": cfg.annotated_video,
            "raw_frames": bool(cfg.clean_frames_s),
            "raw_frame_interval_ms": round(cfg.clean_frames_s * 1000) if cfg.clean_frames_s else None,
            "source_video": False,
        },
    }
    writer.write(envelope("inspection_session", session_id, inspection))
    session.move("CREATED", "edge agent started")
    writer.write(envelope("model_version", session_id, model_version))
    writer.write(envelope("inference_configuration", session_id, configuration))
    writer.write(envelope("video_stream", session_id, stream))
    session.move("READY", "model loaded and video source opened")

    sampler = FrameSampler(cfg.target_fps)
    skipped = {"FRAME_SAMPLING": 0, "OVERLOAD": 0, "INVALID_IMAGE": 0}
    timings: dict[str, list[float]] = {"preprocess_ms": [], "inference_ms": [], "postprocess_ms": [], "model_total_ms": []}
    by_type = {c: 0 for c in info.class_names}
    frames_read = processed = failed = frames_with_dets = dropped_boxes = clean_saved = 0
    clean_every_ms = cfg.clean_frames_s * 1000 if cfg.clean_frames_s else None
    next_clean_ms = None
    first_ms = last_ms = None
    final_state, reason = "COMPLETED", "end of video"
    t_start = last_print = time.perf_counter()

    session.move("ACTIVE", "processing frames")
    try:
        for frame in source.frames():
            frames_read += 1
            if frame.image is None:
                skipped["INVALID_IMAGE"] += 1
                continue
            if not sampler.keep(frame.media_offset_ms):
                skipped["FRAME_SAMPLING"] += 1
                continue

            if cfg.start_time is not None:
                capture_ts, ts_source = cfg.start_time + timedelta(milliseconds=frame.media_offset_ms), "START_TIME_PLUS_MEDIA_OFFSET"
            elif really_live:
                capture_ts, ts_source = frame.received_at, "RECEIVE_CLOCK"
            else:
                capture_ts, ts_source = None, "UNAVAILABLE"
            frame_id, frame_label = new_id(), labels.next("FRM")
            writer.write(envelope("video_frame", session_id, frame_record(frame_id, frame_label, stream_id, frame, capture_ts, ts_source)))

            run_id, run_label = new_id(), labels.next("INF")
            run_args = dict(
                run_id=run_id, label=run_label, frame_id=frame_id, model_version_id=mv_id, configuration_id=cfg_id,
                device_id=device["device_id"], precision=info.precision, input_size=info.input_size,
            )
            run_started = datetime.now(timezone.utc)
            try:
                dets = detector.detect(frame.image)
            except Exception as exc:  # one bad frame must not end the session
                failed += 1
                writer.write(envelope("model_inference_run", session_id, inference_run_record(
                    **run_args, started=run_started, completed=datetime.now(timezone.utc), status="FAILED",
                    error_code=type(exc).__name__)))
                continue
            run_done = datetime.now(timezone.utc)
            stage = {"preprocess_ms": dets.preprocess_ms, "inference_ms": dets.inference_ms, "postprocess_ms": dets.postprocess_ms}
            for k, v in stage.items():
                timings[k].append(v)
            timings["model_total_ms"].append(sum(stage.values()))
            writer.write(envelope("model_inference_run", session_id, inference_run_record(
                **run_args, started=run_started, completed=run_done, status="SUCCEEDED",
                timings={k: round(v, 3) for k, v in stage.items()}, detections=len(dets.scores))))

            h, w = frame.image.shape[:2]
            for box, score, cls in zip(dets.boxes, dets.scores, dets.classes):
                det = detection_record(
                    labels.next("DET"), run_id, frame_id, mv_id, cfg_id, info.class_names, box, score, cls,
                    w, h, frame.sequence, frame.media_offset_ms, capture_ts, run_done)
                writer.write(envelope("detection_observation", session_id, det))
                by_type[det["predicted_damage_type"]] += 1
            dropped_boxes += dets.dropped_degenerate
            if len(dets.scores):
                frames_with_dets += 1

            if writer.wants_images:
                caption = f"{frame_label}  t={frame.media_offset_ms / 1000:.2f}s"
                drawn = annotate(frame.image, dets.boxes, dets.scores, dets.classes, info.class_names, caption)
                writer.add_video_frame(drawn)
                if len(dets.scores):
                    evidence = writer.save_frame(frame_label, drawn)
                    if evidence:
                        writer.write(envelope("evidence_asset", session_id, {**evidence, "label": labels.next("EVD"), "derived_from_frame_id": frame_id}))

            # Clean frame on a fixed video-time grid, with or without detections (empty roads are training data too)
            if clean_every_ms and (next_clean_ms is None or frame.media_offset_ms >= next_clean_ms - 1.0):
                evidence = writer.save_clean_frame(frame_label, frame.image, dets.boxes, dets.classes)
                writer.write(envelope("evidence_asset", session_id, {
                    **evidence, "label": labels.next("EVD"), "frame_id": frame_id,
                    "pre_label": {**evidence["pre_label"], "source_model_version_id": mv_id, "min_confidence": cfg.conf}}))
                clean_saved += 1
                behind = next_clean_ms is None or frame.media_offset_ms - next_clean_ms > clean_every_ms
                next_clean_ms = (frame.media_offset_ms if behind else next_clean_ms) + clean_every_ms

            processed += 1
            first_ms = frame.media_offset_ms if first_ms is None else first_ms
            last_ms = frame.media_offset_ms
            now = time.perf_counter()
            if cfg.progress and now - last_print >= 2.0:
                last_print = now
                total = f"/{source.frame_count}" if source.frame_count else ""
                print(f"  frame {frames_read}{total}  processed {processed}  detections {sum(by_type.values())}  "
                      f"{processed / (now - t_start):.1f} FPS", file=sys.stderr, flush=True)
            if cfg.max_frames and processed >= cfg.max_frames:
                reason = f"stopped after {cfg.max_frames} processed frames (--max-frames)"
                break
    except KeyboardInterrupt:
        final_state, reason = "INTERRUPTED", "stopped by the user (Ctrl+C)"
    except StopRequested as exc:
        final_state, reason = "INTERRUPTED", f"stopped by {exc}"
    except Exception as exc:
        final_state, reason = "INTERRUPTED", f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = time.perf_counter() - t_start
        skipped["OVERLOAD"] = source.dropped
        source.close()
        video_evidence = writer.close_video()
        if video_evidence:
            writer.write(envelope("evidence_asset", session_id, {**video_evidence, "label": labels.next("EVD"), "derived_from_video_stream_id": stream_id}))
        session.move(final_state, reason)
        media_s = (last_ms - first_ms) / 1000 if processed > 1 else None
        summary = {
            "schema": "roadai.edge.run.v1",
            "agent": {"name": "roadai-edge", "version": __version__, **git_revision()},
            "inspection_session": {**inspection, "ended_at": utc_now(), "final_state": final_state, "reason": reason,
                                   "state_history": session.history},
            "video_stream": stream,
            "model_version": model_version,
            "inference_configuration": configuration,
            "sampling": {"target_fps": cfg.target_fps, "live": source.live,
                         "timestamp_fallbacks": source.timestamp_fallbacks,
                         "capture_timestamps": "from --start-time" if cfg.start_time else
                         ("receive clock" if really_live else "unavailable: pass --start-time to set them")},
            "counts": {
                "frames_read": frames_read,
                "frames_processed": processed,
                "frames_skipped": skipped,
                "inference_runs_failed": failed,
                "frames_with_detections": frames_with_dets,
                "detections": sum(by_type.values()),
                "detections_by_type": by_type,
                "boxes_dropped_under_1px": dropped_boxes,
                "clean_frames_saved": clean_saved,
                "events_written": dict(writer.event_counts),
            },
            "timing_ms": {k: stage_stats(v) for k, v in timings.items()},
            "throughput": {
                "wall_seconds": round(elapsed, 2),
                "frames_per_second": round(processed / elapsed, 2) if elapsed > 0 else None,
                "media_seconds_processed": round(media_s, 2) if media_s else None,
                "realtime_factor": round(media_s / elapsed, 2) if media_s and elapsed > 0 else None,
                "note": "Speed of this computer. Phone speed comes from the benchmark app (mobile/benchmark).",
            },
            "outputs": {
                "events": writer.events_path.name,
                "annotated_video": writer.video_path.name if writer.video_path else None,
                "frames_dir": writer.frames_dir.name if writer.frames_dir else None,
                "clean_frames_dir": writer.clean_dir.name if writer.clean_dir else None,
            },
        }
        writer.write_summary(summary)
        writer.close()
    return RunResult(writer.out_dir, summary, final_state)
