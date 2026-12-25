"""Ontology records written by the agent, and the checks every record must pass.

Field names follow RoadAI_Live_Final_Ontology_v1.0.md: VideoFrame (7.1), ModelVersion (9.3),
ModelInferenceRun (9.4), DetectionObservation and BoundingBox (9.5), provenance (11.3),
controlled values (17) and business rules BR-02 to BR-05 and BR-15 (18).

Every event has the same envelope, so a later sync step (P5) can upload any of them unchanged:
    {"schema", "event_type", "event_id", "session_id", "recorded_at", "data"}
`event_id` is a random UUID made once, when the event is written: retrying an upload with the same
event_id must never create a second server record (BR-14).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

SCHEMA = "roadai.edge.v1"

# Damage taxonomy (README "What it detects"). A code's meaning never changes.
TAXONOMY_VERSION = "rdd2022-4cls-v1"
DAMAGE_TYPES = {
    "D00": {"name": "Longitudinal crack", "parent": "CRACK_DAMAGE"},
    "D10": {"name": "Transverse crack", "parent": "CRACK_DAMAGE"},
    "D20": {"name": "Alligator crack", "parent": "CRACK_DAMAGE"},
    "D40": {"name": "Pothole", "parent": None},
}

CAPTURE_SOURCES = ("PHONE_CAMERA", "VEHICLE_CAMERA", "IMPORTED_VIDEO", "OTHER")
INSPECTION_STATES = ("CREATED", "READY", "ACTIVE", "PAUSED", "INTERRUPTED", "COMPLETED", "CANCELLED")
INFERENCE_STATES = ("QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED", "SKIPPED")
SKIP_REASONS = ("FRAME_SAMPLING", "OVERLOAD", "INVALID_IMAGE")

# Allowed session transitions (ontology 7.3).
SESSION_TRANSITIONS = {
    "CREATED": {"READY", "CANCELLED"},
    "READY": {"ACTIVE", "CANCELLED"},
    "ACTIVE": {"PAUSED", "INTERRUPTED", "COMPLETED", "CANCELLED"},
    "PAUSED": {"ACTIVE", "CANCELLED"},
    "INTERRUPTED": {"ACTIVE"},
}

# Fixed namespace so the same immutable thing (a model file, a configuration) always gets the same id.
_NAMESPACE = uuid.UUID("6f1c2d0e-5b7a-4e39-9d0f-2a7c4b1e8d53")


def stable_id(kind: str, key: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{kind}:{key}"))


def new_id() -> str:
    return str(uuid.uuid4())


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def iso_utc(dt: datetime | None) -> str | None:
    """UTC with millisecond precision and a Z suffix, e.g. 2026-12-25T09:30:00.125Z."""
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def utc_now() -> str:
    return iso_utc(datetime.now(timezone.utc))


class Labeler:
    """Human-readable labels: FRM-000001, INF-000001, DET-000001 ... (ontology section 3).

    Labels count up within one session. They are for people and are not unique across sessions;
    the UUIDs are the real identifiers.
    """

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def next(self, prefix: str) -> str:
        self._counts[prefix] = self._counts.get(prefix, 0) + 1
        return f"{prefix}-{self._counts[prefix]:06d}"


def session_label(started: datetime) -> str:
    """INS-<year>-<HHMMSS> from the start time (local clock)."""
    local = started.astimezone()
    return f"INS-{local:%Y}-{local:%H%M%S}"


# --------------------------------------------------------------------------- checks
class RecordError(ValueError):
    pass


def check_taxonomy(class_names: list[str]) -> None:
    """BR-04: every class the model can predict must exist in the active damage taxonomy."""
    unknown = [c for c in class_names if c not in DAMAGE_TYPES]
    if not class_names or unknown:
        raise RecordError(f"Model classes {class_names} are not all in taxonomy {TAXONOMY_VERSION}: unknown {unknown}")


def check_detection(det: dict) -> None:
    """Constraints from ontology section 17 and BR-02/BR-04."""
    if det["predicted_damage_type"] not in DAMAGE_TYPES:
        raise RecordError(f"Unknown damage type {det['predicted_damage_type']!r}")
    if not 0.0 <= det["confidence_score"] <= 1.0:
        raise RecordError(f"Confidence {det['confidence_score']} is outside 0..1")
    box = det["bounding_box"]
    if not (0.0 <= box["x_min"] < box["x_max"] <= 1.0 and 0.0 <= box["y_min"] < box["y_max"] <= 1.0):
        raise RecordError(f"Bounding box {box} must satisfy 0 <= min < max <= 1")
    if box["frame_width_px"] <= 0 or box["frame_height_px"] <= 0:
        raise RecordError("Bounding box must keep the original frame size")
    for key in ("inference_run_id", "frame_id", "model_version_id"):
        if not det.get(key):
            raise RecordError(f"Detection is missing {key}")


def check_transition(old: str | None, new: str) -> None:
    if new not in INSPECTION_STATES:
        raise RecordError(f"Unknown session state {new}")
    if old is not None and new not in SESSION_TRANSITIONS.get(old, set()):
        raise RecordError(f"Session cannot go from {old} to {new}")


# --------------------------------------------------------------------------- builders
def envelope(event_type: str, session_id: str, data: dict) -> dict:
    return {
        "schema": SCHEMA,
        "event_type": event_type,
        "event_id": new_id(),
        "session_id": session_id,
        "recorded_at": utc_now(),
        "data": data,
    }


def model_version_record(info) -> dict:
    """ModelVersion (ontology 9.3). The id comes from the file checksum: a changed file is a new version."""
    card = info.model_card
    return {
        "model_version_id": stable_id("model_version", info.sha256),
        "model_name": info.manifest.get("model") or info.path.stem,
        "architecture": card.get("architecture"),
        "derived_from_model_version": card.get("model_version_id"),
        "training_dataset_version": card.get("training_dataset_version"),
        "class_taxonomy_version": card.get("class_taxonomy_version") or TAXONOMY_VERSION,
        "classes": info.class_names,
        "input_dimensions": [1, 3, info.input_size, info.input_size],
        "artifact_format": "ONNX",
        "artifact_name": info.path.name,
        "artifact_checksum": info.sha256,
        "artifact_size_bytes": info.size_bytes,
        "source_weights_checksum": info.manifest.get("weights_sha256"),
        "precision_mode": info.precision,
        "nms_free": info.nms_free,
        "export_tool_version": info.export_tool_version,
        "opset": info.manifest.get("opset"),
        "created_at": info.manifest.get("created_utc"),
        "approval_status": card.get("approval_status"),
    }


def configuration_record(config: dict) -> dict:
    """InferenceConfiguration (ontology 9.1). Same settings -> same id, so runs can be compared."""
    return {"inference_configuration_id": stable_id("inference_configuration", canonical_json(config)), **config}


def frame_record(frame_id: str, label: str, stream_id: str, frame, capture_ts: datetime | None, capture_ts_source: str) -> dict:
    """VideoFrame (ontology 7.1). Media offset and capture time are kept apart (principle 9)."""
    h, w = frame.image.shape[:2] if frame.image is not None else (None, None)
    return {
        "frame_id": frame_id,
        "label": label,
        "video_stream_id": stream_id,
        "frame_sequence": frame.sequence,
        "media_offset_ms": round(frame.media_offset_ms, 3),
        "capture_timestamp": iso_utc(capture_ts),
        "capture_timestamp_source": capture_ts_source,
        "received_at": iso_utc(frame.received_at),
        "width_px": w,
        "height_px": h,
    }


def inference_run_record(
    run_id: str,
    label: str,
    frame_id: str,
    model_version_id: str,
    configuration_id: str,
    device_id: str,
    precision: str,
    input_size: int,
    started: datetime,
    completed: datetime,
    status: str,
    timings: dict | None = None,
    detections: int = 0,
    error_code: str | None = None,
    skip_reason: str | None = None,
) -> dict:
    """ModelInferenceRun (ontology 9.4): one model execution on one frame."""
    if status not in INFERENCE_STATES:
        raise RecordError(f"Unknown inference status {status}")
    timings = timings or {}
    return {
        "inference_run_id": run_id,
        "label": label,
        "frame_id": frame_id,
        "model_version_id": model_version_id,
        "inference_configuration_id": configuration_id,
        "device_id": device_id,
        "execution_provider": "CPU",
        "precision_mode": precision,
        "input_resolution": [input_size, input_size],
        "inference_started_at": iso_utc(started),
        "inference_completed_at": iso_utc(completed),
        "preprocessing_latency_ms": timings.get("preprocess_ms"),
        "inference_latency_ms": timings.get("inference_ms"),
        "postprocessing_latency_ms": timings.get("postprocess_ms"),
        "inference_status": status,
        "detection_count": detections,
        "error_code": error_code,
        "skip_reason": skip_reason,
    }


def detection_record(
    label: str,
    run_id: str,
    frame_id: str,
    model_version_id: str,
    configuration_id: str,
    class_names: list[str],
    box_px,
    score: float,
    cls: int,
    frame_w: int,
    frame_h: int,
    frame_sequence: int,
    media_offset_ms: float,
    capture_ts: datetime | None,
    detected_at: datetime,
) -> dict:
    """DetectionObservation with its BoundingBox (ontology 9.5). Confidence is not severity (BR-11)."""
    code = class_names[cls]
    x1, y1, x2, y2 = (float(v) for v in box_px)
    det = {
        "detection_observation_id": new_id(),
        "label": label,
        "inference_run_id": run_id,
        "frame_id": frame_id,
        "model_version_id": model_version_id,
        "threshold_configuration_id": configuration_id,
        "predicted_damage_type": code,
        "damage_type_name": DAMAGE_TYPES.get(code, {}).get("name"),
        "class_index": int(cls),
        "confidence_score": round(float(score), 4),
        "bounding_box": {
            "convention": "normalized_xyxy_original_frame",
            "x_min": round(x1 / frame_w, 6),
            "y_min": round(y1 / frame_h, 6),
            "x_max": round(x2 / frame_w, 6),
            "y_max": round(y2 / frame_h, 6),
            "frame_width_px": frame_w,
            "frame_height_px": frame_h,
        },
        "source_frame": {
            "frame_sequence": frame_sequence,
            "media_offset_ms": round(media_offset_ms, 3),
            "capture_timestamp": iso_utc(capture_ts),
        },
        "detection_timestamp": iso_utc(detected_at),
        # No GPS before P4: keep the detection and say so, never drop it (README "Key conventions").
        "location_status": "UNAVAILABLE",
    }
    check_detection(det)
    return det


def yolo_label(boxes_px, classes, frame_w: int, frame_h: int) -> str:
    """Pre-label in YOLO txt format: "class cx cy w h" per box, fractions of the frame size.

    Same format as the training notebooks and the Android app (YoloLabels.kt). The boxes are the
    model's output, a starting point for a person to correct, not ground truth.
    """
    lines = []
    for (x1, y1, x2, y2), cls in zip(boxes_px, classes):
        x1, x2 = (min(max(float(v) / frame_w, 0.0), 1.0) for v in (x1, x2))
        y1, y2 = (min(max(float(v) / frame_h, 0.0), 1.0) for v in (y1, y2))
        lines.append(f"{int(cls)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
    return "".join(lines)
