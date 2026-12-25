"""Run outputs: events.jsonl, run.json, and on request an annotated video, annotated frames and clean frames.

The source video is never copied (README principle 10 and BR-20). Annotated video and frames are
derived evidence, marked as such in their evidence_asset records, so they are never mistaken for
original footage (ontology 11.3). Clean frames (--clean-frames) are unaltered frames with the model's
boxes saved beside them as YOLO pre-labels, for building training data; they are only written when asked.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .detector import sha256_file
from .records import DAMAGE_TYPES, new_id, utc_now, yolo_label

CLEAN_JPEG_QUALITY = 95  # clean frames are training data: keep compression loss low

# BGR colours per damage code; unknown codes get white.
COLORS = {"D00": (255, 170, 0), "D10": (0, 200, 255), "D20": (200, 0, 255), "D40": (0, 0, 255)}


def annotate(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, class_names: list[str], caption: str) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    thick = max(2, round(min(h, w) / 360))
    font_scale = max(0.5, min(h, w) / 1100)
    for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes):
        code = class_names[int(cls)]
        color = COLORS.get(code, (255, 255, 255))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, thick)
        text = f"{code} {DAMAGE_TYPES.get(code, {}).get('name', '')} {score:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        tx, ty = max(0, min(p1[0], w - tw - 4)), max(p1[1], th + base + 2)  # keep the label inside the frame
        cv2.rectangle(out, (tx, ty - th - base - 2), (tx + tw + 4, ty), color, -1)
        cv2.putText(out, text, (tx + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(out, caption, (10, 10 + round(28 * font_scale)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


class RunWriter:
    def __init__(self, out_dir: Path, annotated_video: bool, save_frames: bool, video_fps: float,
                 clean_frames: bool = False, class_names: list[str] | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=False)
        self.out_dir = out_dir
        self.events_path = out_dir / "events.jsonl"
        self._events = open(self.events_path, "w", buffering=1)  # line-buffered: each event is on disk at once
        self.event_counts: dict[str, int] = {}
        self.video_path = out_dir / "annotated.mp4" if annotated_video else None
        self.frames_dir = out_dir / "frames" if save_frames else None
        if self.frames_dir:
            self.frames_dir.mkdir()
        self.clean_dir = out_dir / "clean" if clean_frames else None
        if self.clean_dir:
            self.clean_dir.mkdir()
            (self.clean_dir / "classes.txt").write_text("".join(f"{c}\n" for c in class_names or []))
        self._video_fps = video_fps
        self._video: cv2.VideoWriter | None = None
        self._video_size: tuple[int, int] | None = None

    @property
    def wants_images(self) -> bool:
        return bool(self.video_path or self.frames_dir)

    def write(self, event: dict) -> None:
        self._events.write(json.dumps(event, separators=(",", ":")) + "\n")
        self.event_counts[event["event_type"]] = self.event_counts.get(event["event_type"], 0) + 1

    def add_video_frame(self, image: np.ndarray) -> None:
        if not self.video_path:
            return
        if self._video is None:
            self._video_size = (image.shape[1], image.shape[0])
            self._video = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), self._video_fps, self._video_size)
            if not self._video.isOpened():
                raise RuntimeError(f"Could not create {self.video_path}")
        if (image.shape[1], image.shape[0]) != self._video_size:
            image = cv2.resize(image, self._video_size)
        self._video.write(image)

    def save_frame(self, label: str, image: np.ndarray) -> dict | None:
        """Save an annotated frame and return its evidence_asset data, or None if frames are not wanted."""
        if not self.frames_dir:
            return None
        path = self.frames_dir / f"{label}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return self._evidence(path, "ANNOTATED_IMAGE", "annotated with detection boxes")

    def save_clean_frame(self, label: str, image: np.ndarray, boxes, classes) -> dict | None:
        """Save an unaltered frame plus a YOLO pre-label; return its evidence_asset data, or None if not wanted."""
        if not self.clean_dir:
            return None
        path = self.clean_dir / f"{label}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, CLEAN_JPEG_QUALITY])
        h, w = image.shape[:2]
        (self.clean_dir / f"{label}.txt").write_text(yolo_label(boxes, classes, w, h))
        evidence = self._evidence(path, "FRAME", f"decoded from the source, JPEG quality {CLEAN_JPEG_QUALITY}, no boxes drawn")
        evidence.update(is_original=True, width_px=w, height_px=h)
        evidence["pre_label"] = {
            "file": f"clean/{label}.txt",
            "format": "YOLO txt",
            "classes_file": "clean/classes.txt",
            "box_count": len(classes),
            "reviewed": False,  # model output: a person must check it before training on it
        }
        return evidence

    def close_video(self) -> dict | None:
        if self._video is None:
            return None
        self._video.release()
        self._video = None
        return self._evidence(self.video_path, "VIDEO", "sampled frames annotated with detection boxes")

    def _evidence(self, path: Path, evidence_type: str, transform: str) -> dict:
        return {
            "evidence_asset_id": new_id(),
            "evidence_type": evidence_type,
            "file": str(path.relative_to(self.out_dir)),
            "checksum_sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
            "is_original": False,
            "transform": transform,
            "created_at": utc_now(),
        }

    def write_summary(self, summary: dict) -> Path:
        path = self.out_dir / "run.json"
        path.write_text(json.dumps(summary, indent=2) + "\n")
        return path

    def close(self) -> None:
        if self._video is not None:
            self._video.release()
            self._video = None
        self._events.close()
