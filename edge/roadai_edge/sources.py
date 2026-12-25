"""Video input: files, webcams and network streams, with a timestamp for every frame and frame sampling."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class Frame:
    sequence: int  # position of the frame in the source, counted from 0
    media_offset_ms: float  # time since the first frame of the source
    received_at: datetime  # when the agent read the frame (UTC)
    image: np.ndarray | None  # None when the decoder returned an unusable frame


def redact_uri(uri: str) -> str:
    """Drop user:password@ from a stream URL so credentials never reach the records."""
    return re.sub(r"(?<=://)[^/@]*@", "", uri)


class VideoSource:
    """Reads frames in order from a file, a webcam (index such as "0") or a stream URL.

    Files are read one frame after another, so no frame is lost however slow the model is.
    Live sources are read on a background thread that keeps only the newest frame: frames
    replaced before the model was ready are counted in `dropped` (ontology: SKIPPED, overload).
    `live=True` on a file replays it at its own frame rate, to see what a live camera would lose.
    """

    def __init__(self, spec: str, live: bool | None = None) -> None:
        self.path: Path | None = None
        if spec.isdigit():
            self.kind, target, self.name = "WEBCAM", int(spec), f"webcam:{spec}"
        elif "://" in spec:
            self.kind, target, self.name = "STREAM", spec, redact_uri(spec)
        else:
            self.path = Path(spec).expanduser().resolve()
            if not self.path.is_file():
                raise FileNotFoundError(self.path)
            self.kind, target, self.name = "FILE", str(self.path), self.path.name
        self.cap = cv2.VideoCapture(target)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source {self.name!r}")
        self.live = (self.kind != "FILE") if live is None else live
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 0 < fps < 1000 else None
        count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.frame_count = int(count) if self.kind == "FILE" and count > 0 else None
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.backend = self.cap.getBackendName()
        self.dropped = 0  # live frames replaced before the model took them
        self.timestamp_fallbacks = 0  # frames whose container timestamp was unusable
        self._last_ms = -1.0

    def describe(self) -> dict:
        duration = self.frame_count / self.fps if self.frame_count and self.fps else None
        return {
            "source_kind": self.kind,
            "source_name": self.name,
            "frame_rate": round(self.fps, 3) if self.fps else None,
            "frame_count": self.frame_count,
            "width_px": self.width,
            "height_px": self.height,
            "duration_s": round(duration, 3) if duration else None,
            "decoder_backend": self.backend,
        }

    def frames(self) -> Iterator[Frame]:
        return self._threaded_frames() if self.live else self._sequential_frames()

    def close(self) -> None:
        self.cap.release()

    # ----------------------------------------------------------------------- internals
    def _file_timestamp(self, seq: int) -> float:
        """Container timestamp of the frame just read; frame number / fps if the container gives none."""
        t = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        if not np.isfinite(t) or t < 0 or (seq > 0 and t <= self._last_ms):
            self.timestamp_fallbacks += 1
            t = seq * 1000.0 / self.fps if self.fps else self._last_ms + 1000.0 / 30
        self._last_ms = t
        return float(t)

    @staticmethod
    def _usable(img: np.ndarray | None) -> np.ndarray | None:
        return img if img is not None and img.size else None

    def _sequential_frames(self) -> Iterator[Frame]:
        seq = 0
        while True:
            ok, img = self.cap.read()
            if not ok:
                return
            received = datetime.now(timezone.utc)
            yield Frame(seq, self._file_timestamp(seq), received, self._usable(img))
            seq += 1

    def _threaded_frames(self) -> Iterator[Frame]:
        cond = threading.Condition()
        stop = threading.Event()
        state: dict = {"frame": None, "ended": False}

        def reader() -> None:
            seq, start = 0, time.monotonic()
            while not stop.is_set():
                if self.kind == "FILE" and self.fps:  # replay a file at its own speed
                    delay = start + seq / self.fps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                ok, img = self.cap.read()
                if not ok:
                    break
                received = datetime.now(timezone.utc)
                t = self._file_timestamp(seq) if self.kind == "FILE" else (time.monotonic() - start) * 1000.0
                with cond:
                    if state["frame"] is not None:
                        self.dropped += 1
                    state["frame"] = Frame(seq, t, received, self._usable(img))
                    cond.notify()
                seq += 1
            with cond:
                state["ended"] = True
                cond.notify()

        thread = threading.Thread(target=reader, name="frame-reader", daemon=True)
        thread.start()
        try:
            while True:
                with cond:
                    while state["frame"] is None and not state["ended"]:
                        cond.wait(timeout=1.0)
                    frame, state["frame"] = state["frame"], None
                if frame is None:
                    return
                yield frame
        finally:
            stop.set()
            thread.join(timeout=2.0)


class FrameSampler:
    """Keeps frames at about `target_fps`, using frame timestamps so variable-frame-rate phone videos work.

    A 30 FPS video sampled at 10 keeps every third frame, at 15 every second frame. A frame is kept
    when it is at most a quarter interval early; after a gap in the video the schedule restarts.
    """

    def __init__(self, target_fps: float | None) -> None:
        self.interval = 1000.0 / target_fps if target_fps else 0.0
        self.next_due: float | None = None

    def keep(self, t_ms: float) -> bool:
        if not self.interval:
            return True
        if self.next_due is not None and t_ms + 0.25 * self.interval < self.next_due:
            return False
        if self.next_due is None or t_ms - self.next_due > self.interval:
            self.next_due = t_ms
        self.next_due += self.interval
        return True
