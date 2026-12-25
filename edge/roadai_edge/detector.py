"""ONNX road-damage detector with the same pre- and post-processing as the Android app.

Preprocessing mirrors `YoloRunner.preprocess` (Kotlin) and `letterbox()` in ml/speed_check/export_models.py:
keep the aspect ratio, resize (bilinear), pad to a square with gray 114, convert BGR to RGB,
scale to 0..1, NCHW float32.

Post-processing mirrors `Postprocess.decode` (Kotlin):
  * raw head [1, 4 + nc, A] (YOLO11n): one label per box (best class), keep score >= conf,
    sort by score, class-aware greedy NMS (drop a box whose IoU with a kept box of the same
    class is > iou), keep at most max_det boxes;
  * NMS-free head [1, K, 6] (YOLO26n): keep the first max_det rows with score >= conf.

Boxes are then mapped back to the original frame and normalised to 0..1 (ontology section 9.5).
"""

from __future__ import annotations

import ast
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PAD_VALUE = 114
MIN_BOX_PX = 1.0  # boxes smaller than this after clipping to the frame are dropped


# --------------------------------------------------------------------------- preprocessing
@dataclass(frozen=True)
class Letterbox:
    """How a frame was fitted into the square model input, so boxes can be mapped back."""

    scale: float
    left: int
    top: int
    width: int  # original frame size in pixels
    height: int


def letterbox(img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    """Return the 1x3xSxS RGB float input and the transform used."""
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), Letterbox(scale, left, top, w, h)


# --------------------------------------------------------------------------- post-processing
def class_aware_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_threshold: float, max_det: int) -> np.ndarray:
    """Indices of the boxes kept, highest score first. Same loop as Postprocess.decodeRaw."""
    order = np.argsort(-scores, kind="stable")
    b, c = boxes[order], classes[order]
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    suppressed = np.zeros(len(b), dtype=bool)
    keep: list[int] = []
    for i in range(len(b)):
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) >= max_det:
            break
        rest = np.arange(i + 1, len(b))
        rest = rest[~suppressed[rest] & (c[rest] == c[i])]
        if not len(rest):
            continue
        w = np.minimum(b[i, 2], b[rest, 2]) - np.maximum(b[i, 0], b[rest, 0])
        h = np.minimum(b[i, 3], b[rest, 3]) - np.maximum(b[i, 1], b[rest, 1])
        inter = np.where((w > 0) & (h > 0), w * h, 0.0)
        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        suppressed[rest[iou > iou_threshold]] = True
    return order[np.array(keep, dtype=int)]


def decode(output: np.ndarray, conf: float, iou: float, max_det: int) -> np.ndarray:
    """N x 6 detections [x1, y1, x2, y2, score, class] in letterboxed-input pixels, best first."""
    out = output[0]
    if out.ndim == 2 and out.shape[1] == 6:  # NMS-free head
        return out[out[:, 4] >= conf][:max_det].astype(np.float32)
    preds = out.T  # A x (4 + nc)
    cls = preds[:, 4:].argmax(1)
    score = preds[np.arange(len(preds)), 4 + cls]
    mask = score >= conf
    if not mask.any():
        return np.zeros((0, 6), np.float32)
    cx, cy, w, h = preds[mask, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    score, cls = score[mask], cls[mask]
    keep = class_aware_nms(boxes, score, cls, iou, max_det)
    return np.concatenate([boxes[keep], score[keep, None], cls[keep, None]], 1).astype(np.float32)


def to_frame(dets: np.ndarray, lb: Letterbox) -> np.ndarray:
    """Letterboxed-input pixels -> original-frame pixels, clipped to the frame."""
    out = dets.copy()
    out[:, [0, 2]] = ((out[:, [0, 2]] - lb.left) / lb.scale).clip(0, lb.width)
    out[:, [1, 3]] = ((out[:, [1, 3]] - lb.top) / lb.scale).clip(0, lb.height)
    return out


# --------------------------------------------------------------------------- model
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class ModelInfo:
    """What the agent knows about the model file: used for the ModelVersion record (ontology 9.3)."""

    path: Path
    sha256: str
    size_bytes: int
    input_name: str
    input_size: int
    output_shape: list
    class_names: list[str]
    nms_free: bool
    precision: str  # FP32, FP16, INT8 or OTHER (ontology section 17)
    export_tool_version: str | None
    manifest: dict = field(default_factory=dict)  # entry from export_models.py's manifest.json, if found
    model_card: dict = field(default_factory=dict)  # trained-model card from the Colab notebook, if found


def _manifest_entry(model_path: Path) -> dict:
    manifest = model_path.with_name("manifest.json")
    if not manifest.exists():
        return {}
    data = json.loads(manifest.read_text())
    entry = next((m for m in data.get("models", []) if m.get("file") == model_path.name), None)
    return {"created_utc": data.get("created_utc"), **entry} if entry else {}


def _model_card(entry: dict, explicit: Path | None) -> dict:
    """The notebook writes <model>_model_card.json next to <model>_best.pt; the manifest records that path."""
    if explicit:
        return json.loads(explicit.read_text())
    weights = entry.get("weights")
    if not weights:
        return {}
    weights = Path(weights)
    card = weights.with_name(weights.stem.removesuffix("_best") + "_model_card.json")
    return json.loads(card.read_text()) if card.exists() else {}


def _precision(entry: dict, model_path: Path) -> str:
    value = (entry.get("precision") or "").upper()
    if not value:
        name = model_path.stem.lower()
        value = next((p.upper() for p in ("fp32", "fp16", "int8") if p in name), "OTHER")
    return value if value in {"FP32", "FP16", "INT8"} else "OTHER"


@dataclass
class Detections:
    """Output of one frame: boxes in original-frame pixels and the time spent in each stage."""

    boxes: np.ndarray  # N x 4 [x1, y1, x2, y2] pixels in the original frame
    scores: np.ndarray  # N
    classes: np.ndarray  # N (int)
    dropped_degenerate: int  # boxes under 1 px wide or high after clipping to the frame
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float


class Detector:
    def __init__(
        self,
        model_path: Path,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 300,
        threads: int | None = None,
        model_card: Path | None = None,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.conf, self.iou, self.max_det, self.threads = conf, iou, max_det, threads

        inp = self.session.get_inputs()[0]
        if len(inp.shape) != 4 or not isinstance(inp.shape[2], int) or inp.shape[2] != inp.shape[3]:
            raise ValueError(f"Expected a fixed square NCHW input, got {inp.shape}")
        meta = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta["names"]) if "names" in meta else {}
        out_shape = list(self.session.get_outputs()[0].shape)
        entry = _manifest_entry(model_path)
        self.info = ModelInfo(
            path=model_path,
            sha256=sha256_file(model_path),
            size_bytes=model_path.stat().st_size,
            input_name=inp.name,
            input_size=int(inp.shape[2]),
            output_shape=out_shape,
            class_names=[names[i] for i in sorted(names)],
            nms_free=len(out_shape) == 3 and out_shape[2] == 6,
            precision=_precision(entry, model_path),
            export_tool_version=f"ultralytics {meta['version']}" if "version" in meta else None,
            manifest=entry,
            model_card=_model_card(entry, model_card),
        )
        if entry.get("sha256") and entry["sha256"] != self.info.sha256:
            raise ValueError(f"{model_path.name} does not match the checksum in manifest.json: re-export it")

    def detect(self, frame_bgr: np.ndarray) -> Detections:
        t0 = time.perf_counter()
        x, lb = letterbox(frame_bgr, self.info.input_size)
        t1 = time.perf_counter()
        output = self.session.run(None, {self.info.input_name: x})[0]
        t2 = time.perf_counter()
        dets = to_frame(decode(output, self.conf, self.iou, self.max_det), lb)
        # A box lying in the padding has no area left after clipping; drop anything under 1 px.
        has_area = (dets[:, 2] - dets[:, 0] >= MIN_BOX_PX) & (dets[:, 3] - dets[:, 1] >= MIN_BOX_PX)
        dets = dets[has_area]
        t3 = time.perf_counter()
        return Detections(
            boxes=dets[:, :4],
            scores=dets[:, 4],
            classes=dets[:, 5].astype(int),
            dropped_degenerate=int((~has_area).sum()),
            preprocess_ms=(t1 - t0) * 1000,
            inference_ms=(t2 - t1) * 1000,
            postprocess_ms=(t3 - t2) * 1000,
        )

    def configuration(self) -> dict:
        """InferenceConfiguration (ontology 9.1): everything that changes what the model outputs.

        Thread count changes speed, not output, so it is recorded with the device, not here; that way
        the same settings always get the same configuration id.
        """
        return {
            "preprocessing": {
                "method": "letterbox",
                "input_size": self.info.input_size,
                "resize_interpolation": "bilinear",
                "pad_value": PAD_VALUE,
                "color_order": "RGB",
                "scale": "1/255",
                "layout": "NCHW float32",
            },
            "postprocessing": {
                "confidence_threshold": self.conf,
                "nms_iou_threshold": self.iou,
                "nms": "none (NMS-free head)" if self.info.nms_free else "greedy, class-aware",
                "labels_per_box": 1,
                "max_detections": self.max_det,
                "box_output": "normalized xyxy relative to the original frame",
            },
            "runtime": {
                "engine": f"onnxruntime {ort.__version__}",
                "execution_provider": "CPU",
            },
        }
