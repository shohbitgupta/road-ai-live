#!/usr/bin/env python3
"""Export pretrained YOLO detectors to ONNX (FP32 + INT8) for the on-phone speed check.

Speed depends on the architecture and input size, not on what the weights learned,
so COCO-pretrained weights give valid timings before any RDD2022 training.

For each model and input size this script:
  1. exports FP32 ONNX with Ultralytics,
  2. creates an INT8 (QDQ, static) copy with ONNX Runtime quantization, keeping the
     detection-head post-processing in FP32 (see `head_postprocess_nodes`),
  3. checks the ONNX outputs against PyTorch on the sample images,
  4. times each file on this Mac's CPU (a sanity check, NOT the phone result),
  5. copies the .onnx files and test images into the Android benchmark app's assets.

Usage (from the repo root):
    # Speed check with COCO-pretrained weights (default)
    ml/.venv/bin/python ml/speed_check/export_models.py
    ml/.venv/bin/python ml/speed_check/export_models.py --models yolo11n --sizes 416

    # Trained RDD2022 weights from the Colab notebook: NAME=PATH, calibrated and verified on road images
    ml/.venv/bin/python ml/speed_check/export_models.py --clean --sizes 640 \
        --models rdd_yolo11n=~/Downloads/roadai/yolo11n_best.pt \
        --calib-dir ~/Downloads/roadai/calibration_images
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO, __version__ as ULTRALYTICS_VERSION
from ultralytics.utils import ASSETS

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = Path(__file__).resolve().parent / "work"
DEFAULT_ASSETS = REPO_ROOT / "mobile/benchmark/app/src/main/assets"

OPSET = 17  # widely supported by ONNX Runtime Mobile and the quantization tools
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

VERIFY_IMAGES = 8  # images used for the PyTorch-vs-ONNX check and bundled into the app


def resolve_model(spec: str) -> tuple[str, str]:
    """'yolo11n' -> ('yolo11n', 'yolo11n.pt'); 'NAME=PATH.pt' or 'PATH.pt' -> (name, absolute path)."""
    name, _, path = spec.rpartition("=") if "=" in spec else ("", "", spec)
    if path.endswith(".pt") and ("/" in path or Path(path).expanduser().exists()):
        weights = str(Path(path).expanduser().resolve())
        if not Path(weights).exists():
            raise SystemExit(f"Weights not found: {weights}")
        return name or Path(weights).stem, weights
    return name or path, f"{path}.pt"  # Ultralytics model name, downloaded on first use


@lru_cache(maxsize=None)
def is_nms_free(weights: str) -> bool:
    """YOLO26-style heads carry one-to-one branches and can be exported without NMS (nms=False)."""
    return hasattr(YOLO(weights).model.model[-1], "one2one_cv2")


# --------------------------------------------------------------------------- pre/post
def letterbox(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """Resize keeping aspect ratio, pad to size x size with gray 114, return 1x3xSxS RGB float.

    The Android app (YoloRunner.preprocess) uses the same convention.
    """
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def decode(output: np.ndarray, conf: float = CONF_THRESHOLD, iou: float = IOU_THRESHOLD) -> np.ndarray:
    """Return N x 6 detections [x1, y1, x2, y2, score, class] in letterboxed-input pixels.

    Handles both output layouts (mirrors Postprocess.kt on Android):
      * [1, 4 + nc, A]  raw head (YOLO11n etc.)  -> threshold + class-aware NMS
      * [1, K, 6]       NMS-free head (YOLO26n)   -> threshold only
    """
    out = output[0]
    if out.ndim == 2 and out.shape[1] == 6:
        return out[out[:, 4] >= conf].astype(np.float32)
    preds = out.T  # A x (4 + nc)
    cls_scores = preds[:, 4:]
    cls = cls_scores.argmax(1)
    score = cls_scores[np.arange(len(cls)), cls]
    mask = score >= conf
    if not mask.any():
        return np.zeros((0, 6), np.float32)
    cx, cy, w, h = preds[mask, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    score, cls = score[mask], cls[mask]
    keep = nms(boxes + cls[:, None] * 4096.0, score, iou)  # offset => class-aware NMS
    return np.concatenate([boxes[keep], score[keep, None], cls[keep, None].astype(np.float32)], 1)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    area_a = np.prod(a[:, 2:4] - a[:, :2], 1)
    area_b = np.prod(b[:, 2:4] - b[:, :2], 1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def compare(ref: np.ndarray, cand: np.ndarray) -> tuple[float, float]:
    """Return (recall@IoU0.5 of ref boxes matched by same-class cand boxes, mean best IoU)."""
    if len(ref) == 0:
        return (1.0, 1.0) if len(cand) == 0 else (1.0, 0.0)
    if len(cand) == 0:
        return 0.0, 0.0
    ious = box_iou(ref, cand) * (ref[:, None, 5] == cand[None, :, 5])
    best = ious.max(1)
    return float((best >= 0.5).mean()), float(best.mean())


# --------------------------------------------------------------------------- export
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def head_postprocess_nodes(model_path: Path, head_index: int) -> list[str]:
    """Detection-head nodes that decode boxes/scores (everything in the head except its conv branches).

    YOLO concatenates box coordinates (0..imgsz) and class scores (0..1) into one output tensor.
    Quantizing that with a single INT8 scale rounds most scores to zero, so these nodes stay FP32.
    """
    prefix = f"/model.{head_index}/"
    branch = re.compile(rf"/model\.{head_index}/(one2one_)?cv[234]\.")
    graph = onnx.load(str(model_path)).graph
    return [n.name for n in graph.node if n.name.startswith(prefix) and not branch.match(n.name)]


class ImageCalibrationReader(CalibrationDataReader):
    def __init__(self, images: list[np.ndarray], size: int, input_name: str):
        self._items = iter([{input_name: letterbox(img, size)} for img in images])

    def get_next(self):
        return next(self._items, None)


def calibration_images(sample_images: list[np.ndarray], calib_dir: Path | None) -> list[np.ndarray]:
    if calib_dir:
        files = sorted(p for p in calib_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:200]
        imgs = [cv2.imread(str(p)) for p in files]
        imgs = [i for i in imgs if i is not None]
        if imgs:
            return imgs
        print(f"  ! no readable images in {calib_dir}, falling back to sample images")
    # Speed-check only: a few variants of the sample images. Use real road images for a deployable model.
    out = []
    for img in sample_images:
        h, w = img.shape[:2]
        out += [img, cv2.flip(img, 1), img[: h * 3 // 4, : w * 3 // 4], img[h // 4 :, w // 4 :]]
    return out


def export_fp32(weights: str, size: int, dest: Path) -> Path:
    model = YOLO(weights)  # hub names download into WORK_DIR (cwd) on first use
    kwargs = dict(format="onnx", imgsz=size, opset=OPSET, simplify=True, dynamic=False, batch=1, verbose=False)
    if is_nms_free(weights):
        kwargs["nms"] = False  # NMS-free one-to-one head
    exported = Path(model.export(**kwargs))
    shutil.move(str(exported), dest)
    return dest


def export_int8(fp32_path: Path, dest: Path, size: int, head_index: int, calib: list[np.ndarray]) -> Path:
    pre = dest.with_suffix(".pre.onnx")
    try:
        quant_pre_process(str(fp32_path), str(pre))
        source = pre
    except Exception as exc:  # pre-processing is an optimisation; quantize without it if it fails
        print(f"  ! quant_pre_process failed ({exc!r}); quantizing the FP32 file directly")
        source = fp32_path
    exclude = head_postprocess_nodes(source, head_index)
    if not exclude:
        print("  ! no head post-processing nodes found; INT8 scores may be degraded")
    input_name = onnx.load(str(source)).graph.input[0].name
    quantize_static(
        str(source),
        str(dest),
        ImageCalibrationReader(calib, size, input_name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,  # S8S8 QDQ: ONNX Runtime's recommended default
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=exclude,
    )
    pre.unlink(missing_ok=True)
    return dest


# --------------------------------------------------------------------------- verify
@lru_cache(maxsize=None)
def torch_model(weights: str) -> torch.nn.Module:
    model = YOLO(weights).model.float().eval()
    if is_nms_free(weights):
        model.model[-1].end2end = True  # same NMS-free output as the nms=False export
    return model


def torch_reference(weights: str, x: np.ndarray) -> np.ndarray:
    model = torch_model(weights)
    with torch.no_grad():
        y = model(torch.from_numpy(x))
    return (y[0] if isinstance(y, (list, tuple)) else y).numpy()


def mac_latency_ms(session: ort.InferenceSession, x: np.ndarray, runs: int = 30) -> float:
    feed = {session.get_inputs()[0].name: x}
    for _ in range(5):
        session.run(None, feed)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def verify(weights: str, size: int, files: dict[str, Path], images: list[np.ndarray]) -> list[dict]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sessions = {p: ort.InferenceSession(str(f), so, providers=["CPUExecutionProvider"]) for p, f in files.items()}
    rows = []
    for precision, sess in sessions.items():
        recalls, ious, n_ref, n_out, max_abs = [], [], 0, 0, 0.0
        for img in images:
            x = letterbox(img, size)
            ref_raw = torch_reference(weights, x)
            out_raw = sess.run(None, {sess.get_inputs()[0].name: x})[0]
            ref, out = decode(ref_raw), decode(out_raw)
            r, i = compare(ref, out)
            recalls.append(r)
            ious.append(i)
            n_ref += len(ref)
            n_out += len(out)
            if precision == "fp32" and out_raw.shape[-1] != 6:
                # Raw-head outputs only: NMS-free outputs are a ranked top-K list whose low-score
                # tail can reorder between runtimes, so element-wise diffs are meaningless there.
                max_abs = max(max_abs, float(np.abs(ref_raw - out_raw).max()))
        recall, mean_iou = float(np.mean(recalls)), float(np.mean(ious))
        if precision == "fp32":
            ok = recall >= 0.99 and mean_iou >= 0.98
        else:  # INT8 may lose a few weak boxes, but must keep most of them
            ok = recall >= 0.6 and (n_out > 0 or n_ref == 0)
        rows.append(
            dict(
                file=files[precision].name,
                precision=precision,
                torch_dets=n_ref,
                onnx_dets=n_out,
                recall=recall,
                mean_iou=mean_iou,
                fp32_max_abs_diff=max_abs if precision == "fp32" and not is_nms_free(weights) else None,
                mac_cpu_ms=mac_latency_ms(sess, letterbox(images[0], size)),
                ok=ok,
            )
        )
    return rows


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--models", nargs="+", default=["yolo11n", "yolo26n"],
        help="Ultralytics model names (COCO weights) and/or trained weights as NAME=PATH.pt",
    )
    ap.add_argument("--sizes", nargs="+", type=int, default=[320, 416, 640], help="square input sizes")
    ap.add_argument("--no-int8", action="store_true", help="skip INT8 quantization")
    ap.add_argument("--calib-dir", type=Path, help="folder of real images for INT8 calibration (optional)")
    ap.add_argument(
        "--verify-dir", type=Path,
        help="images for the PyTorch-vs-ONNX check and the app's test images (default: --calib-dir, else samples)",
    )
    ap.add_argument("--clean", action="store_true", help="delete existing models in the app's assets first")
    ap.add_argument("--assets", type=Path, default=DEFAULT_ASSETS, help="Android app assets folder")
    args = ap.parse_args()
    for attr in ("calib_dir", "verify_dir"):
        if getattr(args, attr):
            setattr(args, attr, getattr(args, attr).expanduser().resolve())

    models_dir, images_dir = args.assets / "models", args.assets / "bench_images"  # app: BenchmarkRunner.IMAGES_DIR
    specs = [resolve_model(m) for m in args.models]  # resolve paths before changing directory
    if args.clean and models_dir.exists():
        shutil.rmtree(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK_DIR)  # keep downloaded .pt weights and temp exports out of the repo root

    verify_dir = args.verify_dir or args.calib_dir
    if verify_dir:
        verify_paths = sorted(p for p in verify_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        verify_paths = verify_paths[:: max(1, len(verify_paths) // VERIFY_IMAGES)][:VERIFY_IMAGES]
    else:
        verify_paths = sorted(ASSETS.glob("*.jpg"))
    if not verify_paths:
        raise SystemExit(f"No images found in {verify_dir}")
    verify_images = [cv2.imread(str(p)) for p in verify_paths]
    if images_dir.exists():
        shutil.rmtree(images_dir)  # the app's test images always match this export
    images_dir.mkdir(parents=True)
    for p in verify_paths:
        shutil.copy(p, images_dir / p.name)
    calib = calibration_images(verify_images, args.calib_dir)

    manifest, report = [], []
    for name, weights in specs:
        head_index = len(YOLO(weights).model.model) - 1
        for size in args.sizes:
            print(f"\n=== {name} @ {size}px  ({weights}{', NMS-free' if is_nms_free(weights) else ''})")
            files = {"fp32": export_fp32(weights, size, models_dir / f"{name}_{size}_fp32.onnx")}
            if not args.no_int8:
                files["int8"] = export_int8(files["fp32"], models_dir / f"{name}_{size}_int8.onnx", size, head_index, calib)
            rows = verify(weights, size, files, verify_images)
            report += rows
            for precision, path in files.items():
                out_shape = [d.dim_value for d in onnx.load(str(path)).graph.output[0].type.tensor_type.shape.dim]
                manifest.append(
                    dict(
                        file=path.name,
                        model=name,
                        input_size=size,
                        precision=precision,
                        output_shape=out_shape,
                        nms_free=is_nms_free(weights),
                        weights=weights if Path(weights).is_absolute() else "COCO-pretrained (speed check only)",
                        weights_sha256=sha256(Path(weights)) if Path(weights).is_absolute() else None,
                        opset=OPSET,
                        sha256=sha256(path),
                        size_mb=round(path.stat().st_size / 1e6, 2),
                        ultralytics=ULTRALYTICS_VERSION,
                        onnxruntime=ort.__version__,
                        calibration=(str(args.calib_dir) if args.calib_dir else "sample images") if precision == "int8" else None,
                    )
                )

    (models_dir / "manifest.json").write_text(
        json.dumps({"created_utc": datetime.now(timezone.utc).isoformat(), "models": manifest}, indent=2)
    )

    print("\n" + "=" * 100)
    print(f"Checked on {len(verify_images)} image(s) from {verify_dir or 'Ultralytics samples'}")
    print(f"{'file':28} {'torch':>5} {'onnx':>5} {'recall':>7} {'meanIoU':>8} {'maxAbs':>8} {'Mac ms':>7}  check")
    for r in report:
        diff = f"{r['fp32_max_abs_diff']:.4f}" if r["fp32_max_abs_diff"] is not None else "-"
        print(
            f"{r['file']:28} {r['torch_dets']:>5} {r['onnx_dets']:>5} {r['recall']:>7.2f} {r['mean_iou']:>8.3f} "
            f"{diff:>8} {r['mac_cpu_ms']:>7.1f}  {'OK' if r['ok'] else 'CHECK'}"
        )
    print("\nMac ms = median latency on this Mac's CPU (4 threads). It is only a sanity check; phone numbers come from the app.")
    print(f"Models + manifest.json -> {models_dir}\nTest images            -> {images_dir}")
    failed = [r["file"] for r in report if not r["ok"]]
    if failed:
        print(f"\n! Verification needs attention: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
