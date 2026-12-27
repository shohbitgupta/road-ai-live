#!/usr/bin/env python3
"""Score the phone's ONNX models (FP32 and INT8) on the full RDD2022 India test set.

This settles decision D10 ("Run the model in INT8"): INT8 is kept only if it loses no more than
--max-drop mAP points (default 2.0) against FP32, on both mAP50 and mAP50-95, averaged over the classes
with at least 30 test boxes. Rarer classes (D10 has 5 test boxes) are shown but left out of the verdict:
one box found or missed moves their score by 10+ points, enough to flip it.

What it measures, for every <name>_<size>_fp32.onnx / _int8.onnx pair made by export_models.py:
  * mAP50 and mAP50-95, overall and per class, scored the way Ultralytics `val` scores the PyTorch model in
    the Colab notebook (conf 0.001, IoU 0.7, multi-label NMS, max 300 boxes, same AP code), so FP32 ONNX
    can be checked against the model card's test numbers;
  * precision and recall at the app's own settings (conf 0.25, IoU 0.45, one label per box, the same
    decoding as the phone): what a reviewer will actually see.

Images go through the same letterbox as the phone (square, gray padding). The notebook's PyTorch test
numbers use Ultralytics' rectangular batches instead, so FP32 ONNX differs from the model card by a
little (usually under 1 mAP point); a bigger gap means the export is wrong.

Usage (from the repo root), after export_models.py has put the trained models into the app:
    ml/.venv/bin/python ml/eval/evaluate_onnx.py --test-dir ~/Downloads/roadai/test_set

--test-dir holds images/*.jpg, labels/<stem>.txt (YOLO format; no file = no damage) and classes.txt.
The notebook exports it as test_set/ next to the weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics.utils.metrics import ap_per_class

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml" / "speed_check"))
from export_models import box_iou, decode, letterbox  # noqa: E402  same pre/post-processing as the export check

DEFAULT_MODELS_DIR = REPO_ROOT / "mobile/benchmark/app/src/main/assets/models"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Ultralytics `val` defaults (ultralytics/cfg/default.yaml), used for mAP
MAP_CONF, MAP_IOU, MAP_MAX_DET = 0.001, 0.7, 300
MAX_NMS, MAX_WH = 30000, 7680  # Ultralytics NMS: most candidates per image, class offset in pixels
# The phone app's settings (BenchmarkRunner / Postprocess.kt), used for the operating-point numbers
APP_CONF, APP_IOU = 0.25, 0.45
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
FEW_BOXES = 30  # per-class AP on fewer test boxes than this is noisy


# --------------------------------------------------------------------------- data
def load_test_set(test_dir: Path, limit: int | None) -> tuple[list[str], list[tuple[Path, np.ndarray]]]:
    images = sorted(p for p in (test_dir / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise SystemExit(f"No images in {test_dir / 'images'}")
    if limit:
        images = images[:limit]
    classes_file = test_dir / "classes.txt"
    classes = classes_file.read_text().split() if classes_file.exists() else []
    samples = []
    for p in images:
        label = test_dir / "labels" / f"{p.stem}.txt"
        rows = np.loadtxt(label, ndmin=2, dtype=np.float32) if label.exists() and label.stat().st_size else np.zeros((0, 5), np.float32)
        samples.append((p, rows))
    if not classes:
        n = int(max((r[:, 0].max() for _, r in samples if len(r)), default=0)) + 1
        classes = [f"class{i}" for i in range(n)]
    return classes, samples


def truth_boxes(rows: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """YOLO rows (cls cx cy bw bh, normalised) -> (N x 4 xyxy pixels in the original image, N classes)."""
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1), rows[:, 0].astype(int)


def to_original(dets: np.ndarray, w: int, h: int, size: int) -> np.ndarray:
    """Undo letterbox() (export_models.py): letterboxed-input pixels -> original-image pixels."""
    scale = min(size / w, size / h)
    left, top = (size - round(w * scale)) // 2, (size - round(h * scale)) // 2
    out = dets.copy()
    out[:, [0, 2]] = ((out[:, [0, 2]] - left) / scale).clip(0, w)
    out[:, [1, 3]] = ((out[:, [1, 3]] - top) / scale).clip(0, h)
    return out


# --------------------------------------------------------------------------- scoring
def map_detections(output: np.ndarray) -> np.ndarray:
    """N x 6 [x1, y1, x2, y2, score, cls], post-processed like Ultralytics val (ultralytics/utils/nms.py).

    NMS-free head [1, K, 6]: keep rows above MAP_CONF, at most MAP_MAX_DET.
    Raw head [1, 4 + nc, A]: every (box, class) pair above MAP_CONF is a candidate (multi-label), at most
    MAX_NMS by score, then class-aware NMS at MAP_IOU, keeping the top MAP_MAX_DET.
    Written in numpy because Ultralytics' NMS imports torchvision, which needs the _lzma module.
    """
    out = output[0]
    if out.ndim == 2 and out.shape[1] == 6:
        det = out[out[:, 4] > MAP_CONF][:MAP_MAX_DET].astype(np.float32)
        return det[det[:, 4].argsort(kind="stable")[::-1]]
    preds = out.T
    anchor, cls = np.nonzero(preds[:, 4:] > MAP_CONF)
    if not len(anchor):
        return np.zeros((0, 6), np.float32)
    score = preds[anchor, 4 + cls]
    order = score.argsort(kind="stable")[::-1][:MAX_NMS]
    anchor, cls, score = anchor[order], cls[order], score[order]
    cx, cy, w, h = preds[anchor, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    keep = greedy_nms(boxes + cls[:, None] * MAX_WH, MAP_IOU, MAP_MAX_DET)  # offset => class-aware
    return np.concatenate([boxes[keep], score[keep, None], cls[keep, None]], 1).astype(np.float32)


def greedy_nms(boxes: np.ndarray, iou_threshold: float, max_keep: int) -> np.ndarray:
    """Standard NMS on boxes already sorted by descending score; stops after max_keep boxes."""
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    idx, keep = np.arange(len(boxes)), []
    while len(idx) and len(keep) < max_keep:
        i, rest = idx[0], idx[1:]
        keep.append(i)
        tl = np.maximum(boxes[i, :2], boxes[rest, :2])
        br = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.prod(np.clip(br - tl, 0, None), 1)
        idx = rest[inter / (areas[i] + areas[rest] - inter + 1e-9) <= iou_threshold]
    return np.array(keep, dtype=int)


def match(iou: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Greedy matching as in Ultralytics (_match_iou): detections in descending score, each takes the best free truth box.

    iou: truth x detections, already zeroed where classes differ. Returns detections x thresholds, True = correct.
    """
    correct = np.zeros((iou.shape[1], len(thresholds)), bool)
    taken = np.zeros((iou.shape[0], len(thresholds)), bool)
    cols = np.arange(len(thresholds))
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        free = np.where(taken, 0, iou[:, j, None])
        k = free.argmax(0)
        hits = free[k, cols] >= thresholds
        correct[j] = hits
        taken[k, cols] |= hits
    return correct


def correct_for(dets: np.ndarray, gt_boxes: np.ndarray, gt_cls: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    if len(dets) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(dets), len(thresholds)), bool)
    iou = box_iou(gt_boxes, dets[:, :4]) * (gt_cls[:, None] == dets[None, :, 5].astype(int))
    return match(iou, thresholds)


def evaluate(model_path: Path, samples: list, classes: list[str]) -> dict:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    size = int(inp.shape[2])
    stats = {k: [] for k in ("tp", "conf", "pred_cls", "target_cls")}
    app = {"tp": np.zeros(len(classes)), "pred": np.zeros(len(classes)), "truth": np.zeros(len(classes))}
    t0 = time.perf_counter()
    for path, rows in samples:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        output = session.run(None, {inp.name: letterbox(img, size)})[0]
        gt_boxes, gt_cls = truth_boxes(rows, w, h)

        dets = to_original(map_detections(output), w, h, size)
        stats["tp"].append(correct_for(dets, gt_boxes, gt_cls, IOU_THRESHOLDS))
        stats["conf"].append(dets[:, 4])
        stats["pred_cls"].append(dets[:, 5])
        stats["target_cls"].append(gt_cls)

        app_dets = to_original(decode(output, APP_CONF, APP_IOU), w, h, size)
        app_dets = app_dets[app_dets[:, 4].argsort()[::-1]]
        hit = correct_for(app_dets, gt_boxes, gt_cls, IOU_THRESHOLDS[:1])[:, 0]
        app_cls = app_dets[:, 5].astype(int)
        np.add.at(app["tp"], app_cls[hit], 1)
        np.add.at(app["pred"], app_cls, 1)
        np.add.at(app["truth"], gt_cls, 1)
    seconds = time.perf_counter() - t0

    tp, conf, pred_cls, target_cls = (np.concatenate(stats[k], 0) for k in ("tp", "conf", "pred_cls", "target_cls"))
    names = dict(enumerate(classes))
    *_, p, r, _, ap, ap_cls, _, _, _, _, _ = ap_per_class(tp, conf, pred_cls, target_cls, names=names)
    n_truth = np.bincount(target_cls.astype(int), minlength=len(classes))
    per_class = {}
    for i, c in enumerate(ap_cls):
        per_class[classes[c]] = dict(
            boxes=int(n_truth[c]), map50=float(ap[i, 0]), map50_95=float(ap[i].mean()),
            precision=float(p[i]), recall=float(r[i]),
            app_precision=float(app["tp"][c] / max(app["pred"][c], 1)), app_recall=float(app["tp"][c] / max(app["truth"][c], 1)),
        )
    return dict(
        file=model_path.name, input_size=size, images=len(samples), boxes=int(n_truth.sum()),
        map50=float(ap[:, 0].mean()) if len(ap) else 0.0, map50_95=float(ap.mean()) if len(ap) else 0.0,
        precision=float(p.mean()) if len(p) else 0.0, recall=float(r.mean()) if len(r) else 0.0,
        app_precision=float(app["tp"].sum() / max(app["pred"].sum(), 1)),
        app_recall=float(app["tp"].sum() / max(app["truth"].sum(), 1)),
        per_class=per_class, seconds=round(seconds, 1),
    )


# --------------------------------------------------------------------------- reference + report
def model_card_for(models_dir: Path, fp32_file: str, size: int) -> dict | None:
    """Test metrics from the notebook's model card, found via the weights path in export_models.py's manifest.

    Notebooks 01/02 store them as metrics["test"] (scored at the training size); notebook 03 as
    metrics["India/test@416"], with the size it was scored at. The entry at the ONNX input size wins.
    """
    manifest = models_dir / "manifest.json"
    if not manifest.exists():
        return None
    entry = next((m for m in json.loads(manifest.read_text())["models"] if m["file"] == fp32_file), None)
    if not entry or not entry.get("weights") or not Path(entry["weights"]).is_absolute():
        return None
    weights = Path(entry["weights"])
    card = weights.with_name(weights.stem.removesuffix("_best") + "_model_card.json")
    if not card.exists():
        return None
    data = json.loads(card.read_text())
    trained = data["input_dimensions"][-1]
    tests = [
        (v.get("imgsz", trained), v) for k, v in data.get("metrics", {}).items()
        if k == "test" or k.split("@")[0].endswith("/test")
    ]
    if not tests:
        return None
    imgsz, test = next(((s, t) for s, t in tests if s == size), tests[0])
    return dict(card=str(card), imgsz=imgsz, test=test)


def pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def class_mean(per_class: dict, key: str, classes: list[str]) -> float:
    return sum(per_class.get(c, {}).get(key, 0.0) for c in classes) / max(len(classes), 1)


def report(name: str, fp32: dict, int8: dict | None, ref: dict | None, max_drop: float) -> dict:
    print(f"\n=== {name}  ({fp32['images']} test images, {fp32['boxes']} truth boxes; scores in %)")
    cols = ["FP32", "INT8", "change"] if int8 else ["FP32"]
    print(f"{'':44}" + "".join(f"{c:>9}" for c in cols))
    # Classes with enough test boxes for a stable score. A class with 5 boxes (D10) can move its AP by 10+ points
    # when one box is found or missed, which shifts a 4-class mean by 2.5+ points: enough to flip the D10 verdict.
    solid = [c for c, v in fp32["per_class"].items() if v["boxes"] >= FEW_BOXES] or list(fp32["per_class"])
    for r in (fp32, int8):
        if r:
            r["solid_classes"] = solid
            r["solid_map50"] = class_mean(r["per_class"], "map50", solid)
            r["solid_map50_95"] = class_mean(r["per_class"], "map50_95", solid)

    def line(label: str, key: str, src: str = "") -> None:
        a = fp32[key] if not src else fp32["per_class"].get(src, {}).get(key, 0.0)
        cells = [pct(a)]
        if int8:
            b = int8[key] if not src else int8["per_class"].get(src, {}).get(key, 0.0)
            cells += [pct(b), f"{round(100 * (b - a), 1) + 0.0:+5.1f}"]  # + 0.0 avoids "-0.0"
        print(f"{label:44}" + "".join(f"{c:>9}" for c in cells))

    line("mAP50, all classes", "map50")
    line("mAP50-95, all classes", "map50_95")
    line(f"mAP50, {'/'.join(solid)} (>= {FEW_BOXES} boxes each)", "solid_map50")
    line(f"mAP50-95, {'/'.join(solid)}", "solid_map50_95")
    line("precision at app settings", "app_precision")
    line("recall at app settings", "app_recall")
    for c, v in fp32["per_class"].items():
        note = " (few boxes: noisy)" if v["boxes"] < FEW_BOXES else ""
        line(f"  {c} AP50, {v['boxes']} boxes{note}", "map50", c)
    for c, v in fp32["per_class"].items():
        line(f"  {c} recall at app settings", "app_recall", c)
    print(f"App settings = conf {APP_CONF}, NMS IoU {APP_IOU}, a hit needs IoU >= 0.5 with a same-class truth box.")

    result = dict(model=name, fp32=fp32, int8=int8, reference=ref)
    if ref:
        t = ref["test"]
        ref_solid = class_mean(t["per_class"], "map50", solid)
        gap = 100 * (fp32["solid_map50"] - ref_solid)
        print(f"PyTorch test numbers from {Path(ref['card']).name} ({ref['imgsz']} px): mAP50 {pct(t['map50'])} "
              f"(all classes), {pct(ref_solid)} ({'/'.join(solid)}); FP32 ONNX differs by {gap:+.1f} points on "
              f"{'/'.join(solid)}"
              + ("" if abs(gap) <= 2.5 or ref["imgsz"] != fp32["input_size"] else "  <- larger than expected, check the export"))
        print("  Gaps up to about 2.5 points have been seen (YOLO26n) even though export_models.py found FP32 ONNX and "
              "PyTorch identical on the same images; a bigger gap means the export is wrong.")
        if ref["imgsz"] != fp32["input_size"]:
            print(f"  (model trained and tested at {ref['imgsz']} px, ONNX runs at {fp32['input_size']} px: not comparable)")
    if int8:
        drops = {k: round(100 * (fp32[f"solid_{k}"] - int8[f"solid_{k}"]), 2) + 0.0 for k in ("map50", "map50_95")}
        passed = all(d <= max_drop for d in drops.values())
        result["d10"] = dict(max_drop_points=max_drop, classes=solid, drop_points=drops, passed=passed)
        print(f"D10 check on {'/'.join(solid)}: INT8 loses {drops['map50']:.1f} mAP50 and {drops['map50_95']:.1f} "
              f"mAP50-95 points (limit {max_drop:.1f}) -> {'PASS: keep INT8' if passed else 'FAIL: INT8 loses too much (see D10)'}")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", type=Path, required=True, help="folder with images/, labels/ and classes.txt")
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="ONNX files from export_models.py")
    ap.add_argument("--only", nargs="+", help="evaluate only these model names, e.g. rdd_yolo11n_640")
    ap.add_argument("--max-drop", type=float, default=2.0, help="allowed INT8 loss in mAP points (D10)")
    ap.add_argument("--limit", type=int, help="use only the first N test images (quick try-out)")
    args = ap.parse_args()
    test_dir, models_dir = args.test_dir.expanduser().resolve(), args.models_dir.expanduser().resolve()

    classes, samples = load_test_set(test_dir, args.limit)
    pairs = []
    for fp32 in sorted(models_dir.glob("*_fp32.onnx")):
        name = fp32.name.removesuffix("_fp32.onnx")
        if args.only and name not in args.only:
            continue
        int8 = fp32.with_name(f"{name}_int8.onnx")
        pairs.append((name, fp32, int8 if int8.exists() else None))
    if not pairs:
        raise SystemExit(f"No *_fp32.onnx models in {models_dir}")
    print(f"Test set: {test_dir} ({len(samples)} images, classes {classes})")

    results = []
    for name, fp32_path, int8_path in pairs:
        print(f"Scoring {fp32_path.name}" + (f" and {int8_path.name}" if int8_path else "") + " ...", flush=True)
        fp32 = evaluate(fp32_path, samples, classes)
        int8 = evaluate(int8_path, samples, classes) if int8_path else None
        results.append(report(name, fp32, int8, model_card_for(models_dir, fp32_path.name, fp32["input_size"]), args.max_drop))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"int8_vs_fp32_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(), test_dir=str(test_dir), images=len(samples),
        classes=classes, limit=args.limit, map_settings=dict(conf=MAP_CONF, iou=MAP_IOU, max_det=MAP_MAX_DET),
        app_settings=dict(conf=APP_CONF, iou=APP_IOU), onnxruntime=ort.__version__, results=results,
    ), indent=2))
    print(f"\nReport -> {out}")
    if args.limit:
        print(f"Only {args.limit} images were used: do not use these numbers for D10.")
    return 1 if any(r.get("d10") and not r["d10"]["passed"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
