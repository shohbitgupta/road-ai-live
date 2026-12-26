#!/usr/bin/env python3
"""Score a phone ONNX model on labelled field outings (ml/labelling): how it does on our own roads.

The truth is the full label set (labelled/labels/<id>.txt) on the original frames, not the greyed train_4cls
copies, so the model sees what the phone camera saw. Frames marked skipped are left out.

How boxes are scored:
  * The model's classes (D00, D10, D20, D40) are scored as in evaluate_onnx.py: AP at conf 0.001, and
    precision and recall at the app's settings (conf 0.25, NMS IoU 0.45, a hit needs IoU >= 0.5 with a
    same-class truth box).
  * A model box that matches no truth box and lies mostly (half its area or more) on damage the model has
    no class for (open_gap, broken_area, uneven_patch) or on an `ignore` area is left out: neither right nor
    wrong. Finding a pothole inside a large broken area is not a mistake.
  * "Noticed": a labelled damage area (any class, including broken_area, open_gap, uneven_patch) counts as
    noticed when the centre of some app box, of any class, lies inside it. This is what an inspector cares
    about: did the phone flag the damaged spot at all.
  * Other app boxes are sorted by where their centre lies: on damage but the wrong class or a loose box, on a
    speed breaker, on a person, or on plain road (a false alarm).
  * A sweep over confidence thresholds shows what lowering or raising the app's 0.25 would do.

Results are shown per outing, per kind (photo or video frame) and per condition, with box counts: groups with
few boxes are noisy.

Usage (from the repo root):
    ml/.venv/bin/python -I ml/eval/evaluate_field.py ~/Downloads/roadai_field/whatsapp_2026-12-25 \
        ~/Downloads/roadai_field/whatsapp_tiles_2026-12-25 [--model path/to/model.onnx]

The report (JSON, with every app box per frame) is written next to the outings, in <outings' parent>/eval/,
because it names private frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("ml/eval", "ml/speed_check", "ml/labelling"):  # explicit, so it also works under python -I
    sys.path.insert(0, str(REPO_ROOT / _sub))
from evaluate_onnx import (APP_CONF, APP_IOU, DEFAULT_MODELS_DIR, FEW_BOXES, IOU_THRESHOLDS,  # noqa: E402
                           ap_per_class, correct_for, map_detections, to_original)
from export_models import decode, letterbox  # noqa: E402
from roadai_labels import CODES, GREY_FOR_4CLS, IGNORE, TRAINED  # noqa: E402

DEFAULT_MODEL = DEFAULT_MODELS_DIR / "rdd_yolo11n_416_fp32.onnx"  # the camera app's model (mobile/app)
LEFT_OUT_COVERAGE = 0.5  # an unmatched box at least this much on unscored areas is left out
DAMAGE = TRAINED + [c for c in GREY_FOR_4CLS if c != IGNORE]  # areas that count for "noticed"
SWEEP = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
STATUSES = ["correct", "left_out", "wrong_class_or_loose", "partly_on_other_damage", "on_speed_breaker",
            "on_person", "false_alarm"]


# --------------------------------------------------------------------------- data
def load_outing(folder: Path) -> list[dict]:
    labels = json.loads((folder / "labelled" / "labels.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    items = {it["id"]: it for it in manifest["items"]}
    frames = []
    for fid, f in sorted(labels["frames"].items()):
        if f["status"] != "labelled":
            continue
        rows = [line.split() for line in (folder / "labelled" / "labels" / f"{fid}.txt").read_text().splitlines()
                if line.strip()]
        frames.append(dict(
            id=fid, outing=folder.name, kind=items[fid]["kind"], conditions=f.get("conditions", []),
            image=folder / items[fid]["file"], rows=[(CODES[int(r[0])], *map(float, r[1:])) for r in rows],
        ))
    return frames


def to_pixels(rows: list[tuple], codes: list[str], w: int, h: int) -> tuple[np.ndarray, list[str]]:
    picked = [r for r in rows if r[0] in codes]
    boxes = np.array([[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                      for _, cx, cy, bw, bh in picked], np.float32).reshape(-1, 4)
    return boxes, [r[0] for r in picked]


def area_table(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    """Summed-area table of the union of boxes, to measure how much of any box lies on them."""
    mask = np.zeros((h, w), np.int32)
    for x1, y1, x2, y2 in boxes.round().astype(int):
        mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = 1
    return np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def coverage(table: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    h, w = table.shape[0] - 1, table.shape[1] - 1
    b = boxes[:, :4].round().astype(int)
    x1, x2 = b[:, 0].clip(0, w), b[:, 2].clip(0, w)
    y1, y2 = b[:, 1].clip(0, h), b[:, 3].clip(0, h)
    inside = table[y2, x2] - table[y1, x2] - table[y2, x1] + table[y1, x1]
    return inside / np.maximum((x2 - x1) * (y2 - y1), 1)


def centres_in(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """boxes x regions, True where the box centre lies inside the region."""
    if not len(boxes) or not len(regions):
        return np.zeros((len(boxes), len(regions)), bool)
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    return ((cx[:, None] >= regions[None, :, 0]) & (cx[:, None] <= regions[None, :, 2])
            & (cy[:, None] >= regions[None, :, 1]) & (cy[:, None] <= regions[None, :, 3]))


# --------------------------------------------------------------------------- scoring
def app_status(dets: np.ndarray, ctx: dict) -> list[str]:
    """Where each app box (sorted by descending score) lands; see the module docstring."""
    if not len(dets):
        return []
    hit = correct_for(dets, ctx["gt_boxes"], ctx["gt_cls"], IOU_THRESHOLDS[:1])[:, 0]
    cov = coverage(ctx["grey_table"], dets)
    where = {name: centres_in(dets, boxes).any(1) for name, boxes in ctx["zones"].items()}
    out = []
    for i in range(len(dets)):
        if hit[i]:
            out.append("correct")
        elif cov[i] >= LEFT_OUT_COVERAGE:
            out.append("left_out")
        elif where["trained"][i]:
            out.append("wrong_class_or_loose")
        elif where["grey"][i]:
            out.append("partly_on_other_damage")
        elif where["speed_breaker"][i]:
            out.append("on_speed_breaker")
        elif where["human"][i]:
            out.append("on_person")
        else:
            out.append("false_alarm")
    return out


def app_counts(dets: np.ndarray, status: list[str], ctx: dict) -> dict:
    cls = dets[:, 5].astype(int) if len(dets) else np.zeros(0, int)
    noticed = centres_in(dets, ctx["damage_boxes"]).any(0) if len(dets) else np.zeros(len(ctx["damage_boxes"]), bool)
    return dict(
        status=Counter(status),
        correct=Counter(int(c) for c, s in zip(cls, status) if s == "correct"),
        scored=Counter(int(c) for c, s in zip(cls, status) if s != "left_out"),
        truth=Counter(int(c) for c in ctx["gt_cls"]),
        regions=Counter(ctx["damage_codes"]),
        noticed=Counter(c for c, n in zip(ctx["damage_codes"], noticed) if n),
        damage_frame=bool(len(ctx["damage_boxes"])), frame_noticed=bool(noticed.any()),
        clean_frame=not len(ctx["damage_boxes"]) and not ctx["has_ignore"],
        any_box=bool(len(dets)), false_alarms=status.count("false_alarm"),
    )


def add(total: dict, c: dict) -> None:
    for k, v in c.items():
        if isinstance(v, Counter):
            total.setdefault(k, Counter()).update(v)
        else:
            total[k] = total.get(k, 0) + int(v)


def ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def evaluate(model_path: Path, frames: list[dict]) -> dict:
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    size = int(inp.shape[2])
    stats = {k: [] for k in ("tp", "conf", "pred_cls", "target_cls")}
    sweep = {t: {} for t in SWEEP}
    groups: dict[str, dict] = defaultdict(dict)
    per_frame = []
    for f in frames:
        img = cv2.imread(str(f["image"]))
        h, w = img.shape[:2]
        gt_boxes, gt_codes = to_pixels(f["rows"], TRAINED, w, h)
        grey_boxes, _ = to_pixels(f["rows"], GREY_FOR_4CLS, w, h)
        damage_boxes, damage_codes = to_pixels(f["rows"], DAMAGE, w, h)
        ctx = dict(
            gt_boxes=gt_boxes, gt_cls=np.array([TRAINED.index(c) for c in gt_codes], int),
            grey_table=area_table(grey_boxes, w, h), damage_boxes=damage_boxes, damage_codes=damage_codes,
            has_ignore=any(r[0] == IGNORE for r in f["rows"]),
            zones=dict(trained=gt_boxes, grey=grey_boxes,
                       speed_breaker=to_pixels(f["rows"], ["speed_breaker"], w, h)[0],
                       human=to_pixels(f["rows"], ["human"], w, h)[0]),
        )
        output = session.run(None, {inp.name: letterbox(img, size)})[0]

        dets = to_original(map_detections(output), w, h, size)
        correct = correct_for(dets, gt_boxes, ctx["gt_cls"], IOU_THRESHOLDS)
        keep = correct[:, 0] | (coverage(ctx["grey_table"], dets) < LEFT_OUT_COVERAGE) if len(dets) else np.zeros(0, bool)
        stats["tp"].append(correct[keep])
        stats["conf"].append(dets[keep, 4])
        stats["pred_cls"].append(dets[keep, 5])
        stats["target_cls"].append(ctx["gt_cls"])

        for t in SWEEP:
            d = to_original(decode(output, t, APP_IOU), w, h, size)
            d = d[d[:, 4].argsort()[::-1]]
            status = app_status(d, ctx)
            counts = app_counts(d, status, ctx)
            add(sweep[t], counts)
            if t == APP_CONF:
                for g in ["all", f"outing: {f['outing']}", f"kind: {f['kind']}"] + [f"condition: {c}" for c in f["conditions"]]:
                    add(groups[g], counts | {"frames": 1})
                per_frame.append(dict(
                    id=f["id"], outing=f["outing"], kind=f["kind"], conditions=f["conditions"], size=[w, h],
                    boxes=[dict(cls=TRAINED[int(b[5])], score=round(float(b[4]), 3),
                                xyxy=[round(float(v), 1) for v in b[:4]], status=s) for b, s in zip(d, status)],
                    regions=int(len(damage_boxes)), noticed=int(sum(counts["noticed"].values())),
                ))

    tp, conf, pred_cls, target_cls = (np.concatenate(stats[k], 0) for k in ("tp", "conf", "pred_cls", "target_cls"))
    per_class = {}
    if len(target_cls):
        *_, p, r, _, ap, ap_cls, _, _, _, _, _ = ap_per_class(tp, conf, pred_cls, target_cls, names=dict(enumerate(TRAINED)))
        n_truth = np.bincount(target_cls.astype(int), minlength=len(TRAINED))
        per_class = {TRAINED[c]: dict(boxes=int(n_truth[c]), ap50=float(ap[i, 0]), ap50_95=float(ap[i].mean()))
                     for i, c in enumerate(ap_cls)}
    return dict(file=model_path.name, sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(), input_size=size,
                frames=len(frames), per_class=per_class, sweep=sweep, groups=dict(groups), per_frame=per_frame)


# --------------------------------------------------------------------------- report
def pct(x: float | None) -> str:
    return "    -" if x is None else f"{100 * x:5.1f}"


def summary(c: dict) -> dict:
    """Headline numbers from summed counts."""
    d40 = TRAINED.index("D40")
    st = c.get("status", Counter())
    scored = sum(c.get("scored", Counter()).values())
    return dict(
        precision=ratio(st["correct"], scored), recall=ratio(st["correct"], sum(c.get("truth", Counter()).values())),
        d40_precision=ratio(c.get("correct", Counter())[d40], c.get("scored", Counter())[d40]),
        d40_recall=ratio(c.get("correct", Counter())[d40], c.get("truth", Counter())[d40]),
        d40_truth=c.get("truth", Counter())[d40],
        noticed=ratio(sum(c.get("noticed", Counter()).values()), sum(c.get("regions", Counter()).values())),
        frames_noticed=ratio(c.get("frame_noticed", 0), c.get("damage_frame", 0)),
        false_alarms=st["false_alarm"],
    )


def report(r: dict) -> None:
    app = r["sweep"][APP_CONF]
    n = r["frames"]
    print(f"\n=== {r['file']} ({r['input_size']} px) on {n} labelled field frames; scores in %")
    print("\nModel classes (AP at conf 0.001; unmatched boxes mostly on unscored damage left out):")
    for c, v in r["per_class"].items():
        note = "" if v["boxes"] >= FEW_BOXES else "   (few boxes: noisy)"
        i = TRAINED.index(c)
        print(f"  {c}: {v['boxes']:3d} boxes  AP50 {pct(v['ap50'])}  AP50-95 {pct(v['ap50_95'])}  "
              f"app precision {pct(ratio(app['correct'][i], app['scored'][i]))}  "
              f"recall {pct(ratio(app['correct'][i], app['truth'][i]))}{note}")

    print(f"\nAt the app's settings (conf {APP_CONF}, NMS IoU {APP_IOU}):")
    s = summary(app)
    print(f"  precision {pct(s['precision'])}, recall {pct(s['recall'])} over all model classes")
    print("  Damaged areas noticed (an app box centred on it, any class):")
    for code in DAMAGE:
        if app["regions"][code]:
            print(f"    {code:14} {app['noticed'][code]:3d} of {app['regions'][code]:3d}  {pct(ratio(app['noticed'][code], app['regions'][code]))}")
    print(f"  Frames with damage where at least one damaged area was noticed: {app['frame_noticed']} of "
          f"{app['damage_frame']} ({pct(ratio(app['frame_noticed'], app['damage_frame'])).strip()})")
    clean = sum(1 for f in r["per_frame"] if f["regions"] == 0)
    print(f"  Frames with no damage labelled: {clean}")
    boxes = sum(app["status"].values())
    print(f"  App boxes: {boxes}, {boxes / max(n, 1):.1f} per frame")
    for k in STATUSES:
        print(f"    {k:24} {app['status'][k]:4d}")

    print("\nConfidence sweep (the app uses 0.25):")
    print(f"  {'conf':>5} {'boxes/frame':>12} {'D40 prec':>9} {'D40 rec':>8} {'areas noticed':>14} {'false alarms/frame':>19}")
    for t, c in r["sweep"].items():
        s = summary(c)
        print(f"  {t:5.2f} {sum(c['status'].values()) / max(n, 1):12.1f} {pct(s['d40_precision']):>9} "
              f"{pct(s['d40_recall']):>8} {pct(s['noticed']):>14} {s['false_alarms'] / max(n, 1):19.2f}")

    print("\nBy group, at the app's settings (D40 = potholes):")
    print(f"  {'group':34} {'frames':>6} {'D40 boxes':>9} {'D40 prec':>9} {'D40 rec':>8} {'areas noticed':>14} {'false alarms':>13}")
    for g, c in sorted(r["groups"].items(), key=lambda kv: (kv[0] != "all", kv[0])):
        s = summary(c)
        print(f"  {g:34} {c['frames']:6d} {s['d40_truth']:9d} {pct(s['d40_precision']):>9} {pct(s['d40_recall']):>8} "
              f"{pct(s['noticed']):>14} {s['false_alarms']:13d}")
    print(f"  Groups with fewer than {FEW_BOXES} D40 boxes are noisy.")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [jsonable(v) for v in x]
    return x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outings", nargs="+", type=Path, help="outing folders made by ml/labelling, after export_labels.py")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"ONNX model (default: {DEFAULT_MODEL.name})")
    ap.add_argument("--out", type=Path, help="report file (default: <outings' parent>/eval/field_test_<model>_<time>.json)")
    args = ap.parse_args()
    outings = [o.expanduser().resolve() for o in args.outings]
    model = args.model.expanduser().resolve()

    frames = [f for o in outings for f in load_outing(o)]
    if not frames:
        raise SystemExit("No labelled frames in these outings")
    print(f"Outings: {', '.join(o.name for o in outings)} ({len(frames)} labelled frames)")
    result = evaluate(model, frames)
    report(result)

    out = args.out or outings[0].parent / "eval" / f"field_test_{model.stem}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jsonable(dict(
        created_utc=datetime.now(timezone.utc).isoformat(), outings=[str(o) for o in outings], model=str(model),
        app_settings=dict(conf=APP_CONF, iou=APP_IOU), left_out_coverage=LEFT_OUT_COVERAGE,
        onnxruntime=ort.__version__, summary=summary(result["sweep"][APP_CONF]), **result,
    )), indent=1))
    print(f"\nReport -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
