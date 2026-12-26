"""Turn a Label Studio export into YOLO labels for one prepared outing.

    ml/.venv/bin/python ml/labelling/export_labels.py \
        --export ~/Downloads/project-1-at-2026-12-26.json \
        --dataset ~/Downloads/roadai_field/whatsapp_2026-12-25

In Label Studio: Export -> JSON. The dataset folder is the one prepare_field_data.py wrote. Writes
<dataset>/labelled/:

    labels/<id>.txt       every box, every label id (classes.txt); the full record to keep
    classes.txt
    labels.json           per frame: labelled / skipped / not labelled, conditions, box counts
    train_4cls/           what the current 4-class model can use:
        labels/<id>.txt   D00, D10, D20, D40 only (ids 0-3)
        images/<id>.jpg   open gaps, large broken areas and "ignore" areas painted grey: the model has no
                          class for them, so it is neither rewarded nor punished there. Boxes it does learn
                          (a D40 inside a broken area) stay visible. Speed breakers and people are left as they
                          are and unlabelled, so the model learns they are not damage
        dataset.yaml      for Ultralytics; train, val and test all name images/, because one outing is one
                          group and goes wholly to training or wholly to testing (README.md)

Only frames with a submitted annotation are exported. Frames marked "skip: unusable", or finished with Label
Studio's own Skip button, are recorded as skipped in labels.json and left out of train_4cls. One Label Studio project can hold several outings: tasks from other
outings are passed over, so run this once per outing with the same export. The export file is read, never
trusted for paths: frames are found by their item id in the dataset's manifest.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from roadai_labels import (CLASS_ID, CODES, CONDITIONS, GREY_FOR_4CLS, IGNORE, SKIP, TRAINED,  # noqa: E402
                           ls_to_yolo, yolo_line)

IGNORE_GREY = (114, 114, 114)  # the colour Ultralytics pads images with
JPEG_QUALITY = 95
MIN_BOX_PX = 2                 # boxes thinner than this (after clipping) are slips of the mouse
DUPLICATE_IOU = 0.9            # a second box of the same label covering the same place is a repeat


class ExportError(Exception):
    pass


def latest_annotation(task: dict) -> dict | None:
    """The newest submitted annotation of a task; cancelled (skipped in the UI) ones do not count."""
    done = [a for a in task.get("annotations") or [] if not a.get("was_cancelled")]
    if not done:
        return None
    return max(done, key=lambda a: (a.get("updated_at") or a.get("created_at") or "", a.get("id") or 0))


def read_annotation(ann: dict) -> tuple[list[tuple[str, dict]], list[str], bool]:
    """(boxes as (code, LS value), conditions, skipped) from one annotation."""
    boxes, conditions, skipped = [], [], False
    for r in ann.get("result") or []:
        kind, value = r.get("type"), r.get("value") or {}
        if kind == "rectanglelabels":
            codes = value.get("rectanglelabels") or []
            if len(codes) != 1 or codes[0] not in CLASS_ID:
                raise ExportError(f"box with labels {codes}: expected one of {CODES}")
            if abs(value.get("rotation") or 0) > 0.01:
                raise ExportError("rotated box: the labelling interface does not allow rotation")
            boxes.append((codes[0], value))
        elif kind == "choices" and r.get("from_name") == "conditions":
            unknown = set(value.get("choices") or []) - set(CONDITIONS)
            if unknown:
                raise ExportError(f"unknown conditions {sorted(unknown)}")
            conditions += value.get("choices") or []
        elif kind == "choices" and r.get("from_name") == "frame":
            skipped = SKIP in (value.get("choices") or [])
    return boxes, sorted(set(conditions)), skipped


def pixel_rect(value: dict, width: int, height: int) -> tuple[int, int, int, int]:
    cx, cy, w, h = ls_to_yolo(value)
    return (round((cx - w / 2) * width), round((cy - h / 2) * height),
            round((cx + w / 2) * width), round((cy + h / 2) * height))


def iou(a: tuple, b: tuple) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlap(a: tuple, b: tuple) -> float:
    """Share of box a that lies inside box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def export(export_file: Path, dataset: Path) -> dict:
    manifest = json.loads((dataset / "manifest.json").read_text())
    items = {it["id"]: it for it in manifest["items"] if it["status"] == "to_label"}
    tasks = json.loads(export_file.read_text())
    if not isinstance(tasks, list):
        raise ExportError("expected Label Studio's JSON export (a list of tasks), not JSON-MIN or CSV")

    out = dataset / "labelled"
    if out.exists():
        shutil.rmtree(out)
    (out / "labels").mkdir(parents=True)
    (out / "train_4cls" / "images").mkdir(parents=True)
    (out / "train_4cls" / "labels").mkdir(parents=True)
    (out / "classes.txt").write_text("".join(f"{c}\n" for c in CODES))

    frames, warnings, seen = {}, [], set()
    counts = Counter()
    other_outings = Counter()
    for task in tasks:
        data = task.get("data") or {}
        if data.get("outing") != manifest.get("name"):
            other_outings[str(data.get("outing"))] += 1
            continue
        iid = data.get("item_id")
        if iid not in items:
            raise ExportError(f"task {task.get('id')}: item id {iid!r} is not in {dataset / 'manifest.json'}")
        if iid in seen:
            raise ExportError(f"item {iid} appears twice in the export: import tasks.json only once")
        seen.add(iid)
        it = items[iid]
        ann = latest_annotation(task)
        if ann is None:
            if any(a.get("was_cancelled") for a in task.get("annotations") or []):
                frames[iid] = dict(status="skipped", how="Label Studio Skip button")
                counts["skipped"] += 1
            else:
                frames[iid] = dict(status="not labelled")
                counts["not labelled"] += 1
            continue
        boxes, conditions, skipped = read_annotation(ann)
        if skipped:
            frames[iid] = dict(status="skipped", conditions=conditions)
            counts["skipped"] += 1
            continue

        w, h = it["width"], it["height"]
        kept, dropped, repeats = [], 0, 0
        for code, value in boxes:
            rect = pixel_rect(value, w, h)
            if rect[2] - rect[0] < MIN_BOX_PX or rect[3] - rect[1] < MIN_BOX_PX:
                dropped += 1
                continue
            if any(c == code and iou(rect, r) >= DUPLICATE_IOU for c, _, r in kept):
                repeats += 1
                continue
            kept.append((code, value, rect))
        if dropped:
            warnings.append(f"{iid}: {dropped} box(es) under {MIN_BOX_PX} px dropped")
        if repeats:
            warnings.append(f"{iid}: {repeats} repeated box(es) dropped (same label, same place)")

        (out / "labels" / f"{iid}.txt").write_text(
            "".join(yolo_line(CLASS_ID[c], *ls_to_yolo(v)) for c, v, _ in kept))

        grey_rects = [r for c, _, r in kept if c in GREY_FOR_4CLS]
        ignore_rects = [r for c, _, r in kept if c == IGNORE]
        trained = [(c, v, r) for c, v, r in kept if c in TRAINED]
        for c, _, r in trained:
            if any(overlap(r, g) > 0.5 for g in ignore_rects):
                warnings.append(f"{iid}: a {c} box is mostly inside an ignore area: check which one is right")
        src = dataset / "images" / f"{iid}.jpg"
        dst = out / "train_4cls" / "images" / f"{iid}.jpg"
        if grey_rects:
            with Image.open(src) as im:
                im = im.convert("RGB")
                original = im.copy()
                draw = ImageDraw.Draw(im)
                for r in grey_rects:
                    draw.rectangle((r[0], r[1], r[2] - 1, r[3] - 1), fill=IGNORE_GREY)
                for _, _, r in trained:  # what the model learns from stays visible, e.g. a D40 in a broken area
                    im.paste(original.crop(r), r[:2])
                im.save(dst, quality=JPEG_QUALITY)
        else:
            shutil.copyfile(src, dst)
        (out / "train_4cls" / "labels" / f"{iid}.txt").write_text(
            "".join(yolo_line(CLASS_ID[c], *ls_to_yolo(v)) for c, v, _ in trained))

        per_class = Counter(c for c, _, _ in kept)
        frames[iid] = dict(status="labelled", conditions=conditions, boxes=dict(sorted(per_class.items())),
                           background_for_4cls=not trained)
        counts["labelled"] += 1
        counts.update({f"box:{c}": n for c, n in per_class.items()})
        counts.update({f"condition:{c}": 1 for c in conditions})

    for iid in items.keys() - seen:  # Label Studio exports only labelled frames unless asked for all
        frames[iid] = dict(status="not labelled")
        counts["not labelled"] += 1

    (out / "train_4cls" / "dataset.yaml").write_text(
        "# One outing: use all of it for training or all of it for testing (ml/labelling/README.md).\n"
        f"path: {(out / 'train_4cls').resolve()}\n"
        "train: images\nval: images\ntest: images\n"
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(TRAINED)))

    summary = dict(
        schema="roadai.field_labels.v1",
        exported_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        outing=manifest.get("name"),
        source_export=export_file.name,
        classes=CODES,
        train_4cls_classes=TRAINED,
        counts=dict(sorted(counts.items())),
        tasks_from_other_outings=dict(sorted(other_outings.items())),
        warnings=warnings,
        frames=dict(sorted(frames.items())),
    )
    (out / "labels.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", type=Path, required=True, help="Label Studio export, JSON format")
    ap.add_argument("--dataset", type=Path, required=True, help="folder written by prepare_field_data.py")
    a = ap.parse_args(argv)
    try:
        s = export(a.export.expanduser(), a.dataset.expanduser())
    except ExportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    c = s["counts"]
    print(f"Labelled {c.get('labelled', 0)}, skipped {c.get('skipped', 0)}, "
          f"not labelled yet {c.get('not labelled', 0)}")
    print("Boxes: " + (", ".join(f"{k[4:]} {v}" for k, v in c.items() if k.startswith("box:")) or "none"))
    if s["tasks_from_other_outings"]:
        print("Passed over (other outings): " + ", ".join(f"{k} {v}" for k, v in s["tasks_from_other_outings"].items()))
    for w in s["warnings"]:
        print(f"warning: {w}")
    print(f"Output: {a.dataset.expanduser() / 'labelled'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
