#!/usr/bin/env python3
"""Pack labelled field outings into one zip for training on Colab (notebook 03), with people blurred.

It takes each outing's labelled/train_4cls/ frames, which export_labels.py writes: D00-D40 labels only, and areas
the model has no class for already painted grey. Every box labelled `human` is pixelated and blurred, so
faces cannot be read. Number plates are not labelled, so they are not blurred unless you say where: blur an
area with --blur <frame id>=x1,y1,x2,y2 (percent of the image, as in Label Studio), or leave the frame out
with --exclude.

Zip layout:
    manifest.json                    schema roadai.field_pack.v1: outings, frames, conditions, box counts
    field/<outing>/images/<id>.jpg
    field/<outing>/labels/<id>.txt   YOLO, classes D00 D10 D20 D40 (an empty file: no damage the model knows)

Usage (from the repo root):
    ml/.venv/bin/python ml/labelling/pack_field_data.py ~/Downloads/roadai_field/whatsapp_2026-12-25 \
        ~/Downloads/roadai_field/whatsapp_tiles_2026-12-25 [--blur <id>=x1,y1,x2,y2 ...] [--exclude <id> ...]

The zip is written to <outings' parent>/upload/ unless --out says otherwise. Upload it to Google Drive yourself;
nothing here sends it anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roadai_labels import CLASS_ID, TRAINED  # noqa: E402

SCHEMA = "roadai.field_pack.v1"
BLUR_LABELS = ["human"]
BLUR_PAD = 0.05          # widen each box by 5% of its size on every side: hand-drawn boxes are often tight
JPEG_QUALITY = 95


class PackError(Exception):
    pass


def yolo_rects(text: str, class_ids: set[int], w: int, h: int, pad: float = 0.0) -> list[tuple[int, int, int, int]]:
    rects = []
    for line in text.splitlines():
        if not line.strip():
            continue
        c, cx, cy, bw, bh = line.split()
        if int(c) not in class_ids:
            continue
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        px, py = bw * (0.5 + pad), bh * (0.5 + pad)
        x1, y1 = max(int(cx - px), 0), max(int(cy - py), 0)
        x2, y2 = min(int(cx + px + 0.999), w), min(int(cy + py + 0.999), h)
        if x2 > x1 and y2 > y1:
            rects.append((x1, y1, x2, y2))
    return rects


def blur(im: Image.Image, rects: list[tuple[int, int, int, int]]) -> None:
    """Pixelate, then blur, each rectangle in place: coarse enough that a face cannot be read."""
    for x1, y1, x2, y2 in rects:
        w, h = x2 - x1, y2 - y1
        block = max(8, min(w, h) // 8)
        small = im.crop((x1, y1, x2, y2)).resize((max(1, w // block), max(1, h // block)), Image.BILINEAR)
        im.paste(small.resize((w, h), Image.NEAREST).filter(ImageFilter.GaussianBlur(block / 2)), (x1, y1))


def overlaps(a: tuple, b: tuple) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def parse_blur(specs: list[str]) -> dict[str, list[tuple[float, float, float, float]]]:
    """'<frame id>=x1,y1,x2,y2' in percent -> {frame id: [(x1, y1, x2, y2), ...]}."""
    out: dict[str, list] = {}
    for spec in specs:
        fid, _, box = spec.partition("=")
        try:
            x1, y1, x2, y2 = (float(v) for v in box.split(","))
        except ValueError:
            raise PackError(f"--blur {spec!r}: expected <frame id>=x1,y1,x2,y2 in percent") from None
        if not fid or not (0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 100):
            raise PackError(f"--blur {spec!r}: expected <frame id>=x1,y1,x2,y2 with 0 <= x1 < x2 <= 100")
        out.setdefault(fid, []).append((x1, y1, x2, y2))
    return out


def pack(outings: list[Path], out: Path, exclude: set[str] = frozenset(),
         extra_blur: dict[str, list[tuple]] | None = None) -> dict:
    blur_ids = {CLASS_ID[c] for c in BLUR_LABELS}
    extra_blur = extra_blur or {}
    frames, per_outing, warnings, excluded, blurred_extra = [], {}, [], [], set()
    tmp = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for folder in outings:
                labelled = folder / "labelled"
                if not (labelled / "labels.json").exists():
                    raise PackError(f"{folder}: no labelled/labels.json; run export_labels.py first")
                summary = json.loads((labelled / "labels.json").read_text())
                name = summary.get("outing") or folder.name
                if name != folder.name:
                    raise PackError(f"{folder}: labels.json is for outing {name!r}")
                kind = {it["id"]: it.get("kind", "?") for it in json.loads((folder / "manifest.json").read_text())["items"]}
                stats = dict(frames=0, background_frames=0, boxes=Counter(), people_blurred=0, kinds=Counter(),
                             conditions=Counter())
                for fid, f in sorted(summary["frames"].items()):
                    if f["status"] != "labelled":
                        continue
                    if fid in exclude:
                        excluded.append(fid)
                        continue
                    src = labelled / "train_4cls" / "images" / f"{fid}.jpg"
                    label_text = (labelled / "train_4cls" / "labels" / f"{fid}.txt").read_text()
                    classes = [int(line.split()[0]) for line in label_text.splitlines() if line.strip()]
                    if any(c >= len(TRAINED) for c in classes):
                        raise PackError(f"{name}/{fid}: train_4cls label with a class outside {TRAINED}")
                    full = (labelled / "labels" / f"{fid}.txt").read_text()
                    with Image.open(src) as im:
                        w, h = im.size
                        people = yolo_rects(full, blur_ids, w, h, BLUR_PAD)
                        extra = [(int(x1 * w / 100), int(y1 * h / 100), int(x2 * w / 100 + 0.999), int(y2 * h / 100 + 0.999))
                                 for x1, y1, x2, y2 in extra_blur.get(fid, [])]
                        if extra:
                            blurred_extra.add(fid)
                        if people or extra or im.getexif():
                            im = im.convert("RGB")
                            blur(im, people + extra)
                            buf = io.BytesIO()
                            im.save(buf, "JPEG", quality=JPEG_QUALITY)  # no EXIF is written
                            data = buf.getvalue()
                        else:
                            data = src.read_bytes()
                    trained = yolo_rects(label_text, set(range(len(TRAINED))), w, h)
                    if any(overlaps(p, t) for p in people + extra for t in trained):
                        warnings.append(f"{name}/{fid}: a blurred area overlaps a damage box, which is blurred there too")
                    z.writestr(f"field/{name}/images/{fid}.jpg", data)
                    z.writestr(f"field/{name}/labels/{fid}.txt", label_text)
                    boxes = Counter(TRAINED[c] for c in classes)
                    stats["frames"] += 1
                    stats["background_frames"] += not classes
                    stats["boxes"].update(boxes)
                    stats["people_blurred"] += len(people)
                    stats["kinds"][kind.get(fid, "?")] += 1
                    stats["conditions"].update(f.get("conditions", []))
                    frames.append(dict(outing=name, id=fid, kind=kind.get(fid, "?"), conditions=f.get("conditions", []),
                                       boxes=dict(sorted(boxes.items())), people_blurred=len(people),
                                       other_areas_blurred=len(extra),
                                       sha256=hashlib.sha256(data).hexdigest()))
                per_outing[name] = {k: dict(sorted(v.items())) if isinstance(v, Counter) else v for k, v in stats.items()}
            if not frames:
                raise PackError("no labelled frames to pack")
            if missing := exclude - set(excluded):
                warnings.append(f"--exclude ids not found among labelled frames: {', '.join(sorted(missing))}")
            if missing := extra_blur.keys() - blurred_extra:
                raise PackError(f"--blur ids not found among packed frames: {', '.join(sorted(missing))}")
            manifest = dict(
                schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                classes=TRAINED, blurred_labels=BLUR_LABELS, blur_pad=BLUR_PAD,
                not_blurred="number plates, except areas given with --blur",
                other_areas_blurred={fid: extra_blur[fid] for fid in sorted(blurred_extra)}, excluded_frames=sorted(excluded),
                outings=per_outing, frames=frames, warnings=warnings,
            )
            z.writestr("manifest.json", json.dumps(manifest, indent=1) + "\n")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outings", nargs="+", type=Path, help="outing folders, after export_labels.py")
    # extend: a repeated --blur or --exclude adds to the list instead of replacing it (a lost area is a plate left readable)
    ap.add_argument("--blur", action="extend", nargs="+", default=[], metavar="ID=X1,Y1,X2,Y2",
                    help="also blur this area of this frame (percent of the image), e.g. a number plate; "
                         "give several after one --blur or repeat --blur")
    ap.add_argument("--exclude", action="extend", nargs="+", default=[],
                    help="frame ids to leave out, e.g. a readable number plate")
    ap.add_argument("--out", type=Path, help="zip to write (default: <outings' parent>/upload/roadai_field_<date>.zip)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    outings = [o.expanduser().resolve() for o in args.outings]
    if len({o.name for o in outings}) != len(outings):
        print("error: the same outing is listed twice", file=sys.stderr)
        return 2
    out = (args.out.expanduser().resolve() if args.out
           else outings[0].parent / "upload" / f"roadai_field_{datetime.now():%Y%m%d}.zip")
    try:
        m = pack(outings, out, set(args.exclude), parse_blur(args.blur))
    except PackError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{'outing':28} {'frames':>6} {'no damage':>9} {'people blurred':>14}  boxes")
    for name, s in m["outings"].items():
        print(f"{name:28} {s['frames']:6d} {s['background_frames']:9d} {s['people_blurred']:14d}  "
              + ", ".join(f"{c} {n}" for c, n in s["boxes"].items()))
    if m["excluded_frames"]:
        print(f"Left out: {', '.join(m['excluded_frames'])}")
    for w in m["warnings"]:
        print(f"warning: {w}")
    if m["other_areas_blurred"]:
        print(f"Other areas blurred in: {', '.join(m['other_areas_blurred'])}")
    print(f"Number plates are blurred only where --blur says. Zip: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
