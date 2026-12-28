"""Turn phone photos and videos into frames ready for labelling, with the model's boxes as starting labels.

    ml/.venv/bin/python ml/labelling/prepare_field_data.py --source ~/Downloads/data_set_whatsapp_roads \
        --name whatsapp_2026-12-25 --tags night

If the phone was turned while recording, part of a video is sideways: turn those frames upright with
--rotate <id>[@<from>-<to>]=cw|ccw|180, where <id> is the video's or photo's id (vid_20261228_225214, as in the
frame names) and <from>-<to> the seconds of video to turn. The model's starting boxes are made after turning.

Writes <out>/<name>/ (default out: ~/Downloads/roadai_field):

    images/<id>.jpg        frames to label: upright, metadata (EXIF, GPS) removed
    prelabels/<id>.txt     the model's boxes in YOLO format (a starting point, not truth)
    rejected/<id>.jpg      frames left out (too dark, too blurred, a repeat), with the reason in manifest.json
    classes.txt            label ids (ml/labelling/roadai_labels.py)
    manifest.json          every item: source file, time in the video, quality, starting boxes
    label_studio/          config.xml (labelling interface) and tasks.json (frames + starting boxes)
    preview.html           all frames with the model's boxes, to open in a browser

The source files are only read. Everything stays on this computer: frames can show people and number plates.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "edge"))

from roadai_labels import CODES, CONDITIONS, LABELS, label_config_xml, yolo_to_ls  # noqa: E402
from roadai_edge.detector import Detector  # noqa: E402
from roadai_edge.pipeline import DEFAULT_MODEL  # noqa: E402
from roadai_edge.records import stable_id, yolo_label  # noqa: E402

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".3gp", ".mkv", ".avi"}
UNSUPPORTED_EXT = {".heic", ".heif"}
DEFAULT_OUT = Path.home() / "Downloads" / "roadai_field"
JPEG_QUALITY = 95
MIN_BRIGHTNESS = 25        # mean grey level 0-255; below this the frame shows almost nothing
MIN_SHARPNESS = 8.0        # variance of the Laplacian at 640 px; below this, motion blur hides the surface
BLURRY_TAG_BELOW = 15.0    # kept, but pre-tagged "blurry" for the labeller to check
DUPLICATE_BITS = 3         # video frames whose 64-bit difference hash is this close to the last kept frame


# ------------------------------------------------------------------------------------------ helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def item_id(path: Path, kind: str) -> str:
    """Short readable id. WhatsApp names give img_20261225_202845_2; other names are slugged."""
    m = re.search(r"(\d{4})-(\d{2})-(\d{2}) at (\d{2})\.(\d{2})\.(\d{2})(?: \((\d+)\))?", path.stem)
    if m:
        base = "".join(m.groups()[:3]) + "_" + "".join(m.groups()[3:6]) + (f"_{m.group(7)}" if m.group(7) else "")
    else:
        base = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")[:40] or "file"
    return f"{'img' if kind == 'photo' else 'vid'}_{base}"


def quality(bgr: np.ndarray) -> tuple[float, float]:
    """(brightness, sharpness) on a copy scaled to 640 px, so photos and small videos compare."""
    h, w = bgr.shape[:2]
    s = 640 / max(h, w)
    small = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(grey.mean()), float(cv2.Laplacian(grey, cv2.CV_64F).var())


def dhash(bgr: np.ndarray) -> int:
    grey = cv2.cvtColor(cv2.resize(bgr, (9, 8), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    bits = (grey[:, 1:] > grey[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


ROTATIONS = {"cw": cv2.ROTATE_90_CLOCKWISE, "ccw": cv2.ROTATE_90_COUNTERCLOCKWISE, "180": cv2.ROTATE_180}
ROTATE_SPEC = re.compile(r"([a-z]+_[\w-]+?)(?:@(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?))?=(cw|ccw|180)")


def parse_rotate(specs: list[str]) -> list[tuple[str, float, float, str]]:
    """'vid_20261228_225214@14-42=cw' -> (id, from_s, to_s, direction). No time range: the whole file."""
    rules = []
    for spec in specs:
        m = ROTATE_SPEC.fullmatch(spec)
        if not m:
            raise ValueError(f"--rotate {spec!r}: expected <id>[@<from>-<to>]=cw|ccw|180, "
                             "e.g. vid_20261228_225214@14-42=cw")
        start, end = (float(m.group(2)), float(m.group(3))) if m.group(2) else (0.0, float("inf"))
        if start > end:
            raise ValueError(f"--rotate {spec!r}: the range starts after it ends")
        rules.append((m.group(1), start, end, m.group(4)))
    return rules


def rotation_for(rules: list[tuple[str, float, float, str]], file_id: str, offset_s: float | None) -> str | None:
    """The direction to turn one photo or video frame, or None. A later rule wins over an earlier one."""
    found = None
    for rid, start, end, direction in rules:
        if rid == file_id and (offset_s is None or start <= offset_s <= end):
            found = direction
    return found


def read_photo(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        upright = ImageOps.exif_transpose(im).convert("RGB")  # phone photos can be stored sideways
    return cv2.cvtColor(np.asarray(upright), cv2.COLOR_RGB2BGR)


def video_frames(path: Path, every_s: float):
    """Yield (offset_s, frame) on a fixed grid of video time, reading the video once from start to end."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    seq, next_due = 0, 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t <= 0 and seq:
                t = seq / fps  # some containers report no timestamps
            seq += 1
            if t + 0.5 / fps >= next_due:
                yield round(t, 3), frame
                next_due += every_s
                if t > next_due:  # a gap in the video: restart the grid
                    next_due = t + every_s
    finally:
        cap.release()


# ------------------------------------------------------------------------------------------ main work
def prepare(source: Path, out_root: Path, name: str, every_s: float, conf: float, tags: list[str],
            model: Path, rotate: list[str] | None = None) -> dict:
    rules = parse_rotate(rotate or [])
    out = out_root / name
    if out.exists():
        raise FileExistsError(f"{out} exists: choose another --name or delete it")
    for d in ("images", "prelabels", "rejected", "label_studio"):
        (out / d).mkdir(parents=True)

    detector = Detector(model, conf=conf, iou=0.45, max_det=300, threads=None)
    info = detector.info
    model_version_id = stable_id("model_version", info.sha256)
    files = sorted(p for p in source.rglob("*") if p.is_file() and not p.name.startswith("."))
    items, unsupported, ids = [], [], Counter()

    def unique(base: str) -> str:
        ids[base] += 1
        return base if ids[base] == 1 else f"{base}_{ids[base]}"

    def add(iid: str, kind: str, src: Path, src_sha: str, bgr: np.ndarray, offset_s, reject_reason: str | None,
            hash_: int, rotated: str | None = None) -> None:
        brightness, sharpness = quality(bgr)
        h, w = bgr.shape[:2]
        item = dict(id=iid, kind=kind, source=src.name, source_sha256=src_sha, offset_s=offset_s,
                    width=w, height=h, brightness=round(brightness, 1), sharpness=round(sharpness, 1),
                    outing=name, dhash=f"{hash_:016x}")
        if rotated:
            item["rotated"] = rotated
        if reject_reason is None and brightness < MIN_BRIGHTNESS:
            reject_reason = f"too dark (brightness {brightness:.0f} < {MIN_BRIGHTNESS})"
        if reject_reason is None and sharpness < MIN_SHARPNESS:
            reject_reason = f"too blurred (sharpness {sharpness:.1f} < {MIN_SHARPNESS:g})"
        params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        if reject_reason:
            cv2.imwrite(str(out / "rejected" / f"{iid}.jpg"), bgr, params)
            item.update(status="rejected", reason=reject_reason, file=f"rejected/{iid}.jpg")
        else:
            cv2.imwrite(str(out / "images" / f"{iid}.jpg"), bgr, params)  # no EXIF: GPS and dates are not copied
            det = detector.detect(bgr)
            (out / "prelabels" / f"{iid}.txt").write_text(yolo_label(det.boxes, det.classes, w, h))
            boxes = [dict(code=info.class_names[int(c)], score=round(float(s), 3),
                          xyxy=[round(float(v), 1) for v in b]) for b, s, c in zip(det.boxes, det.scores, det.classes)]
            item.update(status="to_label", file=f"images/{iid}.jpg", prelabel=f"prelabels/{iid}.txt",
                        model_boxes=boxes, suggested_conditions=sorted(set(tags) | ({"blurry"} if sharpness < BLURRY_TAG_BELOW else set())))
        items.append(item)

    photos, videos = [], []
    for path in files:
        ext = path.suffix.lower()
        if ext in UNSUPPORTED_EXT:
            unsupported.append(f"{path.name}: HEIC photos are not read; turn off 'High efficiency pictures' or convert to JPEG")
        elif ext in PHOTO_EXT:
            photos.append(path)
        elif ext in VIDEO_EXT:
            videos.append(path)
        elif ext not in {".txt", ".json"}:
            unsupported.append(f"{path.name}: not a photo or video")

    # Photos. WhatsApp removes when and where a photo was taken, so photos cannot be grouped by place: the
    # whole outing is one group, and a train/test split must keep it on one side.
    used_ids = set()
    for path in photos:
        bgr, file_id = read_photo(path), item_id(path, "photo")
        rot = rotation_for(rules, file_id, None)
        if rot:
            bgr = cv2.rotate(bgr, ROTATIONS[rot])
            used_ids.add(file_id)
        add(unique(file_id), "photo", path, sha256_file(path), bgr, None, None, dhash(bgr), rot)

    # Videos: one frame every `every_s` seconds; repeats of the last kept frame (bike stopped) are left out
    for path in videos:
        sha = sha256_file(path)
        base = item_id(path, "video")
        last_kept = None
        for offset, frame in video_frames(path, every_s):
            rot = rotation_for(rules, base, offset)
            if rot:
                frame = cv2.rotate(frame, ROTATIONS[rot])
                used_ids.add(base)
            hash_ = dhash(frame)
            repeat = last_kept is not None and hamming(hash_, last_kept) <= DUPLICATE_BITS
            add(unique(f"{base}_t{offset:06.1f}s"), "video_frame", path, sha, frame, offset,
                "repeat of the previous kept frame" if repeat else None, hash_, rot)
            if items[-1]["status"] == "to_label":
                last_kept = hash_

    (out / "classes.txt").write_text("".join(f"{c}\n" for c in CODES))
    kept = [i for i in items if i["status"] == "to_label"]
    write_label_studio(out, name, kept, info, model_version_id)
    manifest = dict(
        schema="roadai.field_dataset.v1",
        name=name,
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source_folder=source.name,
        settings=dict(video_every_s=every_s, min_brightness=MIN_BRIGHTNESS, min_sharpness=MIN_SHARPNESS,
                      duplicate_bits=DUPLICATE_BITS, jpeg_quality=JPEG_QUALITY, tags=tags, rotate=rotate or []),
        split_rule="one outing is one group: put all of it in training or all of it in testing",
        prelabel_model=dict(file=Path(model).name, sha256=info.sha256, model_version_id=model_version_id,
                            input_size=info.input_size, confidence_threshold=conf, classes=info.class_names),
        labels=[dict(id=i, code=c, name=n, hint=h) for i, (c, n, _, h) in enumerate(LABELS)],
        conditions=CONDITIONS,
        unsupported=unsupported,
        unused_rotate=sorted({r[0] for r in rules} - used_ids),
        counts=dict(
            sources=len({i["source"] for i in items}),
            to_label=len(kept),
            rejected=Counter(i["reason"].split(" (")[0] for i in items if i["status"] == "rejected"),
            by_kind={k: Counter(i["status"] for i in items if i["kind"] == k) for k in ("photo", "video_frame")},
            model_boxes=Counter(b["code"] for i in kept for b in i["model_boxes"]),
            frames_with_model_boxes=sum(bool(i["model_boxes"]) for i in kept),
            rotated=sum(bool(i.get("rotated")) for i in items),
        ),
        items=items,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    write_preview(out, manifest)
    return manifest


def write_label_studio(out: Path, name: str, kept: list[dict], info, model_version_id: str) -> None:
    (out / "label_studio" / "config.xml").write_text(label_config_xml())
    tasks = []
    for it in kept:
        result = []
        for n, b in enumerate(it["model_boxes"]):
            x1, y1, x2, y2 = b["xyxy"]
            w, h = it["width"], it["height"]
            value = yolo_to_ls((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
            result.append(dict(id=f"m{n}", type="rectanglelabels", from_name="label", to_name="image",
                               original_width=w, original_height=h, image_rotation=0, score=b["score"],
                               value={**value, "rectanglelabels": [b["code"]]}))
        if it["suggested_conditions"]:
            result.append(dict(id="cond", type="choices", from_name="conditions", to_name="image",
                               value={"choices": it["suggested_conditions"]}))
        scores = [b["score"] for b in it["model_boxes"]]
        tasks.append(dict(
            data=dict(image=f"/data/local-files/?d={name}/{it['file']}", item_id=it["id"], source=it["source"],
                      offset_s=it["offset_s"], outing=it["outing"]),
            predictions=[dict(model_version=f"{info.path.name} {model_version_id[:8]}",
                              score=round(sum(scores) / len(scores), 3) if scores else 0.0, result=result)],
        ))
    (out / "label_studio" / "tasks.json").write_text(json.dumps(tasks, indent=1))


def write_preview(out: Path, manifest: dict) -> None:
    """A local page: every frame with the model's boxes, then the rejected ones with their reason."""
    colours = {code: colour for code, _, colour, _ in LABELS}

    def card(it):
        boxes = ""
        for b in it.get("model_boxes", []):
            x1, y1, x2, y2 = b["xyxy"]
            boxes += (f'<rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}" fill="none" '
                      f'stroke="{colours.get(b["code"], "#fff")}" stroke-width="{max(it["width"], it["height"]) / 200:.1f}"/>'
                      f'<text x="{x1 + 4}" y="{y1 + max(it["width"], it["height"]) / 30:.0f}" fill="{colours.get(b["code"], "#fff")}" '
                      f'font-size="{max(it["width"], it["height"]) / 32:.0f}">{b["code"]} {b["score"]:.2f}</text>')
        where = f"{it['source']}" + (f" @ {it['offset_s']:.1f} s" if it["offset_s"] is not None else "")
        note = html.escape(it.get("reason") or ", ".join(f"{b['code']} {b['score']:.2f}" for b in it["model_boxes"]) or "no model boxes")
        return (f'<figure><svg viewBox="0 0 {it["width"]} {it["height"]}"><image href="{it["file"]}" width="{it["width"]}" '
                f'height="{it["height"]}"/>{boxes}</svg><figcaption><b>{it["id"]}</b><br>{html.escape(where)}<br>'
                f'brightness {it["brightness"]:.0f} · sharpness {it["sharpness"]:.0f}<br>{note}</figcaption></figure>')

    c = manifest["counts"]
    kept = [i for i in manifest["items"] if i["status"] == "to_label"]
    rejected = [i for i in manifest["items"] if i["status"] == "rejected"]
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in [
        ("Source files", c["sources"]), ("Frames to label", c["to_label"]),
        ("Left out", ", ".join(f"{k}: {v}" for k, v in c["rejected"].items()) or "none"),
        ("Frames where the model found something", c["frames_with_model_boxes"]),
        ("Model boxes", ", ".join(f"{k} {v}" for k, v in c["model_boxes"].items()) or "none"),
        ("Train/test split", html.escape(manifest["split_rule"])),
        ("Starting-label model", f"{manifest['prelabel_model']['file']}, confidence ≥ {manifest['prelabel_model']['confidence_threshold']}"),
    ])
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(manifest['name'])}: frames to label</title>
<style>body{{font:14px system-ui,sans-serif;margin:24px;color:#222}} table{{border-collapse:collapse}} td{{border:1px solid #ccc;padding:4px 10px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}} figure{{margin:0}} svg{{width:100%;background:#000}}
figcaption{{font-size:12px;line-height:1.4}} h2{{margin-top:32px}}</style></head><body>
<h1>{html.escape(manifest['name'])}</h1><p>Boxes are the current model's guesses (its starting labels), not truth. Local file: do not upload.</p>
<table>{rows}</table>
<h2>To label ({len(kept)})</h2><div class="grid">{''.join(card(i) for i in kept)}</div>
<h2>Left out ({len(rejected)})</h2><div class="grid">{''.join(card(i) for i in rejected)}</div></body></html>"""
    (out / "preview.html").write_text(page)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", type=Path, required=True, help="folder of photos and videos (read only)")
    ap.add_argument("--name", required=True, help="dataset name, e.g. whatsapp_2026-12-25")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"parent folder (default {DEFAULT_OUT})")
    ap.add_argument("--every", type=float, default=1.0, help="seconds of video between frames (default 1; 2-3 when walking)")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence for starting labels (default 0.25, the app's)")
    ap.add_argument("--tags", nargs="*", default=[], choices=CONDITIONS, help="conditions true for every frame, e.g. night")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="ONNX model for starting labels (default: the app's)")
    ap.add_argument("--rotate", action="extend", nargs="+", default=[], metavar="ID[@FROM-TO]=cw|ccw|180",
                    help="turn sideways frames upright, e.g. vid_20261228_225214@14-42=cw (seconds of that video); "
                         "give several rules after one --rotate or repeat --rotate")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.every <= 0:
        ap.error("--every must be greater than 0")
    try:
        m = prepare(args.source.expanduser(), args.out.expanduser(), args.name, args.every, args.conf, args.tags,
                    args.model.expanduser(), args.rotate)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    c = m["counts"]
    print(f"{c['sources']} source files -> {c['to_label']} frames to label, left out: "
          + (", ".join(f"{k} {v}" for k, v in c["rejected"].items()) or "none"))
    print(f"Model boxes: {dict(c['model_boxes']) or 'none'} in {c['frames_with_model_boxes']} frames")
    pm = m["prelabel_model"]
    print(f"Label Studio prelabel model (Settings -> Annotation -> Prelabeling): {pm['file']} {pm['model_version_id'][:8]}")
    if c["rotated"]:
        print(f"Turned upright: {c['rotated']} frames")
    for u in m["unused_rotate"]:
        print(f"warning: --rotate {u} matched no photo or video")
    for u in m["unsupported"]:
        print(f"skipped {u}")
    print(f"Output: {args.out.expanduser() / args.name}  (open preview.html in a browser)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
