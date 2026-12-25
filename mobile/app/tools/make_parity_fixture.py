#!/usr/bin/env python3
"""Write the fixture for the app's post-processing parity test (app/src/test/.../ParityTest.kt).

For each test image with detections, it stores the raw model output (only anchors whose best class
score is at least 0.24, in their original order: the others can never pass the 0.25 threshold) and
the boxes the edge agent (P1) makes from it. The Kotlin test decodes the same anchors and must get
the same boxes, which shows the phone and P1 post-process identically.

Usage (from the repo root):
    ml/.venv/bin/python mobile/app/tools/make_parity_fixture.py ~/Downloads/roadai/export/test_set
"""

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "edge"))

from roadai_edge.detector import Detector, decode, letterbox, to_frame  # noqa: E402
from roadai_edge.pipeline import DEFAULT_MODEL  # noqa: E402

OUT = REPO / "mobile/app/app/src/test/resources/postprocess_parity.txt"
KEEP_SCORE = 0.24
IMAGES = 12


def fmt(values) -> str:
    return " ".join(str(np.float32(v)) for v in values)


def main() -> int:
    test_set = Path(sys.argv[1]).expanduser()
    det = Detector(DEFAULT_MODEL)
    size = det.info.input_size
    lines = [f"# model {det.info.path.name} sha256 {det.info.sha256}", f"# conf {det.conf} iou {det.iou} max_det {det.max_det} size {size}"]
    cases = 0
    for path in sorted((test_set / "images").glob("*.jpg")):
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        x, lb = letterbox(img, size)
        out = det.session.run(None, {det.info.input_name: x})[0]
        boxes = to_frame(decode(out, det.conf, det.iou, det.max_det), lb)
        boxes = boxes[(boxes[:, 2] - boxes[:, 0] >= 1) & (boxes[:, 3] - boxes[:, 1] >= 1)]
        if len(boxes) < 2:  # keep images where NMS has work to do
            continue
        preds = out[0].T
        keep = preds[:, 4:].max(1) >= KEEP_SCORE
        lines.append(f"image {path.name} {w} {h}")
        lines += [f"A {fmt(row)}" for row in preds[keep]]
        lines += [f"E {fmt(b)}" for b in boxes]
        cases += 1
        if cases == IMAGES:
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{cases} images -> {OUT.relative_to(REPO)} ({OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
