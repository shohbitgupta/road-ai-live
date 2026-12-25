"""The agent must give the same boxes as the code that scored the model (ml/eval, ml/speed_check).

If it did not, the accuracy numbers in decisions D10 and D17 would not describe what the agent does.
Needs the ml/.venv packages (ultralytics, torch) and ROADAI_TEST_SET pointing at a test_set folder:

    ROADAI_TEST_SET=~/Downloads/roadai/export/test_set ml/.venv/bin/python -m unittest edge/tests/test_parity.py
"""

import os
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

EDGE = Path(__file__).resolve().parents[1]
REPO = EDGE.parent
sys.path.insert(0, str(EDGE))
sys.path.insert(0, str(REPO / "ml/speed_check"))
sys.path.insert(0, str(REPO / "ml/eval"))

from roadai_edge.detector import Detector  # noqa: E402
from roadai_edge.pipeline import DEFAULT_MODEL  # noqa: E402

TEST_SET = Path(os.environ.get("ROADAI_TEST_SET", "")).expanduser()

try:
    from evaluate_onnx import to_original  # noqa: E402
    from export_models import CONF_THRESHOLD, IOU_THRESHOLD, decode, letterbox  # noqa: E402
except ImportError as exc:  # pragma: no cover - depends on the environment
    REFERENCE_ERROR = str(exc)
else:
    REFERENCE_ERROR = None


@unittest.skipIf(REFERENCE_ERROR, f"reference code not importable: {REFERENCE_ERROR}")
@unittest.skipUnless(DEFAULT_MODEL.exists(), "model not exported")
@unittest.skipUnless((TEST_SET / "images").is_dir(), "set ROADAI_TEST_SET to a test_set folder")
class ParityTest(unittest.TestCase):
    def test_same_boxes_as_the_scoring_code(self):
        detector = Detector(DEFAULT_MODEL, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD)
        size = detector.info.input_size
        images = sorted((TEST_SET / "images").glob("*.jpg"))
        limit = int(os.environ.get("ROADAI_PARITY_LIMIT", "0"))
        images = images[:limit] if limit else images
        total = worst = 0.0
        for path in images:
            img = cv2.imread(str(path))
            h, w = img.shape[:2]
            ref = decode(detector.session.run(None, {detector.info.input_name: letterbox(img, size)})[0])
            ref = to_original(ref, w, h, size)
            ref = ref[(ref[:, 2] - ref[:, 0] >= 1) & (ref[:, 3] - ref[:, 1] >= 1)]
            got = detector.detect(img)
            with self.subTest(image=path.name):
                self.assertEqual(len(got.scores), len(ref))
                if len(ref):
                    order = np.lexsort((ref[:, 0], -ref[:, 4]))
                    mine = np.lexsort((got.boxes[:, 0], -got.scores))
                    np.testing.assert_array_equal(got.classes[mine], ref[order, 5].astype(int))
                    np.testing.assert_allclose(got.scores[mine], ref[order, 4], atol=1e-6)
                    diff = np.abs(got.boxes[mine] - ref[order, :4]).max()
                    worst = max(worst, float(diff))
                    self.assertLess(diff, 1e-3)
            total += len(ref)
        print(f"\nparity: {len(images)} images, {int(total)} boxes, largest coordinate difference {worst:.2e} px")


if __name__ == "__main__":
    unittest.main()
