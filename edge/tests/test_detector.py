"""Pre- and post-processing: the same rules as the Android app (YoloRunner.kt, Postprocess.kt)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roadai_edge.detector import Detector, Letterbox, decode, letterbox, to_frame  # noqa: E402


def raw_output(rows, num_classes=4):
    """Build a [1, 4 + nc, A] tensor from rows of (cx, cy, w, h, class, score)."""
    out = np.zeros((1, 4 + num_classes, len(rows)), np.float32)
    for a, (cx, cy, w, h, cls, score) in enumerate(rows):
        out[0, :4, a] = cx, cy, w, h
        out[0, 4 + cls, a] = score
    return out


class LetterboxTest(unittest.TestCase):
    def test_landscape_frame_is_padded_top_and_bottom(self):
        img = np.zeros((1080, 1920, 3), np.uint8)
        x, lb = letterbox(img, 416)
        self.assertEqual(x.shape, (1, 3, 416, 416))
        self.assertEqual(x.dtype, np.float32)
        self.assertAlmostEqual(lb.scale, 416 / 1920)
        self.assertEqual((lb.left, lb.top, lb.width, lb.height), (0, 91, 1920, 1080))
        self.assertAlmostEqual(float(x[0, 0, 0, 0]), 114 / 255, places=6)  # padding
        self.assertEqual(float(x[0, 0, 208, 208]), 0.0)  # image

    def test_portrait_frame_is_padded_left_and_right(self):
        _, lb = letterbox(np.zeros((1920, 1080, 3), np.uint8), 416)
        self.assertEqual((lb.left, lb.top), (91, 0))

    def test_channels_are_rgb(self):
        img = np.zeros((10, 10, 3), np.uint8)
        img[..., 2] = 255  # red in BGR
        x, _ = letterbox(img, 10)
        self.assertEqual(float(x[0, 0, 5, 5]), 1.0)
        self.assertEqual(float(x[0, 2, 5, 5]), 0.0)

    def test_to_frame_undoes_letterbox_and_clips(self):
        lb = Letterbox(scale=416 / 1920, left=0, top=91, width=1920, height=1080)
        box = np.array([[100.0, 200.0, 900.0, 700.0]])
        fwd = box * lb.scale + [lb.left, lb.top, lb.left, lb.top]
        back = to_frame(np.hstack([fwd, [[0.9, 1.0]]]), lb)
        np.testing.assert_allclose(back[0, :4], box[0], atol=1e-3)
        outside = to_frame(np.array([[-50.0, 0.0, 500.0, 520.0, 0.5, 0.0]]), lb)
        self.assertEqual(outside[0, 0], 0.0)
        self.assertEqual(outside[0, 3], 1080.0)


class DecodeTest(unittest.TestCase):
    def test_threshold_and_class_aware_nms(self):
        out = raw_output([
            (100, 100, 50, 50, 0, 0.90),  # kept
            (102, 101, 50, 50, 0, 0.80),  # same class, IoU ~0.9 -> suppressed
            (100, 100, 50, 50, 1, 0.70),  # other class, same place -> kept
            (300, 300, 40, 40, 2, 0.20),  # below 0.25 -> dropped
            (200, 200, 40, 40, 3, 0.25),  # exactly at the threshold -> kept (app keeps score >= conf)
        ])
        det = decode(out, conf=0.25, iou=0.45, max_det=300)
        self.assertEqual(det[:, 5].astype(int).tolist(), [0, 1, 3])
        np.testing.assert_allclose(det[:, 4], [0.9, 0.7, 0.25])
        np.testing.assert_allclose(det[0, :4], [75, 75, 125, 125])

    def test_one_label_per_box_uses_best_class(self):
        out = raw_output([(100, 100, 50, 50, 0, 0.4)])
        out[0, 4 + 2, 0] = 0.6
        det = decode(out, 0.25, 0.45, 300)
        self.assertEqual(len(det), 1)
        self.assertEqual(int(det[0, 5]), 2)

    def test_max_det_keeps_highest_scores(self):
        out = raw_output([(50 + 60 * i, 50, 40, 40, 0, 0.3 + 0.1 * i) for i in range(5)])
        det = decode(out, 0.25, 0.45, max_det=2)
        np.testing.assert_allclose(det[:, 4], [0.7, 0.6], atol=1e-6)

    def test_nothing_above_threshold(self):
        self.assertEqual(decode(raw_output([(10, 10, 5, 5, 0, 0.1)]), 0.25, 0.45, 300).shape, (0, 6))

    def test_nms_free_layout_is_threshold_only(self):
        out = np.array([[[0, 0, 10, 10, 0.9, 1], [0, 0, 10, 10, 0.8, 1], [5, 5, 9, 9, 0.1, 0]]], np.float32)
        det = decode(out, 0.25, 0.45, 300)
        self.assertEqual(len(det), 2)  # overlapping boxes are not suppressed: the head already did that


class FakeSession:
    def __init__(self, output):
        self.output = output

    def run(self, _names, _feeds):
        return [self.output]


class DetectTest(unittest.TestCase):
    def make(self, output):
        det = Detector.__new__(Detector)  # skip loading a real model file
        det.session = FakeSession(output)
        det.conf, det.iou, det.max_det = 0.25, 0.45, 300
        det.info = type("Info", (), {"input_size": 416, "input_name": "images"})()
        return det

    def test_boxes_in_original_pixels_and_padding_boxes_dropped(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)  # letterboxed with 91 px bars top and bottom
        out = raw_output([
            (208, 208, 104, 104, 3, 0.8),  # middle of the image
            (208, 40, 50, 30, 0, 0.6),  # entirely inside the top bar -> no area after clipping
        ])
        result = self.make(out).detect(frame)
        self.assertEqual(len(result.scores), 1)
        self.assertEqual(result.dropped_degenerate, 1)
        # input box 156..260 on both axes; x: 156 / scale = 720; y: (156 - 91) / scale = 300
        np.testing.assert_allclose(result.boxes[0], [720, 300, 1200, 780], atol=0.01)
        self.assertEqual(result.classes.tolist(), [3])
        self.assertGreaterEqual(result.inference_ms, 0)


if __name__ == "__main__":
    unittest.main()
