"""Tests for the night simulation used by notebook 03.

    ml/.venv/bin/python -m unittest discover -s ml/training/tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from night_sim import simulate_night  # noqa: E402

H, W = 480, 640
POTHOLE = (330, 400, 260, 380)  # y1, y2, x1, x2: on the near road, where most labelled damage is


def day_road(seed: int = 0) -> np.ndarray:
    """A daytime road scene: bright sky above, textured grey road below, a dark pothole on the near road."""
    rng = np.random.default_rng(seed)
    img = np.empty((H, W, 3), np.float32)
    img[: H // 3] = [235, 205, 170]  # BGR: blue-ish sky
    img[H // 3 :] = 125 + rng.normal(0, 12, (H - H // 3, W, 1))
    y1, y2, x1, x2 = POTHOLE
    img[y1:y2, x1:x2] = 55 + rng.normal(0, 8, (y2 - y1, x2 - x1, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


def sim(img: np.ndarray, seed: int) -> np.ndarray:
    return simulate_night(img, np.random.default_rng(seed))


def grey(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32).mean(axis=2)


class NightSimTest(unittest.TestCase):
    def test_same_size_and_type(self):
        out = sim(day_road(), 1)
        self.assertEqual(out.shape, (H, W, 3))
        self.assertEqual(out.dtype, np.uint8)

    def test_repeatable(self):
        img = day_road()
        np.testing.assert_array_equal(sim(img, 7), sim(img, 7))
        self.assertFalse(np.array_equal(sim(img, 7), sim(img, 8)))

    def test_brightness_like_real_night_frames(self):
        # The phone's auto exposure keeps night frames at a mean grey level of about 80-131 of 255
        for seed in range(10):
            self.assertTrue(70 <= grey(sim(day_road(seed), seed)).mean() <= 140, f"seed {seed}")

    def test_sky_goes_dark_road_stays_lit(self):
        for seed in range(10):
            g = grey(sim(day_road(seed), seed))
            self.assertLess(g[: H // 6].mean(), 0.6 * g[H // 2 :].mean(), f"seed {seed}")

    def test_pothole_stays_where_its_label_is(self):
        # Labels stay valid only if the damage is still visible in its box: darker than the road around it
        y1, y2, x1, x2 = POTHOLE
        for seed in range(10):
            g = grey(sim(day_road(seed), seed))
            inside = g[y1 + 5 : y2 - 5, x1 + 5 : x2 - 5].mean()
            ring = np.concatenate([g[y1 - 25 : y1 - 10, x1:x2].ravel(), g[y2 + 10 : y2 + 25, x1:x2].ravel(),
                                   g[y1:y2, x1 - 25 : x1 - 10].ravel(), g[y1:y2, x2 + 10 : x2 + 25].ravel()]).mean()
            self.assertLess(inside, 0.8 * ring, f"seed {seed}: pothole {inside:.0f} vs road {ring:.0f}")
            self.assertGreater(inside, 10, f"seed {seed}: pothole crushed to black")

    def test_no_burnt_out_road(self):
        # A very bright day photo must not turn into flat white: highlights roll off instead of clipping
        img = np.full((H, W, 3), 235, np.uint8)
        for seed in range(10):
            self.assertLess((grey(sim(img, seed)) >= 250).mean(), 0.01, f"seed {seed}")


if __name__ == "__main__":
    unittest.main()
