"""Make a daytime road photo look like a phone's night shot, without moving anything in it.

Used by notebook 03 (`NIGHT_SIM`) to add night-looking copies of daytime training photos. The labels stay valid
because only light and colour change: no part of the image moves, so every box still covers its damage.

What a phone records at night (measured on the user's three labelled night outings, against RDD2022 India):
  * about as bright overall, not darker: auto exposure lifts it (mean grey level 112-121 against 133);
  * the light comes from headlights and lamps, not the sky: a dark top, a bright pool on the road ahead,
    falling off towards the edges, with haze and glow around lights;
  * warm lamp colour (red/blue about 1.1-1.3) or sometimes a cold LED cast, with more saturation than by day;
  * more grain, softer detail and some motion blur.

It cannot make headlight glare from oncoming traffic, wet reflections, or the way a single low light shades the
inside of a pothole. Real night frames are still needed; this only helps the model with the rest.

This file is the only copy of the code: build_nb03 copies `simulate_night` into the notebook.
"""

from __future__ import annotations

import cv2
import numpy as np

VERSION = "night_sim.v1"

# Lamp colours as BGR multipliers: sodium (orange), warm white, cold LED
TINTS = ([0.84, 0.96, 1.10], [0.92, 0.98, 1.05], [1.07, 1.0, 0.94])
TINT_WEIGHTS = (0.45, 0.35, 0.20)


def tone(x: np.ndarray) -> np.ndarray:
    """Soft highlight roll-off instead of clipping: bright road stays textured, never flat white."""
    return (1 - np.exp(-1.25 * x)) / (1 - np.exp(-1.25 * 2.0))  # 0 -> 0, mid-grey about unchanged, 2 -> 1


TONE_INV_092 = -np.log(1 - 0.92 * (1 - np.exp(-2.5))) / 1.25  # the light level that tone() maps to 0.92


def simulate_night(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """BGR uint8 day photo -> BGR uint8 night look of the same size. Deterministic for a given rng state."""
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0

    # Light: a dark sky, ambient light that fades upwards, and a headlight pool on the near road
    ys = (np.arange(h, dtype=np.float32) / h)[:, None]
    xs = (np.arange(w, dtype=np.float32) / w)[None, :]
    horizon = rng.uniform(0.30, 0.50)  # above this, little light reaches the scene
    vertical = 0.06 + 0.94 / (1 + np.exp(-(ys - horizon) / rng.uniform(0.04, 0.08)))
    near = np.clip((ys - horizon) / (1 - horizon), 0, 1)  # 0 at the horizon, 1 at the bottom edge
    vertical = vertical * (rng.uniform(0.35, 0.55) + (1 - 0.45) * near)  # far road gets less light than near road
    cx, cy = 0.5 + rng.uniform(-0.12, 0.12), rng.uniform(0.65, 0.95)
    rx, ry = rng.uniform(0.30, 0.55), rng.uniform(0.25, 0.45)
    pool = np.exp(-(((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2))
    light = vertical * (rng.uniform(0.35, 0.55) + rng.uniform(0.4, 0.9) * pool)

    # Colour: lamp tint, saturation about as by day
    tint = np.array(TINTS[rng.choice(len(TINTS), p=TINT_WEIGHTS)], np.float32)
    grey = x.mean(axis=2, keepdims=True)
    x = grey + rng.uniform(0.9, 1.15) * (x - grey)
    x = x * light[..., None] * tint

    # Lamps: up to two small glowing spots in the dark band at the top
    for _ in range(int(rng.choice(3, p=(0.5, 0.3, 0.2)))):
        lx, ly = rng.uniform(0.05, 0.95), rng.uniform(0.0, max(horizon - 0.12, 0.05))
        r = rng.uniform(0.004, 0.012)
        d2 = ((xs - lx) * w / max(h, w)) ** 2 + ((ys - ly) * h / max(h, w)) ** 2
        glow = np.exp(-d2 / (2 * r * r)) + 0.15 * np.exp(-d2 / (2 * (5 * r) ** 2))
        x += glow[..., None] * tint * rng.uniform(0.5, 1.0)

    # Auto exposure: the phone lifts the picture to a mid-grey level (real night frames: mean 80-131 of 255)
    target = rng.uniform(0.33, 0.50)
    for _ in range(3):  # tone() is not linear, so settle the exposure in a few steps
        x *= target / max(float(tone(x).mean()), 1e-4)
    # ...but never so far that the lit road burns out: the brightest 1% stays at or below 92% of white
    top = float(np.percentile(x, 99))
    if tone(np.float32(top)) > 0.92:
        x *= float(TONE_INV_092) / top

    # Haze and bloom: bright parts spread light around and lower the contrast of fine detail
    sigma = max(h, w) * rng.uniform(0.01, 0.03)
    bloom = cv2.GaussianBlur(np.clip(x - 0.9, 0, None), (0, 0), sigma)
    x = x + rng.uniform(0.15, 0.4) * bloom
    x = tone(x * (1 - rng.uniform(0.05, 0.15)) + rng.uniform(0.01, 0.04) * tint)

    # Optics and sensor: soft focus (night mode smooths), sometimes motion blur, grain mostly light, JPEG
    x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.8, 2.0))
    if rng.random() < 0.35:
        k = int(rng.integers(3, 10))
        kernel = np.zeros((k, k), np.float32)
        kernel[:, k // 2] = 1.0 / k  # vertical: the road streams towards the camera
        x = cv2.filter2D(x, -1, kernel)
    luma_noise = rng.normal(0, 1, (h, w, 1)).astype(np.float32)
    chroma_noise = rng.normal(0, 1, (h, w, 3)).astype(np.float32)
    strength = (0.004 + 0.025 * rng.random() ** 3) * (1.3 - x.mean(axis=2, keepdims=True))
    x = np.clip(x + strength * (luma_noise + 0.4 * chroma_noise), 0, 1)
    out = (x * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 86))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out
