"""Synthetic scenes with known boats, for tests and for trying the code without downloads.

Sentinel-2-like scene: turbid lagoon water with smooth texture, a mainland strip, a few
islands, sun glint speckles, standing boats (1-4 px, faint to bright) and moving boats with a
fading wake behind them. Sentinel-1-like scene: Gamma speckle, fixed pile markers that recur on
every date, a few large vessels, and small boats whose radar return is close to the clutter.

These are not the Venice scenes: they only make every step testable with a known answer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage


def s2_scene(shape=(300, 300), n_standing=25, n_moving=15, seed=0, glint=40):
    """Return (scene dict with B02, B03, B04, B08, SCL, water) and a truth table of boats."""
    rng = np.random.default_rng(seed)
    H, W = shape
    water = np.ones(shape, bool)
    water[:, : W // 12] = False                                 # mainland strip
    yy, xx = np.mgrid[:H, :W]
    for cy, cx, r in ((H * 0.3, W * 0.6, 10), (H * 0.75, W * 0.35, 7)):
        water &= np.hypot(yy - cy, xx - cx) > r                 # islands
    tex = ndimage.gaussian_filter(rng.normal(size=shape), 40)
    tex = tex / (np.abs(tex).max() + 1e-9) * 0.006              # turbidity varying over km
    base = {"B02": 0.040, "B03": 0.032, "B04": 0.022, "B08": 0.012}
    bands = {b: v + tex + rng.normal(0, 0.001, shape) for b, v in base.items()}
    land = {"B02": 0.06, "B03": 0.08, "B04": 0.07, "B08": 0.30}
    for b in bands:
        bands[b][~water] = land[b] + rng.normal(0, 0.01, (~water).sum())

    def stamp(y, x, amp, size):
        k = np.zeros(shape)
        if 0 <= y < H and 0 <= x < W:
            k[y, x] = 1.0
        k = ndimage.gaussian_filter(k, 0.5) if size > 1 else k   # sub-pixel hulls: 1-2 px
        k = k / (k.max() + 1e-12) * amp
        for b, f in (("B02", 1.0), ("B03", 1.0), ("B04", 0.95), ("B08", 0.8)):
            bands[b] += k * f

    truth, taken = [], np.zeros(shape, bool)
    margin = 15

    def free_spot():
        for _ in range(500):
            y, x = rng.integers(margin, H - margin), rng.integers(W // 12 + margin, W - margin)
            if water[y - 10:y + 11, x - 10:x + 11].all() and not taken[y - 12:y + 13, x - 12:x + 13].any():
                taken[y - 12:y + 13, x - 12:x + 13] = True
                return y, x
        return None

    for i in range(n_standing):
        s = free_spot()
        if s is None:
            break
        amp, size = rng.uniform(0.03, 0.10), 1 + int(rng.random() < 0.3)
        stamp(*s, amp, size)
        truth.append({"row": s[0], "col": s[1], "kind": "S", "amp": amp, "wake_px": 0, "heading": np.nan})
    for i in range(n_moving):
        s = free_spot()
        if s is None:
            break
        amp, L = rng.uniform(0.06, 0.14), int(rng.integers(4, 9))
        ang = rng.uniform(0, 2 * np.pi)
        stamp(*s, amp, 1)
        for k in range(1, L + 1):        # foam wake behind the boat, about as bright as the hull, fading
            y, x = int(round(s[0] + k * np.sin(ang))), int(round(s[1] - k * np.cos(ang)))
            if 0 <= y < H and 0 <= x < W and water[y, x]:
                w = amp * (1 - 0.6 * k / L)
                for b in bands:
                    bands[b][y, x] += w * (1.0 if b != "B08" else 0.5)
        truth.append({"row": s[0], "col": s[1], "kind": "M", "amp": amp, "wake_px": L,
                      "heading": float(np.degrees(ang) % 360)})
    gy, gx = rng.integers(0, H, glint), rng.integers(W // 12, W, glint)  # glint, 1 px, any band
    for y, x in zip(gy, gx):
        if water[y, x] and not taken[max(0, y - 3):y + 4, max(0, x - 3):x + 4].any():
            for b in bands:
                bands[b][y, x] += rng.uniform(0.01, 0.03)
    scl = np.where(water, 6, 5).astype(float)
    scene = {**{b: v.astype("float32") for b, v in bands.items()}, "SCL": scl, "water": water}
    return scene, pd.DataFrame(truth)


def boat_mask(truth: pd.DataFrame, shape, radius: int = 1) -> np.ndarray:
    """Pixel mask of the hulls in ``truth`` (for training and thresholds)."""
    m = np.zeros(shape, bool)
    for r, c in zip(truth.row, truth.col):
        m[max(0, r - radius + 1):r + radius, max(0, c - radius + 1):c + radius] = True
    return m


def s1_scene(shape=(300, 300), n_large=6, n_small=30, n_piles=20, seed=0, enl=4.4,
             small_rcs_ratio=(1.0, 4.0), pile_positions=None):
    """Return (scene with VV, VH, water) and truth: large vessels, small boats, fixed piles."""
    rng = np.random.default_rng(seed)
    H, W = shape
    water = np.ones(shape, bool)
    water[:, : W // 12] = False
    clutter = 0.02 * ndimage.gaussian_filter(rng.normal(1, 0.25, shape), 6).clip(0.3)
    vv = clutter * rng.gamma(enl, 1 / enl, shape)
    vh = 0.25 * clutter * rng.gamma(enl, 1 / enl, shape)
    vv[~water] = 0.2 * rng.gamma(enl, 1 / enl, (~water).sum())
    vh[~water] = 0.05 * rng.gamma(enl, 1 / enl, (~water).sum())
    truth = []
    prng = np.random.default_rng(12345)                         # piles do not move between dates
    piles = pile_positions if pile_positions is not None else list(zip(prng.integers(20, H - 20, n_piles),
                                                                       prng.integers(W // 12 + 20, W - 20, n_piles)))
    for y, x in piles:
        vv[y, x] += 0.02 * rng.uniform(40, 120)
        truth.append({"row": y, "col": x, "kind": "pile"})
    for kind, n, gain in (("large", n_large, (60, 400)), ("small", n_small, small_rcs_ratio)):
        for _ in range(n):
            y, x = rng.integers(20, H - 20), rng.integers(W // 12 + 20, W - 20)
            g = rng.uniform(*gain)
            if kind == "large":
                vv[y:y + 2, x:x + 3] += 0.02 * g
                vh[y:y + 2, x:x + 3] += 0.005 * g
            else:
                vv[y, x] += 0.02 * g
                vh[y, x] += 0.005 * g
            truth.append({"row": y, "col": x, "kind": kind})
    return {"VV": vv.astype("float32"), "VH": vh.astype("float32"), "water": water}, pd.DataFrame(truth)
