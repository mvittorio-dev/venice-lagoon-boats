"""Section 3.3, first stage: rule-based RGB candidates.

1. Per-band reflectance limits are learned from annotated boat pixels: the 1st and 99th
   percentiles, capped to a plausible reflectance range.
2. A pixel is a candidate if every band lies within those limits **and** its brightness exceeds
   the mean of both its 3x3 and its 5x5 neighbourhood by a relative margin (15-20%).
3. Candidate pixels are grouped by connected-component labelling, and the brightest pixel of
   each group is kept as one detection, so a boat spanning several pixels is counted once.

The paper notes that this works well for separated boats in open water and misses boats that are
tightly packed or blended with moorings, shallows and urban edges; the U-Net stage addresses that.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from .config import ThresholdParams


@dataclass
class BandLimits:
    low: np.ndarray      # per band
    high: np.ndarray


def learn_limits(rgb: np.ndarray, boat_mask: np.ndarray, p: ThresholdParams = ThresholdParams()) -> BandLimits:
    """Per-band limits from annotated boat pixels (reflectance, (H, W, 3))."""
    px = rgb[np.asarray(boat_mask, bool)]
    if len(px) < 10:
        raise ValueError(f"need at least 10 annotated boat pixels, got {len(px)}")
    lo = np.clip(np.percentile(px, p.low_pct, axis=0), p.reflectance_floor, p.reflectance_cap)
    hi = np.clip(np.percentile(px, p.high_pct, axis=0), p.reflectance_floor, p.reflectance_cap)
    return BandLimits(lo, hi)


def brightness(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, "float32").mean(axis=-1)


def candidate_mask(rgb: np.ndarray, limits: BandLimits, water: np.ndarray | None = None,
                   p: ThresholdParams = ThresholdParams()) -> np.ndarray:
    rgb = np.asarray(rgb, "float32")
    inside = np.all((rgb >= limits.low) & (rgb <= limits.high), axis=-1)
    b = brightness(rgb)
    valid = np.ones(b.shape, bool) if water is None else np.asarray(water, bool)
    b0 = np.where(valid, b, 0.0)
    rel = np.ones(b.shape, bool)
    for w in p.windows:
        # neighbourhood mean over water pixels only, so the shore does not darken or brighten it
        s = ndimage.uniform_filter(b0, w, mode="nearest")
        n = ndimage.uniform_filter(valid.astype(float), w, mode="nearest")
        mean = np.where(n > 0, s / np.maximum(n, 1e-9), np.inf)
        rel &= b > (1.0 + p.rel_brightness) * mean
    return inside & rel & valid


def points_from_mask(mask: np.ndarray, score: np.ndarray, connectivity: int = 2) -> pd.DataFrame:
    """One point per connected component, at its highest-``score`` pixel."""
    structure = ndimage.generate_binary_structure(2, connectivity)
    lab, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return pd.DataFrame(columns=["row", "col", "n_pixels", "score"])
    idx = np.arange(1, n + 1)
    pos = ndimage.maximum_position(score, lab, idx)
    size = ndimage.sum(np.ones_like(lab), lab, idx)
    return pd.DataFrame({"row": [r for r, _ in pos], "col": [c for _, c in pos],
                         "n_pixels": size.astype(int), "score": [score[r, c] for r, c in pos]})


def detect(rgb: np.ndarray, limits: BandLimits, water: np.ndarray | None = None,
           p: ThresholdParams = ThresholdParams()) -> pd.DataFrame:
    """Candidate boats as points (row, col, n_pixels, brightness)."""
    m = candidate_mask(rgb, limits, water, p)
    return points_from_mask(m, brightness(rgb))
