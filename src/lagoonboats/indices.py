"""Section 3.7: Water Recreation Index (WRI, standing boats) and Water Transportation Index (WTI,
moving boats), plus the counts behind Figures 5 and 7.

The paper builds the index maps with Ordinary Kriging in ArcGIS Pro (Geostatistical Analyst) from
boat points (value 1), scaled 0-1, with the variogram fitted to each map. Here:

1. boats are counted on a regular grid (``cell_m``, 250 m by default) per group of images;
2. counts are divided by the number of images in the group in which each cell was observed
   (dates differ in coverage: the 10:08 UTC orbit misses the western lagoon), then scaled 0-1;
3. the cell values are interpolated with Ordinary Kriging (PyKrige) on a finer grid and masked
   to water.

Kriging smooths: the maps show where boats concentrate, not exact counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import IndexParams, PIXEL_M


def count_grid(points: pd.DataFrame, shape, observed: np.ndarray, cell_px: int):
    """Counts per coarse cell, and the number of observed (valid) pixels per cell."""
    H, W = shape
    h, w = int(np.ceil(H / cell_px)), int(np.ceil(W / cell_px))
    counts = np.zeros((h, w))
    if len(points):
        np.add.at(counts, (points["row"].to_numpy() // cell_px, points["col"].to_numpy() // cell_px), 1)
    pad = np.zeros((h * cell_px, w * cell_px), bool)
    pad[:H, :W] = observed
    seen = pad.reshape(h, cell_px, w, cell_px).sum(axis=(1, 3))
    return counts, seen


def group_density(per_image: dict, shape, observed: dict, water: np.ndarray, label: str,
                  p: IndexParams = IndexParams()) -> np.ndarray:
    """Mean boats per observed image per cell, for detections with ``label`` ('M' or 'S').

    ``per_image``: date -> detections (row, col, label); ``observed``: date -> valid-pixel mask.
    """
    cell_px = int(round(p.cell_m / PIXEL_M))
    tot, n_obs = None, None
    for d, det in per_image.items():
        sel = det[det["label"] == label] if "label" in det else det
        obs_d = observed[d].unpack() if hasattr(observed[d], "unpack") else observed[d]
        c, seen = count_grid(sel, shape, obs_d & water, cell_px)
        obs = (seen > 0).astype(float)
        tot = c if tot is None else tot + c
        n_obs = obs if n_obs is None else n_obs + obs
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n_obs > 0, tot / n_obs, np.nan)


def kriging_map(density: np.ndarray, water: np.ndarray, p: IndexParams = IndexParams()) -> np.ndarray:
    """Ordinary Kriging of cell densities to a ``out_cell_m`` grid, scaled 0-1, masked to water."""
    from pykrige.ok import OrdinaryKriging
    cell_px = int(round(p.cell_m / PIXEL_M))
    rr, cc = np.nonzero(np.isfinite(density))
    if len(rr) < 5:
        raise ValueError("too few observed cells to krige")
    x = (cc + 0.5) * p.cell_m
    y = (rr + 0.5) * p.cell_m
    z = density[rr, cc]
    ok = OrdinaryKriging(x, y, z, variogram_model=p.variogram, enable_plotting=False)
    H, W = water.shape
    step = int(round(p.out_cell_m / PIXEL_M))
    gx = (np.arange(0, W, step) + step / 2) * PIXEL_M
    gy = (np.arange(0, H, step) + step / 2) * PIXEL_M
    # a moving neighbourhood keeps memory small for the thousands of cells of the lagoon
    zhat, _ = ok.execute("grid", gx, gy, backend="loop", n_closest_points=min(p.n_closest, len(z)))
    zhat = np.asarray(zhat)
    wat = water[::step, ::step][: zhat.shape[0], : zhat.shape[1]]
    zhat = np.where(wat, zhat, np.nan)
    lo, hi = np.nanmin(zhat), np.nanmax(zhat)
    return (zhat - lo) / (hi - lo) if hi > lo else np.zeros_like(zhat)


def counts_by_group(per_image: dict, dates: pd.DataFrame, by: str) -> pd.DataFrame:
    """Moving, standing, unclassified and total boats per group (``season`` or ``day_type``),
    summed over images as in Figures 5 and 7, and per image."""
    rows = []
    for d, det in per_image.items():
        meta = dates.loc[dates.date.dt.strftime("%Y-%m-%d") == d].iloc[0]
        lab = det["label"].value_counts() if len(det) else pd.Series(dtype=int)
        rows.append({"date": d, by: meta[by], "moving": int(lab.get("M", 0)), "standing": int(lab.get("S", 0)),
                     "unclassified": int(lab.get("U", 0)), "total": len(det)})
    t = pd.DataFrame(rows)
    g = t.groupby(by)[["moving", "standing", "unclassified", "total"]]
    out = g.sum()
    out["images"] = t.groupby(by).size()
    for c in ("moving", "standing", "total"):
        out[f"{c}_per_image"] = out[c] / out["images"]
    return out
