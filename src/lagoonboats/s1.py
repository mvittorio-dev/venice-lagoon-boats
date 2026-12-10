"""Sentinel-1 comparison (not part of the paper).

The paper reports that Sentinel-1 does not detect small wooden and fibreglass boats (Section 1,
after Heiselberg & Heiselberg, 2017, and Rucinski et al., 2023). This module lets the repo show
that directly on the same dates:

- **Detection**: cell-averaging CFAR on VV backscatter over water. Clutter in multi-looked
  intensity is approximately Gamma-distributed with an equivalent number of looks (ENL); the
  threshold multiplier for a false-alarm probability ``pfa`` follows from it. The nominal ENL of
  IW GRDH is about 4.4, but over the lagoon's calm water, near the noise floor and after terrain
  correction, the scenes measure about 1.3; using 4.4 sets the threshold far too low and yields
  hundreds of false alarms per scene. ``enl="auto"`` (default) estimates it per scene from the
  spread of log-intensity (var ln I = trigamma(L), Tison et al. 2004), which bright targets
  hardly affect. The scenes give L of about 6-8 for the bulk of the clutter, but its tail is far
  heavier than a Gamma law: on 11 June 2025, 7,330 water pixels exceed a threshold that Gamma
  clutter would cross about 4 times (wind patches, channel edges, aquaculture). So CFAR output is
  only a candidate list, and ``bright`` keeps targets at least ``min_ratio`` (20, i.e. 13 dB)
  above their background with VV >= ``min_vv_db`` (-10 dB). These thresholds are our choice,
  not a calibrated false-alarm rate.
- **Water**: from the radar image itself (``water_from_vv``). Sentinel-1 passes hours away from
  Sentinel-2, at another tide, and salt marshes and exposed mudflats inside the optical water
  mask are bright in radar; their edges would otherwise be "detected".
- **Fixed scatterers**: the lagoon's channels are lined with *bricole* (wooden pile markers),
  moorings and pile-built structures, which return strongly in radar. A detection found at the
  same place on a large share of dates is treated as fixed, not as a boat (``persistent``).
- **Different moments**: Sentinel-1 passes at about 05:19 UTC (descending) or 17:00 UTC
  (ascending); Sentinel-2 at about 10:10 UTC. The two sensors see different boats on the same
  day, so the comparison is between counts and spatial patterns, never boat-by-boat matches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from .config import CfarParams, PIXEL_M


def to_db(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 * np.log10(x)


def cfar_multiplier(pfa: float = 1e-6, enl: float = 4.4) -> float:
    """Threshold / background mean giving false-alarm probability ``pfa`` for Gamma clutter."""
    return float(stats.gamma.isf(pfa, a=enl, scale=1.0 / enl))


def ca_cfar(intensity: np.ndarray, water: np.ndarray, p: CfarParams = CfarParams(), enl: float | None = None):
    """Detection mask and CFAR ratio (intensity / local background) over water only."""
    I = np.where(water & np.isfinite(intensity), intensity, 0.0)
    v = (water & np.isfinite(intensity)).astype(float)
    big, small = 2 * p.background + 1, 2 * p.guard + 1
    s = lambda a, w: ndimage.uniform_filter(a, w, mode="constant") * w * w
    n_bg = s(v, big) - s(v, small)
    bg = (s(I, big) - s(I, small)) / np.maximum(n_bg, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((bg > 0) & (n_bg >= 0.5 * (big ** 2 - small ** 2)), I / bg, 0.0)
    det = (ratio > cfar_multiplier(p.pfa, p.enl if enl is None else enl)) & (v > 0)
    return det, ratio


def water_from_vv(vv: np.ndarray, optical_water: np.ndarray | None = None, db_max: float = -15.0,
                  size: int = 7, buffer_px: int = 2) -> np.ndarray:
    """Open water as dark VV backscatter (median-filtered dB below ``db_max``), optionally inside an
    optical water mask, opened and shrunk by ``buffer_px`` from every edge."""
    sm = ndimage.median_filter(np.nan_to_num(to_db(vv), nan=0.0, neginf=-40.0), size=size)
    w = (sm < db_max) & np.isfinite(vv)
    if optical_water is not None:
        w &= optical_water
    w = ndimage.binary_opening(w, iterations=1)
    return ndimage.binary_erosion(w, iterations=buffer_px) if buffer_px else w


def estimate_enl(intensity: np.ndarray, water: np.ndarray, p: CfarParams = CfarParams()) -> float:
    """ENL by the log-cumulant method: for Gamma clutter var(ln I) = trigamma(L). The spread of
    ln(I / local background) is measured robustly (1.4826 x MAD) so bright targets do not bias it."""
    from scipy.optimize import brentq
    from scipy.special import polygamma
    _, ratio = ca_cfar(intensity, water, p, enl=p.enl)
    x = ratio[water & (ratio > 0)]
    if x.size < 1000:
        return p.enl
    lx = np.log(x)
    s = 1.4826 * np.median(np.abs(lx - np.median(lx)))
    return float(brentq(lambda L: polygamma(1, L) - s * s, 0.05, 500))


def detect(vv: np.ndarray, vh: np.ndarray | None, water: np.ndarray, p: CfarParams = CfarParams(),
           shore_buffer_px: int = 2, enl="auto") -> pd.DataFrame:
    """One point per connected detection, at its CFAR peak, with backscatter features.

    Pixels within ``shore_buffer_px`` of land are excluded: the land-water edge and quays
    produce bright returns that CFAR cannot tell from vessels.
    """
    w = ndimage.binary_erosion(water, iterations=shore_buffer_px) if shore_buffer_px else water
    L = estimate_enl(vv, w, p) if enl == "auto" else (p.enl if enl is None else float(enl))
    det, ratio = ca_cfar(vv, w, p, enl=L)
    lab, n = ndimage.label(det, structure=np.ones((3, 3)))
    if n == 0:
        return pd.DataFrame(columns=["row", "col", "n_pixels", "cfar_ratio", "vv_db", "vh_db"])
    idx = np.arange(1, n + 1)
    pos = ndimage.maximum_position(ratio, lab, idx)
    size = ndimage.sum(np.ones_like(lab), lab, idx).astype(int)
    df = pd.DataFrame({"row": [a for a, _ in pos], "col": [b for _, b in pos], "n_pixels": size})
    df["cfar_ratio"] = [ratio[a, b] for a, b in pos]
    df["vv_db"] = [to_db(vv[a, b]) for a, b in pos]
    df["vh_db"] = [to_db(vh[a, b]) for a, b in pos] if vh is not None else np.nan
    df["enl"] = L
    df["bright"] = (df["cfar_ratio"] >= p.min_ratio) & (df["vv_db"] >= p.min_vv_db)
    return df[df.n_pixels >= p.min_pixels].reset_index(drop=True)


def persistent(detections: dict, radius_px: float = 2.0, min_fraction: float = 0.3) -> pd.DataFrame:
    """Flag detections that recur at the same place on at least ``min_fraction`` of the dates.

    ``detections`` maps date -> DataFrame with ``row`` and ``col``. Returns one table with
    ``date`` and a boolean ``fixed`` column. A boat can moor at the same berth on several dates,
    so a few true boats are lost this way; fixed structures dominate otherwise.
    """
    from scipy.spatial import cKDTree
    dates = list(detections)
    tables = []
    for d in dates:
        t = detections[d].copy()
        t["date"] = d
        tables.append(t)
    allp = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["row", "col", "date"])
    if allp.empty:
        allp["fixed"] = []
        return allp
    tree = cKDTree(allp[["row", "col"]].to_numpy(float))
    hits = tree.query_ball_point(allp[["row", "col"]].to_numpy(float), r=radius_px)
    date_arr = allp["date"].to_numpy()
    n_dates = np.array([len(set(date_arr[h])) for h in hits])
    allp["dates_seen"] = n_dates
    allp["fixed"] = n_dates >= max(2, int(np.ceil(min_fraction * len(dates))))
    return allp


def min_detectable_rcs_note() -> str:
    return ("At 10 m pixels a boat must raise the pixel's backscatter well above the sea clutter. "
            "Small wooden and fibreglass hulls have a low radar cross-section, so they rarely do "
            "in calm lagoon water unless metal parts (engines, rails) face the radar.")


def pixel_area_m2() -> float:
    return PIXEL_M * PIXEL_M
