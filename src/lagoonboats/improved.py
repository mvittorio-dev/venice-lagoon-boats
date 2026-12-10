"""The improved detector (the default): find every compact bright spot on the water, describe it,
and let a classifier trained on a labelled reference set decide boat or not, moving or standing.

Why, and how well, is in docs/accuracy.md. In short, scored on a reference set of 185 boats in
five 3 km areas (each area scored by a model trained only on the other four), detection F1 rises
from 0.49 (paper rule, generic limits) to 0.84 on a single date and 0.86 when the other dates are
used to recognise fixed objects; every boat gets a moving/standing label (81% agree with the
reference), against 33% left unclassified by the paper rule. Shallow water with the bottom showing
remains the weakest case.

Steps:
1. **Candidates**: local brightness peaks at least 4 times the noise above the water around them
   (median background over about 150 m; noise measured over about 350 m, never below the scene-wide
   level), at least 3 px apart. Unlike fixed colour limits, this adapts to turbidity, season, haze and
   textured shallows.
2. **Features** for each candidate:
   - contrast and colour (reflectance and excess over the background in B02, B03, B04, B08; NDWI);
   - shape of the bright blob (pixels, elongation, length, where the peak sits along it);
   - distance to land, and how rough and how bright the water around it is (where the bottom shows);
   - the paper's wake features (Section 3.5: core, contrast, runs along 36 rays);
   - the band-to-band shift: Sentinel-2 records B08, B03 and B04 0.263, 0.527 and 1.005 s after
     B02 (Heiselberg 2019), so a moving boat sits in slightly different places in each band;
   - optionally, **recurrence**: the share of the other dates on which a bright spot sits at the
     same place (fixed poles, piles and marina berths recur; boats in the open lagoon do not).
3. **Classifiers**: two random forests, boat / not boat and moving / standing, trained at first use
   (about a second) from the reference table shipped in ``data/reference_features.csv``.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np
import pandas as pd
from scipy import ndimage

from . import wake

BANDS = ("B02", "B03", "B04", "B08")
DT = {"B02": 0.0, "B08": 0.263, "B03": 0.527, "B04": 1.005}    # seconds after B02 (Heiselberg 2019)
FEATURES = ["z", "dist_land_px", "refl_B02", "refl_B03", "refl_B04", "refl_B08", "excess_B02", "excess_B03",
            "excess_B04", "excess_B08", "ndwi", "nir_ratio", "blob_px", "elongation", "shift_px", "shift_monotonic",
            "wake_core_px", "wake_delta", "wake_longest_run", "wake_longest_run_excess", "wake_L_star",
            "wake_E_star", "wake_uniqueness", "wake_sigma", "blob_length_px", "peak_offset",
            "noise_ratio", "bg_B04", "bg_B08"]


def background(v: np.ndarray, water: np.ndarray, block: int = 3, size: int = 5) -> np.ndarray:
    """Robust local water background: block means over ``block`` x ``block`` water pixels, a
    ``size`` x ``size`` median of those (150 m at 10 m pixels), interpolated back to full size.
    About 50 times faster than a 15 x 15 median on the full grid, with the same footprint."""
    H, W = v.shape
    h, w = -(-H // block), -(-W // block)
    pad = np.full((h * block, w * block), np.nan, "float32")
    pad[:H, :W] = np.where(water, v, np.nan)
    blocks = pad.reshape(h, block, w, block)
    with np.errstate(invalid="ignore"):
        with __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(blocks, axis=(1, 3))
    fill = np.nanmedian(m) if np.isfinite(m).any() else 0.0
    m = ndimage.median_filter(np.nan_to_num(m, nan=fill), size=size)
    return ndimage.zoom(m, block, order=1)[:H, :W]


def residuals(scene: dict, water: np.ndarray):
    """Excess over a robust local water background, per band, and the contrast map z."""
    resid = {}
    for b in BANDS:
        v = np.asarray(scene[b], "float32")
        resid[b] = np.where(water, v - background(v, water), np.nan)
    bright = (resid["B02"] + resid["B03"] + resid["B04"]) / 3
    v = bright[np.isfinite(bright)]
    mad = 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else np.nan
    if not (mad and np.isfinite(mad) and mad > 0):
        return resid, np.zeros_like(bright)
    noise = np.maximum(local_noise(bright, water), mad)
    return resid, np.nan_to_num(bright / noise, nan=0.0)


def local_noise(bright: np.ndarray, water: np.ndarray, block: int = 5, size: int = 7) -> np.ndarray:
    """Robust local noise of the water residual (1.4826 x median |residual|) over about 350 m.
    Smooth water keeps the scene-wide level (``residuals`` takes the larger of the two); textured
    water (uncovered or very shallow flats, ripples, haze) gets a higher one, so its brightness
    bumps no longer pass as boats. Boats are too sparse to raise the median."""
    H, W = bright.shape
    h, w = -(-H // block), -(-W // block)
    pad = np.full((h * block, w * block), np.nan, "float32")
    pad[:H, :W] = np.where(water, np.abs(bright), np.nan)
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(pad.reshape(h, block, w, block).transpose(0, 2, 1, 3).reshape(h, w, -1), axis=2)
    fill = np.nanmedian(m) if np.isfinite(m).any() else 0.0
    m = ndimage.median_filter(np.nan_to_num(m, nan=fill), size=size)
    return 1.4826 * ndimage.zoom(m, block, order=1)[:H, :W]


def candidates(z: np.ndarray, water: np.ndarray, z_min: float = 4.0, min_sep: int = 3) -> pd.DataFrame:
    """Local maxima of z above ``z_min``, at least ``min_sep`` px apart."""
    size = 2 * min_sep + 1
    peaks = (z > z_min) & (z == ndimage.maximum_filter(z, size=size)) & water
    r, c = np.nonzero(peaks)
    return pd.DataFrame({"row": r, "col": c, "z": z[r, c]})


def _centroid(resid, r, c, h=3):
    win = resid[max(0, r - h):r + h + 1, max(0, c - h):c + h + 1]
    w = np.clip(np.nan_to_num(win), 0, None)
    if w.sum() <= 0:
        return np.nan, np.nan
    yy, xx = np.mgrid[:win.shape[0], :win.shape[1]]
    return float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())


def features(scene: dict, water: np.ndarray, cands: pd.DataFrame, resid=None, z=None) -> pd.DataFrame:
    """Feature table for ``cands`` (row, col); see the module docstring."""
    if resid is None or z is None:
        resid, z = residuals(scene, water)
    bands = {b: np.asarray(scene[b], "float32") for b in BANDS}
    dist_land = ndimage.distance_transform_edt(water)
    blob, _ = ndimage.label(z > 2.5, structure=np.ones((3, 3)))
    I = wake.smooth(0.6 * np.where(water, bands["B03"], np.nan) + 0.4 * np.where(water, bands["B02"], np.nan), 0.6)
    H, W = z.shape
    bright = (resid["B02"] + resid["B03"] + resid["B04"]) / 3
    v = bright[np.isfinite(bright)]
    mad = 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else np.nan
    noise = local_noise(bright, water) / mad if mad and np.isfinite(mad) and mad > 0 else np.ones_like(z)
    rows = []
    for r, c in zip(cands["row"].to_numpy(int), cands["col"].to_numpy(int)):
        f = {"z": z[r, c], "dist_land_px": dist_land[r, c], "noise_ratio": float(noise[r, c]),
             "bg_B04": float(bands["B04"][r, c] - resid["B04"][r, c]),
             "bg_B08": float(bands["B08"][r, c] - resid["B08"][r, c])}
        for b in BANDS:
            f[f"refl_{b}"] = bands[b][r, c]
            f[f"excess_{b}"] = resid[b][r, c]
        g, n = bands["B03"][r, c], bands["B08"][r, c]
        f["ndwi"] = float((g - n) / (g + n)) if g + n > 0 else 0.0
        f["nir_ratio"] = float(resid["B08"][r, c] / (abs(resid["B03"][r, c]) + 1e-4))
        lab = blob[r, c]
        f.update(blob_px=0, elongation=1.0, blob_length_px=0.0, peak_offset=0.0)
        if lab:
            r0, c0 = max(0, r - 15), max(0, c - 15)
            yy, xx = np.nonzero(blob[r0:r + 16, c0:c + 16] == lab)
            f["blob_px"] = len(yy)
            if len(yy) > 2:
                ev, vec = np.linalg.eigh(np.cov(np.vstack([yy, xx])))
                f["elongation"] = float(np.sqrt(ev[-1] / max(ev[0], 1e-3)))
                ax = vec[:, -1]
                proj = (yy - yy.mean()) * ax[0] + (xx - xx.mean()) * ax[1]
                f["blob_length_px"] = float(np.ptp(proj) + 1)
                f["peak_offset"] = float(abs((r - r0 - yy.mean()) * ax[0] + (c - c0 - xx.mean()) * ax[1]) / (np.ptp(proj) / 2 + 0.5))
            else:
                f["blob_length_px"] = float(len(yy))
        cen = {b: _centroid(resid[b], r, c) for b in BANDS}
        dy, dx = cen["B04"][0] - cen["B02"][0], cen["B04"][1] - cen["B02"][1]
        f["shift_px"] = float(np.hypot(dy, dx)) if np.isfinite(dy) and np.isfinite(dx) else 0.0
        f["speed_kmh"] = f["shift_px"] * 10 / DT["B04"] * 3.6
        f["shift_monotonic"] = 0.0
        p = np.array([cen[b] for b in ("B02", "B08", "B03", "B04")])
        if np.isfinite(p).all() and f["shift_px"] > 0:
            proj = p @ (np.array([dy, dx]) / f["shift_px"])
            if np.ptp(proj) > 0:
                f["shift_monotonic"] = float(np.corrcoef([DT[b] for b in ("B02", "B08", "B03", "B04")], proj)[0, 1])
        wf = wake.classify_one(I, r, c)
        for k in ("core_px", "delta", "longest_run", "longest_run_excess", "L_star", "E_star", "uniqueness", "sigma"):
            f[f"wake_{k}"] = float(np.nan_to_num(wf.get(k, 0.0), nan=0.0, posinf=10.0))
        f["paper_label"] = wf.get("label", "U")
        rows.append(f)
    keep = cands.drop(columns=[k for k in cands.columns if k in rows[0]]) if rows else cands
    return pd.concat([keep.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def hot_map(scene: dict, water: np.ndarray, z_min: float = 4.0) -> np.ndarray:
    """Bright spots (z > z_min, grown by 1 px) used to compute recurrence across dates."""
    _, z = residuals(scene, water)
    return ndimage.maximum_filter(z, size=3) > z_min


@lru_cache(maxsize=2)
def models(with_recurrence: bool):
    """(boat model, moving model, feature list), trained on the packaged reference set."""
    from sklearn.ensemble import RandomForestClassifier
    with resources.files("lagoonboats").joinpath("data/reference_features.csv").open() as fh:
        ref = pd.read_csv(fh)
    ref = ref[ref["ref"] != "unsure"]
    cols = FEATURES + (["recurrence"] if with_recurrence else [])
    y = ref["ref"].isin(["M", "S"]).astype(int)
    m1 = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0).fit(ref[cols], y)
    boats = ref[y == 1]
    m2 = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0).fit(
        boats[cols], (boats["ref"] == "M").astype(int))
    return m1, m2, cols


def classify(feats: pd.DataFrame, p_boat: float = 0.5, p_moving: float = 0.5) -> pd.DataFrame:
    """Boats only, with ``label`` M or S and the two probabilities.

    Rows with a ``recurrence`` value use the model that includes it; rows without (a single date,
    or a pixel never seen clear on other dates) use the single-date model.
    """
    if len(feats) == 0:
        return feats.assign(p_boat=pd.Series(dtype=float), p_moving=pd.Series(dtype=float), label=pd.Series(dtype=str))
    out = feats.copy()
    out["p_boat"], out["p_moving"] = np.nan, np.nan
    has = out["recurrence"].notna() if "recurrence" in out else pd.Series(False, index=out.index)
    for with_rec, rows in ((True, has), (False, ~has)):
        if rows.any():
            m1, m2, cols = models(with_rec)
            out.loc[rows, "p_boat"] = m1.predict_proba(out.loc[rows, cols])[:, 1]
            out.loc[rows, "p_moving"] = m2.predict_proba(out.loc[rows, cols])[:, 1]
    out["model"] = np.where(has, "with recurrence", "single date")
    out = out[out["p_boat"] >= p_boat].copy()
    out["label"] = np.where(out["p_moving"] >= p_moving, "M", "S")
    return out.reset_index(drop=True)


def detect(scene: dict, water: np.ndarray, recurrence: np.ndarray | None = None) -> pd.DataFrame:
    """Improved detection on one scene. ``recurrence``: optional per-pixel share of the other dates
    with a bright spot (from ``study``); without it the single-date model is used."""
    resid, z = residuals(scene, water)
    cands = candidates(z, water)
    feats = features(scene, water, cands, resid, z)
    if recurrence is not None and len(feats):
        feats["recurrence"] = recurrence[feats["row"].to_numpy(int), feats["col"].to_numpy(int)]
    return classify(feats)
