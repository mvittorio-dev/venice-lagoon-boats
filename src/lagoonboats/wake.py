"""Section 3.5: label each detected boat Moving (M), Standing (S) or Unclassified (U) from its wake.

For every boat point a 19 x 19 window (R = 9, about 190 m) is analysed:

1. **Intensity** I = 0.6 G + 0.4 B, then Gaussian-smoothed (sigma 0.6, or 0.8 in noisy areas).
   The paper stretches each band to its 1st-99th percentiles first; ``intensity_units`` chooses
   between that and plain reflectance (the default, see ``intensity``)          (3.5.1, Eq. 4)
2. **Water background** from a ring at radius ~R-3 px, ~2 px thick, after dropping its brightest
   15%: median m_i and robust spread sigma_i = 1.4826 * MAD                    (3.5.1, Eq. 5)
3. **Boat core** C_i: pixels above T_i = max(80th percentile, Otsu), opened with a 1-px
   structuring element; the brightest core pixel is the boat head. Features: core area |C_i|
   and contrast Delta_i = mean(I[C_i]) - m_i                                    (3.5.2, Eq. 6)
4. **Wake scan**: 36 rays (10-degree steps) from the head. Along each ray, count contiguous pixels
   with I > m_i + tau, tau = max(0.03, 0.8 sigma_i). A run is a valid wake if brightness never
   rises by more than 25% from one step to the next, its mean excess E exceeds 0.040, and the
   Spearman correlation between distance and brightness is <= 0.2 (it fades). The longest valid
   run must be at least 1.3 times longer than the longest run in any other direction.  (3.5.3)
5. **Rule** (3.5.4):
   - Moving if a valid, unique wake has L* >= 3 px and E* >= 0.035, or if any wake run reaches
     ``long_wake_px`` (6 px by default; the text also says 5 px) whatever the other checks;
   - Standing if |C_i| <= 9 px, Delta_i <= 0.12, L* <= 2 px and E* <= 0.045;
   - otherwise Unclassified (the third level of the rule).

Choices the paper leaves open, made explicit here (see docs/method.md):
- runs are counted from the first pixel next to the head, hull included, as the paper describes:
  Otsu's threshold usually puts a bright wake inside the "core", so skipping the core would hide it;
- "any other direction" for the uniqueness test excludes rays within ``exclude_deg`` (30 degrees)
  of the best one, because neighbouring rays at 10-degree spacing cross the same wake;
- if the 1-px opening removes the whole core (common for 1-2 px boats at 10 m), the unopened
  core is used;
- for the Standing rule, L* and E* are the longest run and its excess whether or not it passed
  the wake checks: a boat with any wake-like run longer than 2 px is not called standing.

Known weakness (seen on the real scenes): in mooring fields, the neighbouring hulls inside the
190 m window look like wake pixels, so moored boats are called Moving or Unclassified. With
``stop_at_other_boats=True`` (not in the paper, off by default) a ray stops when it reaches
another detected boat, so the effect can be measured.
"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy import ndimage, stats

from .config import WakeParams
from .preprocess import percentile_stretch

EXCLUDE_DEG = 30.0


def intensity(green: np.ndarray, blue: np.ndarray, water: np.ndarray | None = None,
              p: WakeParams = WakeParams()) -> np.ndarray:
    """Equation 4, I = 0.6 G + 0.4 B; land set to NaN.

    ``p.intensity_units``:
    - ``"reflectance"`` (default): G and B as surface reflectance. The thresholds then mean what
      the text says they mean ("3% brighter than the surrounding water", "about 12% brighter").
    - ``"stretched"``: each band first stretched to its 1st-99th percentiles over water, as
      Section 3.5.1 also states. With the paper's thresholds this labels almost no boat as
      standing on the real scenes (5 of 1,789 on 28 July 2024, against 508 in reflectance units),
      which does not match the paper's results. See docs/method.md.
    """
    if p.intensity_units == "stretched":
        g = percentile_stretch(green, valid=water)
        b = percentile_stretch(blue, valid=water)
    elif p.intensity_units == "reflectance":
        g, b = np.asarray(green, float), np.asarray(blue, float)
    else:
        raise ValueError(f"intensity_units must be 'reflectance' or 'stretched', not {p.intensity_units!r}")
    I = p.green_weight * g + p.blue_weight * b
    if water is not None:
        I = np.where(water, I, np.nan)
    return I


def smooth(I: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian filter that ignores NaN (land) instead of spreading it."""
    valid = np.isfinite(I)
    num = ndimage.gaussian_filter(np.where(valid, I, 0.0), sigma)
    den = ndimage.gaussian_filter(valid.astype(float), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(valid, out, np.nan)


def _window(I: np.ndarray, r: int, c: int, R: int) -> np.ndarray:
    """(2R+1) x (2R+1) window centred on (r, c), NaN outside the image (only the window is padded)."""
    win = np.full((2 * R + 1, 2 * R + 1), np.nan, dtype=float)
    r0, r1 = max(r - R, 0), min(r + R + 1, I.shape[0])
    c0, c1 = max(c - R, 0), min(c + R + 1, I.shape[1])
    win[r0 - (r - R):r1 - (r - R), c0 - (c - R):c1 - (c - R)] = I[r0:r1, c0:c1]
    return win


def _otsu(v: np.ndarray) -> float:
    from skimage.filters import threshold_otsu
    return float(threshold_otsu(v)) if np.ptp(v) > 0 else float(v.max())


def _runs(win, core, head, m, tau, R, p, others=None):
    """Per-ray runs: list of (angle_deg, length, mean_excess, rho, fades)."""
    y0, x0 = head
    out = []
    for k in range(p.n_rays):
        ang = k * 360.0 / p.n_rays
        dy, dx = -np.sin(np.radians(ang)), np.cos(np.radians(ang))
        vals, dist, s = [], [], 1
        while True:
            y, x = int(round(y0 + s * dy)), int(round(x0 + s * dx))
            if not (0 <= y < win.shape[0] and 0 <= x < win.shape[1]):
                break
            v = win[y, x]
            if others is not None and others[y, x]:  # reached another boat
                break
            if not np.isfinite(v) or v <= m + tau:
                break
            vals.append(v); dist.append(s)
            s += 1
        L = len(vals)
        if L == 0:
            out.append((ang, 0, 0.0, np.nan, False))
            continue
        vals = np.asarray(vals)
        excess = float(np.mean(vals - m))
        rises = vals[1:] / np.maximum(vals[:-1], 1e-9) - 1.0
        fades = bool(np.all(rises <= p.max_step_increase))
        rho = float(stats.spearmanr(dist, vals).statistic) if L >= 3 and np.ptp(vals) > 0 else np.nan
        out.append((ang, L, excess, rho, fades))
    return out


def classify_one(I: np.ndarray, r: int, c: int, p: WakeParams = WakeParams(),
                 exclude_deg: float = EXCLUDE_DEG, others: np.ndarray | None = None) -> dict:
    """Classify the boat at (r, c). ``others``: optional window-sized mask of other boats' pixels."""
    R = p.radius
    win = _window(I, r, c, R)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.hypot(yy, xx)

    # 2. background ring
    rad = R - p.ring_offset
    ring_vals = win[(np.abs(d - rad) <= p.ring_thickness / 2) & np.isfinite(win)]
    if ring_vals.size < 8:
        return {"label": "U", "reason": "too little water around the boat"}
    ring_vals = np.sort(ring_vals)[: max(1, int(np.floor(ring_vals.size * (1 - p.ring_clip_top))))]
    m = float(np.median(ring_vals))
    sig = float(1.4826 * np.median(np.abs(ring_vals - m)))

    # 3. core and head
    v = win[np.isfinite(win)]
    T = max(float(np.percentile(v, p.core_pct)), _otsu(v))
    raw = np.isfinite(win) & (win > T)
    opened = ndimage.binary_opening(raw, structure=ndimage.generate_binary_structure(2, 1))
    core_all = opened if opened.any() else raw
    lab, n = ndimage.label(core_all, structure=np.ones((3, 3)))
    if n == 0:
        return {"label": "U", "reason": "no core above threshold", "m": m, "sigma": sig}
    # component containing the detection, else the nearest one
    if lab[R, R]:
        keep = lab[R, R]
    else:
        cy, cx = ndimage.center_of_mass(core_all, lab, range(1, n + 1)), None
        keep = 1 + int(np.argmin([np.hypot(a - R, b - R) for a, b in cy]))
    core = lab == keep
    cw = np.where(core, win, -np.inf)
    head = np.unravel_index(int(np.argmax(cw)), win.shape)
    core_px = int(core.sum())
    delta = float(np.nanmean(win[core]) - m)

    # 4. wake scan
    tau = max(p.tau_abs, p.k_sigma * sig)
    if others is not None:
        others = others & ~ndimage.binary_dilation(core, iterations=1)
    runs = _runs(win, core, head, m, tau, R, p, others)
    df = pd.DataFrame(runs, columns=["angle", "L", "E", "rho", "fades"])
    df["valid"] = (df.L > 0) & df.fades & (df.E > p.run_min_excess) & (df.rho.fillna(-1) <= p.max_rho)
    longest_raw = int(df.L.max())
    raw_best = df.loc[df.L.idxmax()]

    res = dict(head_row=int(r - R + head[0]), head_col=int(c - R + head[1]), m=m, sigma=sig, tau=tau,
               core_px=core_px, delta=delta, longest_run=longest_raw, longest_run_excess=float(raw_best.E),
               L_star=0, theta_star=np.nan, E_star=0.0, rho_star=np.nan, uniqueness=np.nan, wake_ok=False)
    valid = df[df.valid]
    if len(valid):
        best = valid.loc[valid.L.idxmax()]
        sep = np.abs((df.angle - best.angle + 180) % 360 - 180)
        others = df.L[sep > exclude_deg]
        L2 = int(others.max()) if len(others) else 0
        uniq = np.inf if L2 == 0 else best.L / L2
        res.update(L_star=int(best.L), theta_star=float(best.angle), E_star=float(best.E),
                   rho_star=float(best.rho), uniqueness=float(uniq),
                   wake_ok=bool(uniq >= p.uniqueness and best.E >= p.moving_min_excess))

    # 5. rule
    if (res["wake_ok"] and res["L_star"] >= p.min_wake_px) or longest_raw >= p.long_wake_px:
        label = "M"
    elif (core_px <= p.standing_max_core_px and delta <= p.standing_max_contrast
          and longest_raw <= p.standing_max_wake_px and res["longest_run_excess"] <= p.standing_max_excess):
        label = "S"
    else:
        label = "U"
    res["label"] = label
    return res


def classify(I: np.ndarray, points: pd.DataFrame, p: WakeParams = WakeParams(),
             smooth_sigma: float | None = None, stop_at_other_boats: bool = False) -> pd.DataFrame:
    """Classify every point (columns ``row``, ``col``) on intensity image ``I`` (from ``intensity``)."""
    Is = smooth(I, p.gauss_sigma if smooth_sigma is None else smooth_sigma)
    R = p.radius
    boats = None
    if stop_at_other_boats:
        boats = np.zeros(I.shape, bool)
        boats[points["row"].to_numpy(int), points["col"].to_numpy(int)] = True
        boats = ndimage.binary_dilation(boats, iterations=1).astype(float)
    rows = []
    for a, b in zip(points["row"], points["col"]):
        a, b = int(a), int(b)
        win_others = None
        if boats is not None:
            win_others = _window(boats, a, b, R) == 1      # outside the image: no boat
            win_others[R - 1:R + 2, R - 1:R + 2] = False       # this boat
        rows.append(classify_one(Is, a, b, p, others=win_others))
    out = pd.concat([points.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return out


def sensitivity(wake_lengths, thresholds=(2, 3, 4, 5), baseline: int = 3) -> pd.DataFrame:
    """Table 2: boats called moving under the simplified rule 'wake length >= threshold'."""
    L = np.asarray(wake_lengths)
    moving = {t: int((L >= t).sum()) for t in thresholds}
    base = moving[baseline]
    return pd.DataFrame({"threshold_px": list(moving), "moving": list(moving.values()),
                         "pct_moving": [100 * v / len(L) for v in moving.values()],
                         "change_from_baseline_pct": [100 * (v - base) / base if base else np.nan
                                                      for v in moving.values()]})


def params_dict(p: WakeParams = WakeParams()) -> dict:
    return asdict(p)
