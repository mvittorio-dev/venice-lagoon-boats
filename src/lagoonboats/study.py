"""Run the study over a folder of downloaded scenes (scripts/download_scenes.py output).

- ``run_s2``: detections per Sentinel-2 date, labelled Moving / Standing / Unclassified;
- ``run_s1``: CFAR detections per Sentinel-1 date, with fixed scatterers flagged across dates;
- ``compare``: one row per date with both sensors' counts, acquisition times and coverage.

Both sensors are restricted to the same water: the Sentinel-2 water mask of the date (or, for
Sentinel-1, the union of all Sentinel-2 water masks), shrunk by the same shore buffer, so the
counts refer to the same area. Where a Sentinel-2 scene has no data (the western lagoon on the
10:08 UTC orbit), Sentinel-1 detections there are excluded from the comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import download, pipeline, s1
from .config import Settings, study_dates


def _tag(d: str) -> str:
    return d.replace("-", "")


class Packed:
    """A boolean mask stored as bits (8 x smaller); ``unpack()`` gives the array back.
    Masks are kept for every date, so packing keeps memory flat for the whole lagoon."""

    def __init__(self, mask: np.ndarray):
        self.shape = mask.shape
        self.bits = np.packbits(mask, axis=None)

    def unpack(self) -> np.ndarray:
        return np.unpackbits(self.bits, count=self.shape[0] * self.shape[1]).reshape(self.shape).astype(bool)


def _unpack(m):
    return m.unpack() if isinstance(m, Packed) else m


def run_s2(scene_dir, dates=None, limits=None, model=None, settings: Settings = Settings(),
           stop_at_other_boats: bool = False, region: np.ndarray | None = None, pack: bool = True,
           method: str = "improved", use_recurrence: bool = True):
    """Return ({date: detections}, {date: water mask}, {date: clear-observation mask}).

    ``method="improved"`` (default) uses the classifier of ``improved.py``; with
    ``use_recurrence`` a first pass maps bright spots on every date, so that each candidate gets the
    share of the other clear dates with a bright spot at the same place (fixed objects recur, boats
    do not). ``method="paper"`` runs the published pipeline (``limits``, ``model``).
    ``region``: mask of the study area (the lagoon polygon). Masks are kept packed (``Packed``).
    """
    from . import improved
    scene_dir = Path(scene_dir)
    dates = [d for d in (dates or study_dates().date.dt.strftime("%Y-%m-%d").tolist())
             if (scene_dir / f"S2_{_tag(d)}.tif").exists()]

    def water_of(sc):
        w = pipeline.improved_water(sc) if method == "improved" else pipeline.scene_water(sc)
        return w & region if region is not None else w

    hot, clear, hot_n, clear_n = {}, {}, None, None
    if method == "improved" and use_recurrence and len(dates) > 1:
        for d in dates:                                   # pass 1: bright spots on every date
            sc = download.load(scene_dir / f"S2_{_tag(d)}.tif")
            w = water_of(sc)
            h = improved.hot_map(sc, w) & w
            hot[d], clear[d] = Packed(h), Packed(w)
            hot_n = h.astype("uint16") if hot_n is None else hot_n + h
            clear_n = w.astype("uint16") if clear_n is None else clear_n + w
            del sc

    dets, waters, valid = {}, {}, {}
    for d in dates:                                       # pass 2: detection
        sc = download.load(scene_dir / f"S2_{_tag(d)}.tif")
        w = water_of(sc)
        sc["water"] = w
        rec = None
        if d in hot:
            others = clear_n - clear[d].unpack()
            with np.errstate(invalid="ignore", divide="ignore"):
                rec = np.where(others > 0, (hot_n - hot[d].unpack()) / others, np.nan).astype("float32")
        if method == "improved":
            dets[d] = pipeline.detect_s2(sc, method="improved", recurrence=rec)
        else:
            dets[d] = pipeline.detect_s2(sc, limits=limits, model=model, settings=settings,
                                         stop_at_other_boats=stop_at_other_boats, method="paper")
        # "observed" = data and no cloud, so that index maps and comparisons use clear water only
        v = np.isfinite(sc["B03"]) & ~pipeline.cloud_mask(sc)
        waters[d], valid[d] = (Packed(w), Packed(v)) if pack else (w, v)
        del sc, rec
    return dets, waters, valid


def run_s1(scene_dir, water: np.ndarray, dates=None, settings: Settings = Settings(),
           min_fraction: float = 0.3, bright_only: bool = True):
    """CFAR on every Sentinel-1 date (bright targets only, by default); one table with ``date``
    and ``fixed`` columns."""
    scene_dir = Path(scene_dir)
    dates = dates or study_dates().date.dt.strftime("%Y-%m-%d").tolist()
    per = {}
    for d in dates:
        f = scene_dir / f"S1_{_tag(d)}.tif"
        if f.exists():
            sc = download.load(f)
            t = s1.detect(sc["VV"], sc["VH"], s1.water_from_vv(sc["VV"], water), settings.cfar, shore_buffer_px=0)
            per[d] = t[t["bright"]] if bright_only else t
    return s1.persistent(per, min_fraction=min_fraction)


def compare(s2_dets: dict, s2_valid: dict, s1_table: pd.DataFrame, inventory: pd.DataFrame | None = None):
    """Counts per date for both sensors, over the area Sentinel-2 observed that day."""
    meta = study_dates().assign(date=lambda t: t.date.dt.strftime("%Y-%m-%d")).set_index("date")
    rows = []
    for d, det in s2_dets.items():
        lab = det["label"].value_counts()
        r = {"date": d, "season": meta.loc[d, "season"], "day_type": meta.loc[d, "day_type"],
             "s2_total": len(det), "s2_moving": int(lab.get("M", 0)), "s2_standing": int(lab.get("S", 0)),
             "s2_unclassified": int(lab.get("U", 0))}
        t = s1_table[s1_table["date"] == d] if len(s1_table) else s1_table
        if len(t):
            seen = _unpack(s2_valid[d])[t["row"].to_numpy(int), t["col"].to_numpy(int)]
            t = t[seen]
            r.update(s1_total=len(t), s1_fixed=int(t["fixed"].sum()), s1_not_fixed=int((~t["fixed"]).sum()))
        rows.append(r)
    out = pd.DataFrame(rows)
    if inventory is not None and len(inventory):
        keep = [c for c in ("date", "s2_time_utc", "s2_coverage", "s1_time_utc", "s1_orbit", "s1_platform") if c in inventory]
        out = out.merge(inventory[keep], on="date", how="left")
    return out.sort_values("date").reset_index(drop=True)
