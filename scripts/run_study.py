"""Run detection on every downloaded date and write the tables and maps.

    python scripts/run_study.py --scenes data/scenes --out results
    python scripts/run_study.py --scenes data/scenes --out results --limits limits.json --model unet.pt

Outputs in --out:
  detections/S2_YYYYMMDD.csv     one row per boat: row, col, x, y (UTM 32N), label (M/S/U), wake features
  detections/S1_YYYYMMDD.csv     Sentinel-1 CFAR detections with the `fixed` flag
  counts_by_season.csv           Figure 5 counterpart
  counts_summer_by_day_type.csv  Figure 7 counterpart
  per_date.csv                   both sensors per date, with times, coverage and cloud over water
  wri_*.npy, wti_*.npy           index grids (100 m), 0-1, for summer, winter, summer weekdays/weekends

Without --limits the threshold stage uses generic limits and without --model the U-Net stage is
skipped; the README explains what that means for the numbers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lagoonboats import download, indices, preprocess, study, threshold
from lagoonboats.config import study_dates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limits", help="JSON with per-band 'low' and 'high' reflectance (R, G, B)")
    ap.add_argument("--model", help="trained U-Net weights (.pt)")
    ap.add_argument("--area", help="GeoJSON (EPSG:32632) of the study area; default: the approximate lagoon polygon in the package")
    ap.add_argument("--method", choices=["improved", "paper"], default="improved",
                    help="improved (default): classifier trained on the reference set; paper: the published rule")
    ap.add_argument("--single-date", action="store_true", help="improved method without recurrence across dates")
    ap.add_argument("--no-maps", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "detections").mkdir(parents=True, exist_ok=True)
    limits = None
    if a.limits:
        j = json.loads(Path(a.limits).read_text())
        limits = threshold.BandLimits(np.array(j["low"]), np.array(j["high"]))
    model = None
    if a.model:
        from lagoonboats import unet
        model = unet.load(a.model)

    dates = study_dates()
    any_scene = download.load(next(Path(a.scenes).glob("S2_*.tif")))
    transform = any_scene["transform"]
    region = preprocess.lagoon_area(transform, any_scene["B03"].shape, a.area)
    del any_scene
    s2, water, valid = study.run_s2(a.scenes, limits=limits, model=model, region=region,
                                    method=a.method, use_recurrence=not a.single_date)
    cloud = {}
    for d, det in s2.items():
        x, y = transform * (det["col"].to_numpy() + 0.5, det["row"].to_numpy() + 0.5)
        det.assign(x=x, y=y).to_csv(out / "detections" / f"S2_{d.replace('-', '')}.csv", index=False)
        scl = download.load(Path(a.scenes) / f"S2_{d.replace('-', '')}.tif")["SCL"]
        lagoon = region & np.isfinite(scl)
        cloud[d] = float(np.isin(scl[lagoon], (8, 9, 10)).mean()) if lagoon.any() else np.nan
    union = np.logical_or.reduce([w.unpack() for w in water.values()])
    s1t = study.run_s1(a.scenes, union)
    for d, t in s1t.groupby("date"):
        x, y = transform * (t["col"].to_numpy() + 0.5, t["row"].to_numpy() + 0.5)
        t.assign(x=x, y=y).to_csv(out / "detections" / f"S1_{d.replace('-', '')}.csv", index=False)
    inv_path = Path(a.scenes) / "inventory.csv"
    inv = pd.read_csv(inv_path) if inv_path.exists() else None
    per = study.compare(s2, valid, s1t, inv)
    per["cloud_over_water"] = per["date"].map(cloud).round(3)
    per.to_csv(out / "per_date.csv", index=False)
    indices.counts_by_group(s2, dates, "season").to_csv(out / "counts_by_season.csv")
    summer = {d: v for d, v in s2.items() if dates.set_index(dates.date.dt.strftime("%Y-%m-%d")).loc[d, "season"] == "summer"}
    indices.counts_by_group(summer, dates, "day_type").to_csv(out / "counts_summer_by_day_type.csv")
    print(per.to_string())

    if not a.no_maps:
        meta = dates.set_index(dates.date.dt.strftime("%Y-%m-%d"))
        groups = {"summer": [d for d in s2 if meta.loc[d, "season"] == "summer"],
                  "winter": [d for d in s2 if meta.loc[d, "season"] == "winter"],
                  "summer_weekday": [d for d in summer if meta.loc[d, "day_type"] == "weekday"],
                  "summer_weekend": [d for d in summer if meta.loc[d, "day_type"] == "weekend"]}
        for name, ds in groups.items():
            for label, idx in (("S", "wri"), ("M", "wti")):
                dens = indices.group_density({d: s2[d] for d in ds}, union.shape, {d: valid[d] for d in ds}, union, label)
                np.save(out / f"{idx}_{name}.npy", indices.kriging_map(dens, union))


if __name__ == "__main__":
    main()
