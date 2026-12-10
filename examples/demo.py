"""Run every step on synthetic scenes with known boats (no download, about 10 seconds).

    python examples/demo.py
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from lagoonboats import pipeline, s1, synthetic, threshold, wake

# --- Sentinel-2: threshold candidates, then moving / standing from wakes -------------------
sc, truth = synthetic.s2_scene(seed=0)
rgb = pipeline.rgb_of(sc)
limits = threshold.learn_limits(rgb, synthetic.boat_mask(truth, rgb.shape[:2]))   # from "annotations"
det = pipeline.detect_s2(sc, limits=limits)
d, i = cKDTree(truth[["row", "col"]]).query(det[["row", "col"]])
det["truth"] = np.where(d <= 2, truth.kind.values[i], "false alarm")
print(f"Sentinel-2: {len(truth)} boats, {len(det)} detections, "
      f"{len(set(i[d <= 2]))} boats found, {(det.truth == 'false alarm').sum()} false alarms")
print(pd.crosstab(det.truth.rename("true"), det.label.rename("label (M moving, S standing, U unclassified)")))

# --- Table 2: sensitivity of the moving share to the wake-length threshold -----------------
print("\nWake-length sensitivity on the detected boats:")
print(wake.sensitivity(det["L_star"]).round(1).to_string(index=False))

# --- Sentinel-1: CFAR finds large vessels, rarely small boats; piles recur on every date ---
dets, truths = {}, {}
for seed in range(6):
    r, t = synthetic.s1_scene(seed=seed)
    dets[seed], truths[seed] = s1.detect(r["VV"], r["VH"], r["water"]), t
allp = s1.persistent(dets)
rows = []
for seed, t in truths.items():
    dd = allp[allp.date == seed]
    dist, _ = cKDTree(dd[["row", "col"]]).query(t[["row", "col"]])
    for kind in ("large", "small", "pile"):
        rows.append({"kind": kind, "found": (dist[t.kind.values == kind] <= 3).mean()})
print("\nSentinel-1 share found by CFAR (6 synthetic dates):")
print(pd.DataFrame(rows).groupby("kind").found.mean().round(2).to_string())
print(f"detections flagged as fixed (seen on >= 30% of dates): {allp.fixed.sum()} of {len(allp)}")
