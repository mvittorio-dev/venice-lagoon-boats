"""Run every step on synthetic scenes with known boats (no download, about 10 seconds).

    python examples/demo.py
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from lagoonboats import pipeline, s1, synthetic, threshold, wake

# --- Sentinel-2: the paper's method and the improved detector on the same scene -----------
sc, truth = synthetic.s2_scene(seed=0)
rgb = pipeline.rgb_of(sc)
limits = threshold.learn_limits(rgb, synthetic.boat_mask(truth, rgb.shape[:2]))   # from "annotations"


def report(name, det):
    d, i = cKDTree(truth[["row", "col"]]).query(det[["row", "col"]])
    det["truth"] = np.where(d <= 2, truth.kind.values[i], "false alarm")
    print(f"\n{name}: {len(truth)} boats, {len(det)} detections, "
          f"{len(set(i[d <= 2]))} boats found, {(det.truth == 'false alarm').sum()} false alarms")
    print(pd.crosstab(det.truth.rename("true"), det.label.rename("label (M moving, S standing, U unclassified)")))
    return det


det = report("Paper's method (threshold + wake rule)", pipeline.detect_s2(sc, limits=limits, method="paper"))
report("Improved detector (default)", pipeline.detect_s2(sc))
print("(Most of its false alarms here are the synthetic glint specks: 1-px spots equally bright in every\n"
      " band, which it reads as small standing boats. It is trained on real scenes; its accuracy there\n"
      " is in docs/accuracy.md. The paper's colour limits above were learned from this very scene.)")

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
