"""Score both methods against the authors' own boat annotations (docs/accuracy.md).

    python scripts/evaluate_annotations.py --scenes data/scenes

Annotations: 219 boat outlines drawn by the authors on 28 July, 14 September and 21 September 2024
(data/annotations/authors_boat_annotations.gpkg, UTM 33N as drawn). Only boats inside the lagoon
polygon are scored; outlines at sea are left out, because the study area is the lagoon.

- The window is the annotated area plus 1 km, on the repository's lagoon grid.
- Improved detector: models trained on the reference set without the ``venice_summer`` crop, which
  overlaps the annotated area, so nothing scored here was used to train it. Recurrence comes from all
  22 dates in the scenes folder.
- Paper rule: threshold stage and wake rule, with limits learned from the annotations of the other
  two dates (leave-one-date-out) and with generic limits; no U-Net.

A boat is found when a detection falls on its outline or within 1 px (10 m) of it. The annotations
are not a complete census (both methods detect many more objects in the same area, not checked one
by one), so the script reports recall and the number of detections, not precision.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
from rasterio.transform import Affine
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier

from lagoonboats import config as cfg, download, improved, pipeline, preprocess, threshold

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations" / "authors_boat_annotations.gpkg"
TABLE = ROOT / "src" / "lagoonboats" / "data" / "reference_features.csv"
POLYGON = ROOT / "src" / "lagoonboats" / "data" / "lagoon_area.geojson"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True, help="folder with S2_YYYYMMDD.tif for the 22 dates")
    ap.add_argument("--out", default=str(ROOT / "data" / "annotations" / "scores.csv"))
    a = ap.parse_args()
    scenes = Path(a.scenes)

    g = download.lagoon_grid()
    ann = gpd.read_file(ANN).to_crs(32632)
    lagoon = gpd.read_file(POLYGON).to_crs(32632).union_all()
    ann = ann[ann.geometry.centroid.within(lagoon)]
    dates = sorted(ann.date.unique())
    x0, y0, x1, y1 = ann.total_bounds + np.array([-1000, -1000, 1000, 1000])
    c0, r0 = ~g.transform * (x0, y1)
    c1, r1 = ~g.transform * (x1, y0)
    r0, c0, r1, c1 = int(r0), int(c0), int(np.ceil(r1)), int(np.ceil(c1))
    T = g.transform * Affine.translation(c0, r0)
    H, W = r1 - r0, c1 - c0
    region = preprocess.lagoon_area(T, (H, W))

    def load(d):
        sc = download.load(scenes / f"S2_{d.replace('-', '')}.tif")
        out = {b: np.asarray(sc[b][r0:r1, c0:c1], "float32") for b in ("B02", "B03", "B04", "B08", "SCL")}
        out["transform"] = T
        return out

    def outlines(d):
        p = ann[ann.date == d].reset_index(drop=True)
        return p, rasterio.features.rasterize(((geom, i + 1) for i, geom in enumerate(p.geometry)),
                                              out_shape=(H, W), transform=T, all_touched=True, dtype="int32")

    # recurrence over all study dates
    hot_n = clear_n = None
    hot, clear = {}, {}
    for d in [str(x)[:10] for x in cfg.study_dates()["date"]]:
        sc = load(d)
        w = pipeline.improved_water(sc) & region
        hot[d], clear[d] = improved.hot_map(sc, w) & w, w
        hot_n = hot[d].astype("uint16") if hot_n is None else hot_n + hot[d]
        clear_n = w.astype("uint16") if clear_n is None else clear_n + w

    ref = pd.read_csv(TABLE)
    ref = ref[(ref["ref"] != "unsure") & (ref["crop"] != "venice_summer")]

    @lru_cache(maxsize=2)
    def models(with_rec):
        cols = improved.FEATURES + (["recurrence"] if with_rec else [])
        y = ref["ref"].isin(["M", "S"]).astype(int)
        m1 = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0).fit(ref[cols], y)
        b = ref[y == 1]
        m2 = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0).fit(
            b[cols], (b["ref"] == "M").astype(int))
        return m1, m2, cols

    improved.models = models

    def score(det, d, name):
        p, lab = outlines(d)
        near = ndimage.grey_dilation(lab, size=3)
        bx0, by0, bx1, by1 = p.total_bounds
        a0, b0 = ~T * (bx0, by1)
        a1, b1 = ~T * (bx1, by0)
        inside = (det.row >= int(b0)) & (det.row < np.ceil(b1)) & (det.col >= int(a0)) & (det.col < np.ceil(a1))
        det = det[inside]
        ids = {near[int(r), int(c)] for r, c in zip(det.row, det.col)} - {0}
        return {"date": d, "method": name, "annotated_boats": len(p), "found": len(ids),
                "recall": len(ids) / len(p), "detections_in_annotated_box": len(det)}

    rows = []
    for d in dates:
        sc = load(d)
        w = pipeline.improved_water(sc) & region
        others = clear_n - clear[d]
        rec = np.where(others > 0, (hot_n - hot[d]) / np.maximum(others, 1), np.nan).astype("float32")
        rows.append(score(improved.detect(sc, w, rec), d, "improved (not trained on this area)"))
        rgbs, masks = [], []
        for o in dates:
            if o != d:
                rgbs.append(pipeline.rgb_of(load(o)))
                masks.append(outlines(o)[1] > 0)
        limits = threshold.learn_limits(np.concatenate(rgbs, 0), np.concatenate(masks, 0))
        sp = dict(sc)
        sp["water"] = pipeline.scene_water(sc) & ndimage.binary_dilation(region, iterations=5)
        for lim, name in ((limits, "paper rule, limits from the annotations of the other dates"),
                          (None, "paper rule, generic limits")):
            rows.append(score(pipeline.detect_s2(dict(sp), method="paper", limits=lim, settings=cfg.Settings()), d, name))

    t = pd.DataFrame(rows)
    tot = t.groupby("method", sort=False)[["annotated_boats", "found", "detections_in_annotated_box"]].sum()
    tot["recall"] = tot.found / tot.annotated_boats
    print(t.round(2).to_string(index=False), "\n")
    print(tot.round(2).to_string())
    t.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
