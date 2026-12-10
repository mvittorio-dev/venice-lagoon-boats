"""Score the paper's rule and the improved detector on the reference set (docs/accuracy.md).

    python scripts/evaluate_reference.py                 # scores, as in docs/accuracy.md
    python scripts/evaluate_reference.py --rebuild       # also rewrite the packaged feature table

Reads data/reference/<crop>.tif and data/reference/reference_labels.csv. The improved detector is
scored leave-one-area-out: each of the five areas is scored by models trained on the other four,
so no area is scored by a model that saw it. Scoring is restricted to the central 300 x 300 px of
each crop (the labelled area); a detection within 2 px of a reference boat is a hit, detections on
"unsure" spots are ignored, detections on anything else are false alarms.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from lagoonboats import config as cfg, improved, pipeline

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "data" / "reference"
TABLE = ROOT / "src" / "lagoonboats" / "data" / "reference_features.csv"
CROPS = ["venice_summer", "venice_winter", "south_chioggia", "north_burano", "north_shallows"]
LO, HI, TOL = 50, 350, 2.0


def load_crop(crop):
    import rasterio
    with rasterio.open(REF_DIR / f"{crop}.tif") as src:
        a = {d: src.read(i + 1) for i, d in enumerate(src.descriptions)}
    sc = {b: np.where(a[b] > 0, a[b] / 10000, np.nan).astype("float32") for b in ("B02", "B03", "B04", "B08")}
    sc["SCL"] = a["SCL"].astype("float32")
    return sc, a["water"].astype(bool)


def build_table(labels):
    parts = []
    for crop in CROPS:
        sc, water = load_crop(crop)
        sub = labels[labels.crop == crop].reset_index(drop=True)
        f = improved.features(sc, water, sub[["row", "col"]])
        parts.append(pd.concat([sub, f.drop(columns=["row", "col"])], axis=1))
    return pd.concat(parts, ignore_index=True)


def score(dets, labels):
    tp = fp = fn = 0
    pairs = []
    for crop in CROPS:
        d = dets[crop]
        d = d[(d.row >= LO) & (d.row < HI) & (d.col >= LO) & (d.col < HI)]
        r = labels[labels.crop == crop]
        boats, unsure = r[r.ref.isin(["M", "S"])], r[r.ref == "unsure"]
        tb, tu = cKDTree(boats[["row", "col"]]), cKDTree(unsure[["row", "col"]]) if len(unsure) else None
        used = set()
        for _, x in d.iterrows():
            hit = next((j for j in tb.query_ball_point([x.row, x.col], TOL) if j not in used), None)
            if hit is not None:
                used.add(hit); tp += 1; pairs.append((boats.iloc[hit].ref, x.label))
            elif tu is not None and tu.query_ball_point([x.row, x.col], TOL):
                continue
            else:
                fp += 1
        fn += len(boats) - len(used)
    lab = [(a, b) for a, b in pairs if b in ("M", "S")]
    correct = sum(a == b for a, b in lab)
    return {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
            "tp": tp, "fp": fp, "fn": fn, "label_agreement": correct / len(lab) if lab else np.nan,
            "unclassified": np.mean([b == "U" for _, b in pairs]) if pairs else np.nan,
            "found_and_correct": correct, "boats": tp + fn}


def paper_dets():
    out = {}
    for crop in CROPS:
        sc, water = load_crop(crop)
        sc["water"] = pipeline.scene_water({k: v for k, v in sc.items()}) & ndimage.binary_dilation(water, iterations=5)
        out[crop] = pipeline.detect_s2(sc, method="paper", settings=cfg.Settings())
    return out


def loco_dets(table, cols):
    from sklearn.ensemble import RandomForestClassifier
    lab = table[table.ref != "unsure"]
    y = lab.ref.isin(["M", "S"]).astype(int)
    out = {}
    for test in CROPS:
        tr, ytr, te = lab[lab.crop != test], y[lab.crop != test], table[table.crop == test]
        m1 = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0).fit(tr[cols], ytr)
        b = tr[ytr == 1]
        m2 = RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0).fit(b[cols], (b.ref == "M").astype(int))
        d = te[["row", "col"]].copy()
        d["p_boat"], d["p_moving"] = m1.predict_proba(te[cols])[:, 1], m2.predict_proba(te[cols])[:, 1]
        d = d[(d.p_boat >= 0.5) & (te.z.to_numpy() >= 4)]       # the detector's own candidate gate
        d["label"] = np.where(d.p_moving >= 0.5, "M", "S")
        out[test] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="recompute features and rewrite the packaged table")
    a = ap.parse_args()
    labels = pd.read_csv(REF_DIR / "reference_labels.csv")
    if a.rebuild:
        table = build_table(labels)
        table.to_csv(TABLE, index=False)
    else:
        table = pd.read_csv(TABLE)
    rows = {"paper rule (generic limits)": score(paper_dets(), labels),
            "improved, single date": score(loco_dets(table, improved.FEATURES), labels),
            "improved, with recurrence": score(loco_dets(table, improved.FEATURES + ["recurrence"]), labels)}
    t = pd.DataFrame(rows).T
    try:
        from statsmodels.stats.proportion import proportion_confint as ci
        for k in rows:
            r = rows[k]
            lo, hi = ci(r["tp"], r["tp"] + r["fp"], method="wilson"); t.loc[k, "precision_95ci"] = f"{lo:.2f}-{hi:.2f}"
            lo, hi = ci(r["tp"], r["tp"] + r["fn"], method="wilson"); t.loc[k, "recall_95ci"] = f"{lo:.2f}-{hi:.2f}"
    except ImportError:
        pass
    print(t.to_string())
    t.to_csv(REF_DIR / "scores.csv")


if __name__ == "__main__":
    main()
