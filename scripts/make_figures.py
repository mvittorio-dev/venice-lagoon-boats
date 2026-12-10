"""Figures for the README from the outputs of run_study.py.

    python scripts/make_figures.py --results results --scenes data/scenes --out docs/figures

per_date.png   Sentinel-2 boats (moving, standing; unclassified with the paper's method) and Sentinel-1 bright targets per date
indices.png    WTI and WRI for summer and winter (the counterpart of Figure 4 of the paper)
s1_vs_s2.png   Venice and the Lido inlet on one day, Sentinel-2 at ~10:10 UTC and Sentinel-1 hours later;
               the area outside the lagoon (not searched) is dimmed
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lagoonboats import download, preprocess, s1

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
COL = {"moving": "#3d8bfd", "standing": "#f39c12", "unclassified": "#c4c4c4", "s1": "#2a2a2a"}


def per_date(res: Path, out: Path):
    d = pd.read_csv(res / "per_date.csv").sort_values("date").reset_index(drop=True)
    x = np.arange(len(d))
    fig, (ax, ax1) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    bottom = np.zeros(len(d))
    for k in ("moving", "standing", "unclassified"):
        v = d[f"s2_{k}"].to_numpy()
        if not v.any():                  # the improved method labels every boat
            continue
        ax.bar(x, v, bottom=bottom, color=COL[k], width=0.7, label=k)
        bottom += v
    for xi in np.flatnonzero(d["cloud_over_water"].to_numpy() > 0.5):
        ax.text(xi, bottom[xi] + 40, "cloud", ha="center", va="bottom", fontsize=7, color="#555555", rotation=90)
    ax.set_ylabel("Sentinel-2\ndetections")
    ax.set_title("Sentinel-2 sees hundreds of boats a day over the lagoon; Sentinel-1, a few bright vessels")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), title="Sentinel-2 label", title_fontsize=8)
    ax.set_ylim(0, bottom.max() * 1.12)
    has = d["s1_not_fixed"].notna().to_numpy()
    ax1.vlines(x[has], 0, d.loc[has, "s1_not_fixed"], color=COL["s1"], lw=1)
    ax1.scatter(x[has], d.loc[has, "s1_not_fixed"], s=14, color=COL["s1"], zorder=3)
    for xi in x[~has]:
        ax1.text(xi, 2, "no pass", ha="center", va="bottom", fontsize=7, color="#777777", rotation=90)
    ax1.set_ylabel("Sentinel-1\nbright targets")
    ax1.set_ylim(0, max(10, d["s1_not_fixed"].max() * 1.15))
    labels = [f"{r.date[2:]} {'S' if r.season == 'summer' else 'W'}{'e' if r.day_type == 'weekend' else ''}" for r in d.itertuples()]
    ax1.set_xticks(x, labels, rotation=90)
    ax1.margins(x=0.01)
    fig.text(0.0, -0.12, "S summer, W winter, e weekend. Sentinel-1 passes hours before or after Sentinel-2. "
                         + ("Paper's method with generic limits and no U-Net:\ncounts illustrate the pipeline, not the paper's results."
                            if d["s2_unclassified"].any() else
                            "Improved detector (docs/accuracy.md).\n\"cloud\": over half the lagoon flagged as cloud or haze; boats are still searched for under haze.\nStanding counts on shallow, bottom-visible water are the least certain."),
             fontsize=7, color="#555555", va="top")
    fig.savefig(out / "per_date.png")
    plt.close(fig)


def index_maps(res: Path, out: Path):
    from matplotlib.colors import PowerNorm
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.0))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e6e6e6")                     # land, sea and islands
    for ax, (f, t) in zip(axes, (("wti_summer", "WTI, summer"), ("wri_summer", "WRI, summer"),
                                 ("wti_winter", "WTI, winter"), ("wri_winter", "WRI, winter"))):
        m = np.load(res / f"{f}.npy")
        im = ax.imshow(m, cmap=cmap, norm=PowerNorm(0.5, vmin=0, vmax=1), interpolation="nearest")
        ax.set_title(t)
        ax.set_axis_off()
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02, ticks=[0, 0.1, 0.25, 0.5, 1])
    cb.set_label("Index, 0-1 (square-root colour scale)")
    fig.suptitle("Moving (WTI) and standing (WRI) boats, summer and winter", x=0.01, ha="left", fontsize=9)
    fig.savefig(out / "indices.png")
    plt.close(fig)


def s1_vs_s2(res: Path, scenes: Path, out: Path, date="2024-07-28", centre=(12.37, 45.42), size=600):
    from pyproj import Transformer
    tag = date.replace("-", "")
    a = download.load(scenes / f"S2_{tag}.tif")
    b = download.load(scenes / f"S1_{tag}.tif")
    x, y = Transformer.from_crs(4326, 32632, always_xy=True).transform(*centre)
    col, row = ~a["transform"] * (x, y)
    r, c = int(row) - size // 2, int(col) - size // 2
    sl = (slice(r, r + size), slice(c, c + size))
    from rasterio.transform import Affine
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    study = preprocess.lagoon_area(a["transform"] * Affine.translation(c, r), (size, size))   # the lagoon polygon
    dim = lambda img: np.where(study[..., None] if img.ndim == 3 else study, img, 0.35 * img + 0.65 * 0.55)
    rgb = dim(np.clip(np.nan_to_num(np.dstack([a["B04"][sl], a["B03"][sl], a["B02"][sl]])) / 0.15, 0, 1))
    vv = dim(np.clip((s1.to_db(b["VV"][sl]) + 25) / 25, 0, 1))
    outside = [Patch(facecolor="#bdbdbd", edgecolor="white", linestyle="--", label="outside the study area (open sea, land beyond the lagoon)")]
    d2 = pd.read_csv(res / "detections" / f"S2_{tag}.csv")
    d1p = res / "detections" / f"S1_{tag}.csv"
    d1 = pd.read_csv(d1p) if d1p.exists() else pd.DataFrame(columns=["row", "col", "fixed"])
    inw = lambda t: t[(t.row >= r) & (t.row < r + size) & (t.col >= c) & (t.col < c + size)]
    d2, d1 = inw(d2), inw(d1)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.75))
    axes[0].imshow(rgb)
    for k, m in (("moving", "M"), ("standing", "S")):
        e = d2[d2.label == m]
        axes[0].scatter(e.col - c, e.row - r, s=16, facecolors="none", edgecolors=COL[k], lw=0.8, label=f"{k} ({len(e)})")
    axes[0].set_title(f"Sentinel-2, {a.get('time_utc', '')[11:16]} UTC")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.01), ncols=2)
    axes[1].imshow(vv, cmap="gray", vmin=0, vmax=1)
    e = d1[~d1.fixed.astype(bool)] if len(d1) else d1
    axes[1].scatter(e.col - c, e.row - r, s=16, facecolors="none", edgecolors="#ffcc00", lw=1.2, label=f"bright targets ({len(e)})")
    axes[1].set_title(f"Sentinel-1 VV, {b.get('time_utc', '')[11:16]} UTC")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0, -0.01))
    for ax in axes:
        ax.contour(study.astype(float), levels=[0.5], colors="white", linewidths=0.8, linestyles="--")
        ax.set_axis_off()
    fig.legend(handles=outside, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(f"Venice and the Lido inlet, {date} (6 km across)", x=0.01, ha="left", fontsize=9)
    fig.savefig(out / "s1_vs_s2.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_date(Path(a.results), out)
    index_maps(Path(a.results), out)
    s1_vs_s2(Path(a.results), Path(a.scenes), out)


if __name__ == "__main__":
    main()
