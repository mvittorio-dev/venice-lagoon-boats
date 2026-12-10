"""Cut 256 x 256 patches from downloaded Sentinel-2 scenes, ready for annotation in a GIS.

    python scripts/make_patches.py --scenes data/scenes --out annotations --per-scene 20

Each patch is a 3-band GeoTIFF (red, green, blue reflectance) named <date>_<row>_<col>.tif.
Draw boat pixels as a 1-band GeoTIFF mask (1 = boat, 0 = not boat) on the same grid and save it
as <date>_<row>_<col>_mask.tif next to the patch. Patches are drawn at random from the lagoon,
with half of them centred on bright candidates so that annotators see boats, not only water.
"""
import argparse
from pathlib import Path

import numpy as np

from lagoonboats import download, pipeline, preprocess, threshold


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--out", default="annotations")
    ap.add_argument("--per-scene", type=int, default=20)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import rasterio
    from rasterio.windows import Window
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for f in sorted(Path(a.scenes).glob("S2_*.tif")):
        sc = download.load(f)
        region = preprocess.lagoon_area(sc["transform"], sc["B03"].shape)
        water = pipeline.scene_water(sc) & region
        cand = threshold.detect(pipeline.rgb_of(sc), pipeline.default_limits(), water)
        H, W = water.shape
        half, n = a.size // 2, a.per_scene
        centres = list(cand.sample(min(n // 2, len(cand)), random_state=a.seed)[["row", "col"]].itertuples(index=False)) if len(cand) else []
        rr, cc = np.nonzero(water)
        for k in rng.choice(len(rr), size=n - len(centres), replace=False) if len(rr) else []:
            centres.append((rr[k], cc[k]))
        with rasterio.open(f) as src:
            for r, c in centres:
                r0, c0 = int(np.clip(r - half, 0, H - a.size)), int(np.clip(c - half, 0, W - a.size))
                win = Window(c0, r0, a.size, a.size)
                data = np.stack([src.read(i, window=win) for i in (3, 2, 1)])     # B04, B03, B02
                prof = src.profile | {"count": 3, "height": a.size, "width": a.size,
                                      "transform": src.window_transform(win)}
                name = out / f"{f.stem[3:]}_{r0}_{c0}.tif"
                with rasterio.open(name, "w", **prof) as dst:
                    dst.write(data)
        print(f.name, len(centres), "patches")


if __name__ == "__main__":
    main()
