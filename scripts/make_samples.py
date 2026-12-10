"""Cut the small sample crops shipped in data/samples/ from downloaded scenes.

    python scripts/make_samples.py --scenes data/scenes --out data/samples

A 6 km x 6 km window over Venice, the Giudecca canal and the Lido inlet, on a summer weekend,
a summer weekday and a winter day. Sentinel-2: B02, B03, B04, B08 as uint16 reflectance x 10000,
SCL as uint8. Sentinel-1: VV and VH as int16 dB x 100. A few MB in all, CC BY 4.0, contains
modified Copernicus Sentinel data.
"""
import argparse
from pathlib import Path

import numpy as np

CENTRE_LONLAT = (12.37, 45.42)      # between Venice and the Lido inlet
SIZE_PX = 600
DATES = {"2024-07-28": "summer weekend", "2024-07-11": "summer weekday", "2023-12-19": "winter weekday"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default="data/scenes")
    ap.add_argument("--out", default="data/samples")
    a = ap.parse_args()
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    x, y = Transformer.from_crs(4326, 32632, always_xy=True).transform(*CENTRE_LONLAT)
    for d, what in DATES.items():
        tag = d.replace("-", "")
        for sensor, scale, dtype, nodata in (("S2", 10000, "uint16", 0), ("S1", 100, "int16", -32768)):
            f = Path(a.scenes) / f"{sensor}_{tag}.tif"
            if not f.exists():
                continue
            with rasterio.open(f) as src:
                r, c = src.index(x, y)
                win = Window(c - SIZE_PX // 2, r - SIZE_PX // 2, SIZE_PX, SIZE_PX)
                bands = list(src.descriptions)
                data = [src.read(i + 1, window=win) for i in range(len(bands))]
                prof = src.profile | {"height": SIZE_PX, "width": SIZE_PX, "transform": src.window_transform(win),
                                      "dtype": dtype, "nodata": nodata, "predictor": 2}
                tags = src.tags()
            arr = []
            for b, v in zip(bands, data):
                if b == "SCL":
                    arr.append(np.nan_to_num(v, nan=0).astype(dtype))
                elif sensor == "S2":
                    arr.append(np.where(np.isfinite(v), np.clip(v * scale, 1, 65535), nodata).astype(dtype))
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        db = 10 * np.log10(v)
                    arr.append(np.where(np.isfinite(db), np.round(db * scale), nodata).astype(dtype))
            name = out / f"{sensor}_{tag}_venice.tif"
            with rasterio.open(name, "w", **prof) as dst:
                dst.write(np.stack(arr))
                for i, b in enumerate(bands, 1):
                    dst.set_band_description(i, b)
                dst.update_tags(**tags, sample=what,
                                scaling="reflectance x 10000" if sensor == "S2" else "dB x 100 (SCL unscaled)",
                                licence="CC BY 4.0; contains modified Copernicus Sentinel data")
            print(name, name.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
