"""Download the 22 Sentinel-2 L2A scenes of Table 1, and Sentinel-1 RTC on the same days, clipped to
the lagoon on one 10 m UTM 32N grid. No account needed (Earth Search and Planetary Computer).

    python scripts/download_scenes.py --out data/scenes            # all dates
    python scripts/download_scenes.py --out data/scenes --dates 2024-07-28 2024-07-11

Writes S2_YYYYMMDD.tif (B02, B03, B04, B08, SCL; reflectance), S1_YYYYMMDD.tif (VV, VH; linear
power) and inventory.csv (items used, acquisition times, coverage of the lagoon box). Each date is
about 50 MB for Sentinel-2 and 45 MB for Sentinel-1.
"""
import argparse
from pathlib import Path

import pandas as pd

from lagoonboats import download
from lagoonboats.config import study_dates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/scenes")
    ap.add_argument("--dates", nargs="*", help="YYYY-MM-DD; default: the 22 dates of Table 1")
    ap.add_argument("--no-s1", action="store_true", help="skip Sentinel-1")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dates = a.dates or study_dates().date.dt.strftime("%Y-%m-%d").tolist()
    grid = download.lagoon_grid()
    inv_path = out / "inventory.csv"
    rows = pd.read_csv(inv_path).to_dict("records") if inv_path.exists() else []
    done = {r["date"] for r in rows}
    for d in dates:
        if d in done and not a.overwrite:
            print(d, "already downloaded")
            continue
        tag = d.replace("-", "")
        rec = {"date": d}
        s2 = download.fetch_s2(d, grid)
        download.save(s2, out / f"S2_{tag}.tif", ["B02", "B03", "B04", "B08", "SCL"])
        rec.update(s2_items=";".join(s2["items"]), s2_time_utc=s2["time_utc"],
                   s2_coverage=round(s2["coverage"], 3), s2_water_b03=round(s2["water_b03_median"], 4))
        if not a.no_s1:
            s1 = download.fetch_s1(d, grid)
            if s1:
                download.save(s1, out / f"S1_{tag}.tif", ["VV", "VH"])
                rec.update(s1_items=";".join(s1["items"]), s1_time_utc=s1["time_utc"],
                           s1_orbit=s1["orbit"], s1_platform=s1["platform"])
        rows = [r for r in rows if r["date"] != d] + [rec]
        pd.DataFrame(rows).sort_values("date").to_csv(inv_path, index=False)
        print(rec)


if __name__ == "__main__":
    main()
