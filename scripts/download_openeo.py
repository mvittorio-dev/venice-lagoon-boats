"""Download the scenes through openEO on the Copernicus Data Space Ecosystem, the route used in the
paper (Section 3.1). Needs a free Copernicus Data Space account; you sign in in your browser when
the script asks (OIDC device flow). Nothing is stored by this script except the GeoTIFFs.

    pip install -e ".[openeo]"
    python scripts/download_openeo.py --out data/scenes_openeo --dates 2024-07-28

Sentinel-2: SENTINEL2_L2A, bands B02, B03, B04, B08, SCL at 10 m, values as digital numbers
(reflectance x 10000; the CDSE openEO collection already removes the processing-baseline offset).
Sentinel-1: SENTINEL1_GRD with sar_backscatter (sigma0, ellipsoid), VV and VH.

Not run in the repository's tests (it needs your sign-in); the STAC route in
scripts/download_scenes.py gives the same Level-2A product without an account.
"""
import argparse
import datetime as dt
from pathlib import Path

from lagoonboats.config import LAGOON_BBOX, study_dates

EXTENT = dict(west=LAGOON_BBOX[0], south=LAGOON_BBOX[1], east=LAGOON_BBOX[2], north=LAGOON_BBOX[3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/scenes_openeo")
    ap.add_argument("--dates", nargs="*")
    ap.add_argument("--no-s1", action="store_true")
    a = ap.parse_args()
    try:
        import openeo
    except ImportError:
        raise SystemExit('openeo is not installed: pip install -e ".[openeo]"')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    con = openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()
    dates = a.dates or study_dates().date.dt.strftime("%Y-%m-%d").tolist()
    for d in dates:
        nxt = (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat()
        tag = d.replace("-", "")
        s2 = con.load_collection("SENTINEL2_L2A", spatial_extent=EXTENT, temporal_extent=[d, nxt],
                                 bands=["B02", "B03", "B04", "B08", "SCL"])
        s2.download(out / f"S2_{tag}_openeo.tif", format="GTiff")
        print("Sentinel-2", d, "saved")
        if not a.no_s1:
            s1 = con.load_collection("SENTINEL1_GRD", spatial_extent=EXTENT, temporal_extent=[d, nxt],
                                     bands=["VV", "VH"])
            s1 = s1.sar_backscatter(coefficient="sigma0-ellipsoid")
            try:
                s1.download(out / f"S1_{tag}_openeo.tif", format="GTiff")
                print("Sentinel-1", d, "saved")
            except Exception as e:                  # no Sentinel-1 pass that day
                print("Sentinel-1", d, "not available:", str(e)[:120])


if __name__ == "__main__":
    main()
