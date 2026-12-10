"""Download Sentinel-2 L2A and Sentinel-1 scenes over the lagoon, clipped and on one 10 m grid.

Two routes, both free:

- **STAC, no account** (default here): Sentinel-2 L2A from Earth Search (AWS) and
  Sentinel-1 radiometrically terrain-corrected backscatter (RTC) from Microsoft Planetary
  Computer. Only the pixels inside the lagoon box are read from the cloud-optimised files.
- **openEO on the Copernicus Data Space Ecosystem** (the route used in the paper): see
  ``scripts/download_openeo.py``; it needs a free Copernicus account and you sign in yourself.

Both routes serve the same ESA Level-2A product (all study dates are on processing baseline 05.x).
Since baseline 04.00 (January 2022) ESA's L2A digital numbers carry an offset of -1000. The Earth
Search files for these dates are already harmonised: water has digital numbers of about 200-700 in
B03, below the offset, so subtracting it again would give negative reflectance. Only the scale
(0.0001) is applied here, even though the STAC metadata lists an offset of -0.1;
``check_reflectance`` catches the case where a source behaves differently.

Requires the ``download`` extra: ``pip install -e ".[download]"``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import LAGOON_BBOX, PIXEL_M, UTM_EPSG

EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
PLANETARY_COMPUTER = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_COLLECTION = "sentinel-2-l2a"     # ESA L2A as distributed; scale and offset come per file
S2_ASSETS = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "SCL": "scl"}


@dataclass
class Grid:
    """A UTM 32N grid snapped to 10 m covering the lagoon box."""
    left: float
    bottom: float
    right: float
    top: float
    res: float = PIXEL_M
    epsg: int = UTM_EPSG

    @property
    def shape(self):
        return int(round((self.top - self.bottom) / self.res)), int(round((self.right - self.left) / self.res))

    @property
    def transform(self):
        from rasterio.transform import from_origin
        return from_origin(self.left, self.top, self.res, self.res)


def lagoon_grid(bbox=LAGOON_BBOX, res: float = PIXEL_M) -> Grid:
    from pyproj import Transformer
    t = Transformer.from_crs(4326, UTM_EPSG, always_xy=True)
    xs, ys = t.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    snap = lambda v, f: f(v / res) * res
    return Grid(snap(min(xs), np.floor), snap(min(ys), np.floor), snap(max(xs), np.ceil), snap(max(ys), np.ceil), res)


def _read_onto(hrefs, grid: Grid, resampling="nearest", nodata=0, dtype="float32", scales=None):
    """Read one band from several overlapping files (tiles) onto ``grid``; first valid wins.
    ``scales`` is an optional list of (scale, offset) per file."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    out = np.full(grid.shape, np.nan, dtype)
    for h in hrefs:
        with rasterio.open(h) as src, WarpedVRT(src, crs=f"EPSG:{grid.epsg}", transform=grid.transform,
                                                width=grid.shape[1], height=grid.shape[0],
                                                resampling=getattr(Resampling, resampling),
                                                src_nodata=src.nodata if src.nodata is not None else nodata) as vrt:
            a = vrt.read(1, masked=True).astype(dtype).filled(np.nan)
        if scales is not None:
            sc, off = scales[hrefs.index(h)]
            a = a * sc + off
        fill = np.isnan(out) & np.isfinite(a)
        out[fill] = a[fill]
    return out


def _scale_offset(asset):
    rb = (asset.extra_fields.get("raster:bands") or [{}])[0]
    return rb.get("scale", 1.0), rb.get("offset", 0.0)


def search_s2(date: str, bbox=LAGOON_BBOX):
    """Items for the date, one per tile (the latest reprocessing if a tile appears twice)."""
    from pystac_client import Client
    items = Client.open(EARTH_SEARCH).search(collections=[S2_COLLECTION], bbox=bbox, datetime=date).items()
    by_tile = {}
    for it in sorted(items, key=lambda i: i.properties.get("updated", "")):
        by_tile[it.properties.get("s2:mgrs_tile") or it.properties.get("grid:code") or it.id] = it
    return list(by_tile.values())


def search_s1(date: str, bbox=LAGOON_BBOX, collection: str = "sentinel-1-rtc"):
    import planetary_computer as pc
    from pystac_client import Client
    cat = Client.open(PLANETARY_COMPUTER, modifier=pc.sign_inplace)
    return list(cat.search(collections=[collection], bbox=bbox, datetime=date).items())


def fetch_s2(date: str, grid: Grid | None = None) -> dict:
    """Reflectance bands B02, B03, B04, B08 (0-1) and SCL on the lagoon grid, plus metadata."""
    grid = grid or lagoon_grid()
    items = search_s2(date)
    if not items:
        raise LookupError(f"no Sentinel-2 L2A scene over the lagoon on {date}")
    out = {"date": date, "grid": grid, "items": [i.id for i in items],
           "time_utc": sorted(i.properties["datetime"] for i in items)[0]}
    for band, key in S2_ASSETS.items():
        hrefs = [i.assets[key].href for i in items]
        if band == "SCL":
            out[band] = _read_onto(hrefs, grid, "nearest")
        else:
            out[band] = _read_onto(hrefs, grid, "nearest", scales=[(_scale_offset(i.assets[key])[0], 0.0) for i in items])
    check_reflectance(out)
    return out


def check_reflectance(scene: dict, lo: float = 0.0, hi: float = 0.15) -> dict:
    """Check that median B03 reflectance over water (SCL class 6) is plausible.

    Below ``lo`` (negative) means the offset was applied twice: ValueError. Above ``hi`` means a
    bright, hazy or cloudy scene (or an offset not applied): a warning, and the scene is kept.
    Adds ``coverage`` (share of the grid with data) and ``water_b03_median`` to the scene.
    """
    import warnings
    valid = np.isfinite(scene["B03"])
    water = valid & (scene["SCL"] == 6)
    med = float(np.nanmedian(scene["B03"][water])) if water.any() else np.nan
    if water.any() and med < lo:
        raise ValueError(f"median water reflectance in B03 is {med:.3f}: the offset was probably "
                         "applied twice; check the scale and offset of this source")
    if water.any() and med > hi:
        warnings.warn(f"{scene.get('date')}: median water reflectance in B03 is {med:.3f}; the lagoon "
                      "is usually 0.02-0.08, so the scene is probably hazy or cloudy", stacklevel=2)
    scene["coverage"] = float(valid.mean())
    scene["water_b03_median"] = med
    return scene


def fetch_s1(date: str, grid: Grid | None = None, collection: str = "sentinel-1-rtc") -> dict:
    """VV and VH backscatter (linear power) on the lagoon grid. Empty dict if no pass that day."""
    grid = grid or lagoon_grid()
    items = search_s1(date, collection=collection)
    if not items:
        return {}
    out = {"date": date, "grid": grid, "items": [i.id for i in items],
           "time_utc": sorted(i.properties["datetime"] for i in items)[0],
           "orbit": items[0].properties.get("sat:orbit_state"),
           "platform": items[0].properties.get("platform")}
    for pol in ("vv", "vh"):
        out[pol.upper()] = _read_onto([i.assets[pol].href for i in items], grid, "bilinear")
    return out


def save(scene: dict, path: str | Path, bands) -> Path:
    """Write the named bands of a fetched scene to a compressed GeoTIFF with its metadata."""
    import rasterio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g: Grid = scene["grid"]
    with rasterio.open(path, "w", driver="GTiff", height=g.shape[0], width=g.shape[1], count=len(bands),
                       dtype="float32", crs=f"EPSG:{g.epsg}", transform=g.transform, nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True) as dst:
        for i, b in enumerate(bands, 1):
            dst.write(scene[b].astype("float32"), i)
            dst.set_band_description(i, b)
        dst.update_tags(date=scene["date"], time_utc=scene["time_utc"], source_items=",".join(scene["items"]),
                        **{k: str(scene[k]) for k in ("orbit", "platform") if k in scene})
    return path


def load(path: str | Path) -> dict:
    """Read a GeoTIFF written by ``save`` back into a scene dict."""
    import rasterio
    with rasterio.open(path) as src:
        scene = {d: src.read(i + 1) for i, d in enumerate(src.descriptions)}
        scene.update(src.tags())
        scene["transform"], scene["crs"] = src.transform, src.crs
    return scene


def load_sample(path):
    """Read a sample back as a scene dict in physical units (reflectance; linear backscatter)."""
    import rasterio
    with rasterio.open(path) as src:
        out = {}
        for i, b in enumerate(src.descriptions, 1):
            v = src.read(i).astype("float32")
            if b == "SCL":
                out[b] = v
            elif b.startswith("B"):
                out[b] = np.where(v > 0, v / 10000, np.nan)
            else:
                out[b] = np.where(v > -32768, 10 ** (v / 1000), np.nan)
        out["transform"], out["crs"] = src.transform, src.crs
    return out
