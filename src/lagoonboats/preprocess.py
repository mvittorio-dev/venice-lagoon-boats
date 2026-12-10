"""Section 3.2: stretch, water mask and patching.

The paper mosaics the downloaded tiles with Rasterio, clips them to the lagoon and masks land
with a polygon. Here the mask can come from a polygon you supply (``mask_from_polygon``) or be
derived from the scene itself (``water_mask``). Boats are small bright holes in a water mask,
so holes up to ``max_hole_px`` pixels are filled back in: masking them as "land" would remove
exactly the objects we are looking for.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def percentile_stretch(band: np.ndarray, low: float = 1.0, high: float = 99.0,
                       valid: np.ndarray | None = None) -> np.ndarray:
    """Scale to 0-1 between the ``low`` and ``high`` percentiles (Sections 3.4 and 3.5.1)."""
    b = np.asarray(band, float)
    v = b[np.isfinite(b) & (valid if valid is not None else True)]
    if v.size == 0:
        return np.zeros_like(b)
    lo, hi = np.percentile(v, [low, high])
    if not hi > lo:
        return np.zeros_like(b)
    return np.clip((b - lo) / (hi - lo), 0, 1)


def stretch_rgb(rgb: np.ndarray, valid: np.ndarray | None = None, low=1.0, high=99.0) -> np.ndarray:
    """Per-band percentile stretch of an (H, W, 3) array."""
    return np.dstack([percentile_stretch(rgb[..., i], low, high, valid) for i in range(rgb.shape[-1])])


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """McFeeters NDWI = (G - NIR) / (G + NIR)."""
    g, n = np.asarray(green, float), np.asarray(nir, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(g + n > 0, (g - n) / (g + n), np.nan)


def water_mask(green: np.ndarray, nir: np.ndarray, scl: np.ndarray | None = None,
               ndwi_min: float = 0.0, max_hole_px: int = 30, min_water_px: int = 500) -> np.ndarray:
    """Water from NDWI (and the Sentinel-2 scene classification, class 6, when given).

    Holes up to ``max_hole_px`` (boats, wakes, buoys) are filled; water bodies smaller than
    ``min_water_px`` (ponds behind the shore) are dropped.
    """
    w = ndwi(green, nir) > ndwi_min
    if scl is not None:
        w |= np.asarray(scl) == 6
    holes = ndimage.binary_fill_holes(w) & ~w
    lab, n = ndimage.label(holes)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        w |= np.isin(lab, 1 + np.flatnonzero(sizes <= max_hole_px))
    lab, n = ndimage.label(w)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        w = np.isin(lab, 1 + np.flatnonzero(sizes >= min_water_px))
    return w


def mask_from_polygon(geometries, transform, shape) -> np.ndarray:
    """Rasterise water polygons (shapely or GeoJSON-like, in the raster's CRS) to a mask."""
    from rasterio.features import rasterize
    return rasterize([(g, 1) for g in geometries], out_shape=shape, transform=transform,
                     fill=0, dtype="uint8").astype(bool)


def patches(img: np.ndarray, size: int = 256, stride: int | None = None):
    """Yield (row, col, patch) tiles covering the image; edge tiles are zero-padded."""
    stride = stride or size
    H, W = img.shape[:2]
    for r in range(0, max(H - size, 0) + stride, stride):
        for c in range(0, max(W - size, 0) + stride, stride):
            tile = img[r:r + size, c:c + size]
            if tile.shape[:2] != (size, size):
                pad = [(0, size - tile.shape[0]), (0, size - tile.shape[1])] + [(0, 0)] * (img.ndim - 2)
                tile = np.pad(tile, pad)
            yield r, c, tile


def lagoon_area(transform, shape, path=None) -> np.ndarray:
    """Rasterise the study-area polygon (``data/lagoon_area.geojson``, EPSG:32632) to a grid.

    The polygon is approximate, derived for this repository (see its ``source`` property); the
    official boundary of the lagoon (conterminazione lagunare) can be passed as ``path`` instead,
    as a GeoJSON in the same CRS.
    """
    import json
    from importlib import resources
    from shapely.geometry import shape as to_shape
    if path is None:
        with resources.files("lagoonboats").joinpath("data/lagoon_area.geojson").open() as f:
            gj = json.load(f)
    else:
        gj = json.loads(open(path).read())
    geoms = [to_shape(ft["geometry"]) for ft in gj["features"]]
    return mask_from_polygon(geoms, transform, shape)
