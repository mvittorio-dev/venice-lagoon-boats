"""Detection and moving/standing classification for one Sentinel-2 scene.

``detect_s2(scene, method="improved")`` (the default) runs the improved detector of
``improved.py``: contrast peaks, features (including the paper's wake features and the
band-to-band shift) and a classifier trained on the reference set; see docs/accuracy.md.

``detect_s2(scene, method="paper")`` runs the paper's sequential pipeline (Sections 3.3-3.5):

1. water mask (polygon or scene-derived);
2. RGB threshold candidates (Section 3.3, first stage);
3. U-Net probability, if a trained model is given (Sections 3.3-3.4);
4. combination of the two stages (``mode``);
5. moving / standing / unclassified labels from wakes (Section 3.5).

How the two detection stages are combined is described in the paper only as "thresholding for
initial candidates + U-Net for refinement". The modes make the possible readings explicit:

- ``"threshold"``: threshold candidates only (what you can run without a trained model);
- ``"unet"``: one point per U-Net component only;
- ``"refine"`` (default when a model is given): threshold candidates the U-Net confirms
  (probability >= ``confirm_prob`` within ``confirm_px``), plus U-Net components that no
  threshold candidate explains, which recovers boats that thresholding misses next to moorings,
  shallows and urban edges.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from . import threshold, wake
from .config import Settings
from .preprocess import water_mask


def default_limits() -> threshold.BandLimits:
    """Generic limits for running without annotations (not from the paper).

    Boats in the lagoon are brighter than water in every visible band; these limits only reject
    dark pixels and saturated clouds or glint. Learn proper limits from annotated boats with
    ``threshold.learn_limits`` before drawing conclusions.
    """
    return threshold.BandLimits(low=np.array([0.04, 0.04, 0.04]), high=np.array([0.6, 0.6, 0.6]))


def rgb_of(scene: dict) -> np.ndarray:
    return np.dstack([scene["B04"], scene["B03"], scene["B02"]]).astype("float32")


def scene_water(scene: dict, ndwi_min: float = 0.1, shore_buffer_px: int = 2) -> np.ndarray:
    """Water to search for boats in.

    A supplied ``scene["water"]`` is used as is. Otherwise water comes from NDWI > ``ndwi_min``
    (boats and wakes filled back in), shrunk by ``shore_buffer_px`` pixels, with cloud and cloud
    shadow removed. The shore buffer matters: without it, mixed pixels along salt-marsh edges,
    island shores, quays and causeways outnumber boats on the real scenes. The study area itself
    (the lagoon, not the open sea) is applied separately: see ``preprocess.lagoon_area``.
    """
    if "water" in scene:
        return np.asarray(scene["water"], bool)
    from scipy import ndimage as ndi
    w = water_mask(scene["B03"], scene["B08"], None, ndwi_min=ndwi_min) & np.isfinite(scene["B03"])
    w = ndi.binary_erosion(w, iterations=shore_buffer_px) if shore_buffer_px else w
    return w & ~cloud_mask(scene)


def improved_water(scene: dict) -> np.ndarray:
    """Water for the improved detector: NDWI > 0, cloud removed, no shore buffer (distance to
    land is one of the classifier's features instead). A supplied ``scene["water"]`` is used as is."""
    if "water" in scene:
        return np.asarray(scene["water"], bool)
    w = water_mask(scene["B03"], scene["B08"], None, ndwi_min=0.0) & np.isfinite(scene["B03"])
    return w & ~cloud_mask(scene)


def cloud_mask(scene: dict, grow_px: int = 3, classes: tuple = (3, 9)) -> np.ndarray:
    """Thick cloud and cloud shadow from the scene classification (SCL 9 and 3), grown by
    ``grow_px``. Medium-probability cloud (8) and thin cirrus (10) are kept: on 14 September 2024
    the authors annotated 39 boats in haze that the classification marks as 8 or 10, and the
    improved detector, which measures contrast against the local noise, finds most of them without
    a flood of false alarms (docs/accuracy.md). Pass ``classes=(3, 8, 9, 10)`` for the stricter mask.
    Empty when the scene has no SCL band."""
    if "SCL" not in scene:
        return np.zeros(np.shape(scene["B03"]), bool)
    from scipy import ndimage as ndi
    c = np.isin(scene["SCL"], classes)
    return ndi.binary_dilation(c, iterations=grow_px) if grow_px else c


def detect_s2(scene: dict, limits: threshold.BandLimits | None = None, model=None, mode: str | None = None,
              settings: Settings = Settings(), confirm_prob: float = 0.3, confirm_px: int = 1,
              classify: bool = True, stop_at_other_boats: bool = False, method: str = "improved",
              recurrence=None) -> pd.DataFrame:
    """Boats in ``scene`` as a table (row, col, label M/S[/U], ...).

    ``method="improved"`` (default): see ``improved.py``; ``recurrence`` is an optional per-pixel
    map of how often a bright spot sits there on other dates (``study`` computes it).
    ``method="paper"``: the published pipeline; ``limits``, ``model`` and ``mode`` apply to it.
    """
    if method == "improved":
        from . import improved
        water = improved_water(scene)
        return improved.detect(scene, water, recurrence)
    if method != "paper":
        raise ValueError(f"method must be 'improved' or 'paper', not {method!r}")
    water = scene_water(scene)
    rgb = rgb_of(scene)
    mode = mode or ("refine" if model is not None else "threshold")
    pts = threshold.detect(rgb, limits or default_limits(), water, settings.threshold)
    pts["source"] = "threshold"

    if mode in ("unet", "refine"):
        if model is None:
            raise ValueError(f"mode '{mode}' needs a trained U-Net model")
        from . import unet
        prob = unet.predict(model, rgb, settings.unet, water=water)
        umask = prob >= settings.unet.prob_threshold
        upts = threshold.points_from_mask(umask, prob)
        upts["source"] = "unet"
        if mode == "unet":
            pts = upts
        else:
            near = ndimage.maximum_filter(prob, size=2 * confirm_px + 1)
            keep = pts[[near[r, c] >= confirm_prob for r, c in zip(pts.row, pts.col)]]
            # U-Net components already explained by a kept threshold point (within confirm_px)
            lab, _ = ndimage.label(umask, structure=np.ones((3, 3)))
            grown = ndimage.grey_dilation(lab, size=2 * confirm_px + 1)
            explained = {int(grown[r, c]) for r, c in zip(keep.row, keep.col)} - {0}
            extra = upts[[int(lab[r, c]) not in explained for r, c in zip(upts.row, upts.col)]]
            pts = pd.concat([keep, extra], ignore_index=True)
    elif mode != "threshold":
        raise ValueError(f"unknown mode {mode!r}")

    if classify and len(pts):
        I = wake.intensity(scene["B03"], scene["B02"], water, settings.wake)
        pts = wake.classify(I, pts, settings.wake, stop_at_other_boats=stop_at_other_boats)
    elif classify:
        pts = pts.assign(label=pd.Series(dtype=str))      # no clear water or no boats: empty table
    return pts.reset_index(drop=True)


def to_geodataframe(points: pd.DataFrame, transform, crs):
    """Points (row, col) to a GeoDataFrame at pixel centres."""
    import geopandas as gpd
    from rasterio.transform import xy
    xs, ys = xy(transform, points["row"].to_numpy(), points["col"].to_numpy())
    return gpd.GeoDataFrame(points.copy(), geometry=gpd.points_from_xy(xs, ys), crs=crs)
