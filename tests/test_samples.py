"""The pipeline on the real sample crops in data/samples (Venice and the Lido inlet)."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
from lagoonboats import download, pipeline, preprocess, s1  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"


def _load(name):
    f = SAMPLES / name
    if not f.exists():
        pytest.skip(f"{name} not present")
    return download.load_sample(f)


def test_sample_reflectance_is_plausible():
    sc = _load("S2_20240728_venice.tif")
    water = sc["SCL"] == 6
    med = np.nanmedian(sc["B03"][water])
    assert 0.01 < med < 0.1


def test_pipeline_finds_boats_on_summer_sunday():
    sc = _load("S2_20240728_venice.tif")
    region = preprocess.lagoon_area(sc["transform"], sc["B03"].shape)
    sc["water"] = pipeline.scene_water({k: v for k, v in sc.items() if k != "water"}) & region
    det = pipeline.detect_s2(sc)
    assert len(det) > 20
    assert set(det.label) <= {"M", "S", "U"} and (det.label == "M").any()


def test_sentinel1_sample_has_few_bright_targets():
    sc = _load("S1_20240728_venice.tif")
    water = s1.water_from_vv(sc["VV"])
    det = s1.detect(sc["VV"], sc["VH"], water, shore_buffer_px=0)
    assert det["bright"].sum() < 50
