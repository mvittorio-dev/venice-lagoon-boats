import numpy as np
import pandas as pd
import pytest

from lagoonboats import improved, pipeline, synthetic


def test_reference_table_is_complete():
    from importlib import resources
    with resources.files("lagoonboats").joinpath("data/reference_features.csv").open() as f:
        ref = pd.read_csv(f)
    assert set(improved.FEATURES + ["recurrence", "ref"]) <= set(ref.columns)
    counts = ref.ref.value_counts()
    assert counts["M"] >= 90 and counts["S"] >= 70 and counts["fixed"] >= 80


def test_improved_finds_synthetic_boats_and_labels_every_one():
    sc, truth = synthetic.s2_scene(seed=3)
    out = pipeline.detect_s2(sc)                     # default: improved
    assert set(out.label) <= {"M", "S"}
    from scipy.spatial import cKDTree
    d, _ = cKDTree(out[["row", "col"]]).query(truth[["row", "col"]])
    assert (d <= 2).mean() > 0.7


def test_recurrence_flags_fixed_objects():
    """The same spot labelled with recurrence 0 or 1: a recurring object is less likely a boat."""
    sc, truth = synthetic.s2_scene(seed=4, n_moving=0)
    water = sc["water"]
    lo = improved.detect(sc, water, recurrence=np.zeros(water.shape, "float32"))
    hi = improved.detect(sc, water, recurrence=np.ones(water.shape, "float32"))
    assert len(hi) < len(lo)
    assert set(lo.model) == {"with recurrence"}


def test_band_shift_feature_sees_a_moving_target():
    """A target displaced by 1 px between B02 and B04 has a larger band shift than a still one."""
    shape = (41, 41)
    base = {b: np.full(shape, 0.03, "float32") for b in improved.BANDS}
    still = {b: v.copy() for b, v in base.items()}
    moving = {b: v.copy() for b, v in base.items()}
    for b in improved.BANDS:
        still[b][20, 20] += 0.1
    for b, dx in (("B02", 0), ("B08", 0), ("B03", 1), ("B04", 1)):
        moving[b][20, 20 + dx] += 0.1
    water = np.ones(shape, bool)
    cand = pd.DataFrame({"row": [20], "col": [20]})
    f_still = improved.features(still, water, cand).iloc[0]
    f_move = improved.features(moving, water, cand).iloc[0]
    assert f_move.shift_px > f_still.shift_px + 0.5
    assert f_move.speed_kmh > 20


def test_textured_water_is_not_full_of_boats():
    """Uncovered or very shallow flats are textured: with one scene-wide noise level every bump there
    passed as a boat (2 June 2023). Local noise keeps smooth-water boats and drops the bumps."""
    rng = np.random.default_rng(0)
    shape = (200, 200)
    water = np.ones(shape, bool)
    scene = {b: (0.03 + rng.normal(0, 0.002, shape)).astype("float32") for b in improved.BANDS}
    rough = np.zeros(shape, bool); rough[:, 100:] = True
    for b in improved.BANDS:                         # right half: strong texture
        scene[b][rough] += rng.normal(0, 0.012, rough.sum()).astype("float32")
    for r in range(20, 200, 40):                     # one bright boat per 40 px on the smooth half
        for b in improved.BANDS:
            scene[b][r:r + 2, 50:52] += 0.05
    _, z = improved.residuals(scene, water)
    c = improved.candidates(z, water)
    smooth_hits = ((c.col < 100) & (abs(c.col - 50) <= 2)).sum()
    assert smooth_hits == 5
    assert (c.col >= 100).sum() <= 5                 # was hundreds with the scene-wide level
