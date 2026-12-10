import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from lagoonboats import indices, pipeline, s1, synthetic, threshold, wake
from lagoonboats.config import WakeParams, study_dates


def _detect(seed):
    sc, truth = synthetic.s2_scene(seed=seed)
    rgb = pipeline.rgb_of(sc)
    lim = threshold.learn_limits(rgb, synthetic.boat_mask(truth, rgb.shape[:2]))
    det = threshold.detect(rgb, lim, sc["water"])
    d, i = cKDTree(truth[["row", "col"]]).query(det[["row", "col"]])
    det["truth"] = np.where(d <= 2, truth.kind.values[i], "FP")
    return sc, truth, det, i[d <= 2]


def test_study_dates_match_table_1():
    d = study_dates()
    assert len(d) == 22
    assert (d.season == "summer").sum() == 11 and (d.season == "winter").sum() == 11
    summer = d[d.season == "summer"]
    assert (summer.day_type == "weekday").sum() == 6 and (summer.day_type == "weekend").sum() == 5
    # weekday is computed from the date; three Table 1 entries differ (all winter)
    assert (d.weekday == d.date.dt.day_name()).all()
    diff = d[d.weekday != d.weekday_in_paper_table1]
    assert set(diff.date.dt.strftime("%Y-%m-%d")) == {"2024-01-28", "2024-01-30", "2024-05-04"}
    assert set(diff.season) == {"winter"}


def test_threshold_finds_most_boats():
    recalls, fps = [], []
    for seed in range(3):
        _, truth, det, found = _detect(seed)
        recalls.append(len(set(found)) / len(truth))
        fps.append((det.truth == "FP").sum() / len(det))
    assert np.mean(recalls) > 0.9
    assert np.mean(fps) < 0.15


def test_one_point_per_boat():
    mask = np.zeros((20, 20), bool)
    mask[5:7, 5:8] = True                              # one 6-px boat
    mask[15, 15] = True
    score = np.random.default_rng(0).random((20, 20))
    pts = threshold.points_from_mask(mask, score)
    assert len(pts) == 2 and sorted(pts.n_pixels) == [1, 6]


def test_learn_limits_needs_annotations():
    with pytest.raises(ValueError):
        threshold.learn_limits(np.zeros((5, 5, 3)), np.zeros((5, 5), bool))


def test_wake_classifier_separates_standing_and_moving():
    tabs = []
    for seed in range(4):
        sc, _, det, _ = _detect(seed)
        tabs.append(wake.classify(wake.intensity(sc["B03"], sc["B02"], sc["water"]), det))
    r = pd.concat(tabs, ignore_index=True)
    standing = r[r.truth == "S"].label.value_counts(normalize=True)
    moving = r[r.truth == "M"].label.value_counts(normalize=True)
    assert standing.get("S", 0) > 0.9 and standing.get("M", 0) < 0.05
    assert moving.get("M", 0) > 0.25


def test_clear_wake_is_moving_and_flat_water_gives_unclassified_or_standing():
    I = np.full((41, 41), 0.03)
    I[20, 20] = 0.15                                   # hull
    for k in range(1, 9):                              # wake to the east, fading
        I[20, 20 + k] = 0.03 + 0.10 * (1 - k / 10)
    out = wake.classify_one(wake.smooth(I, 0.3), 20, 20)
    assert out["label"] == "M" and out["L_star"] >= 6 and abs(out["theta_star"]) < 15
    J = np.full((41, 41), 0.03)
    J[20, 20] = 0.07
    assert wake.classify_one(J, 20, 20)["label"] == "S"


def test_brightening_run_is_not_a_wake():
    """A run that gets brighter away from the boat (glint, a pier) fails the fading checks."""
    I = np.full((41, 41), 0.03)
    I[20, 20] = 0.12
    for k in range(1, 5):
        I[20, 20 + k] = 0.035 + 0.03 * k               # rises by more than 25% per step
    out = wake.classify_one(I, 20, 20, WakeParams(long_wake_px=99))
    assert out["label"] != "M"


def test_stretched_units_option_and_bad_value():
    sc, _ = synthetic.s2_scene(seed=0)
    I = wake.intensity(sc["B03"], sc["B02"], sc["water"], WakeParams(intensity_units="stretched"))
    assert np.nanmax(I) <= 1.0 and np.nanmin(I) >= 0.0
    with pytest.raises(ValueError):
        wake.intensity(sc["B03"], sc["B02"], sc["water"], WakeParams(intensity_units="dn"))


def test_sensitivity_table_reproduces_table_2_arithmetic():
    # 150 boats; counts at thresholds 2..5 as in Table 2 (133, 120, 86, 54)
    L = np.array([1] * 17 + [2] * 13 + [3] * 34 + [4] * 32 + [5] * 54)
    t = wake.sensitivity(L)
    assert t.moving.tolist() == [133, 120, 86, 54]
    assert t.pct_moving.round().tolist() == [89, 80, 57, 36]
    assert t.change_from_baseline_pct.round().tolist() == [11, 0, -28, -55]


def test_pipeline_threshold_mode_and_unet_mode_needs_model():
    sc, truth = synthetic.s2_scene(seed=1)
    out = pipeline.detect_s2(sc, method="paper")
    assert {"row", "col", "label"} <= set(out.columns) and len(out) > 0.5 * len(truth)
    with pytest.raises(ValueError):
        pipeline.detect_s2(sc, mode="refine", method="paper")
    with pytest.raises(ValueError):
        pipeline.detect_s2(sc, method="best")


def test_scene_water_buffer_removes_shore_pixels():
    sc, _ = synthetic.s2_scene(seed=0)
    sc = {k: v for k, v in sc.items() if k != "water"}
    w0 = pipeline.scene_water(sc, shore_buffer_px=0)
    w2 = pipeline.scene_water(sc, shore_buffer_px=2)
    assert w2.sum() < w0.sum() and not (w2 & ~w0).any()


def test_s1_cfar_finds_large_vessels_not_small_boats_and_flags_piles():
    dets, truths = {}, {}
    for seed in range(6):
        sc, truth = synthetic.s1_scene(seed=seed)
        dets[seed] = s1.detect(sc["VV"], sc["VH"], sc["water"])
        truths[seed] = truth
    allp = s1.persistent(dets)
    rec = {"large": [], "small": [], "pile": []}
    for seed, truth in truths.items():
        d = allp[allp.date == seed]
        if len(d) == 0:
            continue
        dist, _ = cKDTree(d[["row", "col"]]).query(truth[["row", "col"]])
        for k in rec:
            rec[k].append((dist[truth.kind.values == k] <= 3).mean())   # vessels span 2 x 3 px
    assert np.mean(rec["large"]) > 0.9
    assert np.mean(rec["small"]) < np.mean(rec["large"]) - 0.3
    piles = allp[allp.fixed]
    assert len(piles) > 0
    # every pile detection is flagged fixed; few non-pile detections are
    t0 = truths[0]
    d0 = allp[allp.date == 0]
    dist, idx = cKDTree(t0[["row", "col"]]).query(d0[["row", "col"]])
    kind = np.where(dist <= 2, t0.kind.values[idx], "none")
    assert d0.fixed[kind == "pile"].mean() > 0.9
    assert d0.fixed[kind == "large"].mean() < 0.2


def test_cfar_multiplier_monotonic():
    assert s1.cfar_multiplier(1e-6) > s1.cfar_multiplier(1e-3) > 1


def test_index_density_accounts_for_coverage():
    shape = (100, 100)
    water = np.ones(shape, bool)
    full, half = np.ones(shape, bool), np.zeros(shape, bool)
    half[:, :50] = True
    det = pd.DataFrame({"row": [10, 10], "col": [10, 80], "label": ["S", "S"]})
    dens = indices.group_density({"a": det, "b": det.iloc[:1]}, shape, {"a": full, "b": half}, water, "S")
    # left cell seen twice with 2 boats -> 1 per image; right cell seen once with 1 boat -> 1
    assert dens[0, 0] == pytest.approx(1.0) and dens[0, 3] == pytest.approx(1.0)


def test_kriging_map_is_scaled_and_masked():
    rng = np.random.default_rng(0)
    shape = (200, 200)
    water = np.ones(shape, bool)
    water[:, :20] = False
    dens = rng.random((8, 8))
    m = indices.kriging_map(dens, water)
    assert np.nanmin(m) == pytest.approx(0) and np.nanmax(m) == pytest.approx(1)
    assert np.isnan(m[:, 0]).all()


def test_counts_by_group():
    d = study_dates()
    per = {"2024-07-28": pd.DataFrame({"label": ["M", "S", "S", "U"]}),
           "2024-07-11": pd.DataFrame({"label": ["M", "M"]})}
    t = indices.counts_by_group(per, d, "day_type")
    assert t.loc["weekend", "standing"] == 2 and t.loc["weekday", "moving"] == 2


def test_fully_cloudy_scene_gives_empty_labelled_table():
    sc, _ = synthetic.s2_scene(seed=0)
    sc = {k: v for k, v in sc.items() if k != "water"}
    sc["SCL"] = np.full(sc["B03"].shape, 9.0)                 # all cloud
    for method in ("paper", "improved"):
        out = pipeline.detect_s2(sc, method=method)
        assert len(out) == 0 and "label" in out


def test_packed_masks_roundtrip():
    from lagoonboats.study import Packed
    m = np.random.default_rng(0).random((37, 51)) > 0.5
    p = Packed(m)
    assert p.bits.nbytes <= m.size // 8 + 1 and (p.unpack() == m).all()


def test_lagoon_area_polygon_covers_venice_not_the_sea():
    pytest.importorskip("rasterio")
    from pyproj import Transformer
    from rasterio.transform import rowcol
    from lagoonboats import download, preprocess
    g = download.lagoon_grid()
    area = preprocess.lagoon_area(g.transform, g.shape)
    to_utm = Transformer.from_crs(4326, 32632, always_xy=True)
    def inside(lon, lat):
        r, c = rowcol(g.transform, *to_utm.transform(lon, lat))
        return bool(area[r, c])
    assert inside(12.335, 45.425)        # Giudecca canal, Venice
    assert inside(12.27, 45.27)          # southern lagoon
    assert not inside(12.45, 45.30)      # Adriatic, off Pellestrina
    assert 400 < area.sum() * 1e-4 < 600 # km2


def test_demo_runs():
    """examples/demo.py must keep working when defaults change."""
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "demo.py"), run_name="__main__")


def test_s1_enl_estimate_is_not_biased_by_vessels():
    """Bright vessels raise the background of the pixels around them; the estimate leaves those out."""
    from lagoonboats import s1
    rng = np.random.default_rng(3)
    for true in (2.0, 7.0):
        I = rng.gamma(true, 0.01 / true, (300, 300))
        for r, c in rng.integers(20, 280, (40, 2)):
            I[r:r + 3, c:c + 2] = 2.0                     # 40 vessels, 200x brighter than the water
        L = s1.estimate_enl(I, np.ones(I.shape, bool))
        assert abs(L - true) / true < 0.1
