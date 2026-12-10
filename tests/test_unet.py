import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")

from lagoonboats import pipeline, synthetic, unet
from lagoonboats.config import UNetParams


def _patches(n=10, size=64):
    xs, ys = [], []
    for seed in range(n):
        sc, truth = synthetic.s2_scene(shape=(size, size), n_standing=3, n_moving=1, seed=seed, glint=2)
        xs.append(pipeline.rgb_of(sc))
        ys.append(synthetic.boat_mask(truth, (size, size)))
    return xs, ys


def test_split_is_70_15_15_and_disjoint():
    tr, va, te = unet.split_indices(100)
    assert (len(tr), len(va), len(te)) == (70, 15, 15)
    assert not (set(tr) & set(va) | set(tr) & set(te) | set(va) & set(te))


def test_train_predict_roundtrip(tmp_path):
    p = UNetParams(encoder_weights=None, patch=64, batch_size=4, patience=1)
    xs, ys = _patches()
    model, hist, (tr, va, te) = unet.train(xs, ys, p, max_epochs=2, verbose=False)
    assert len(hist.train_loss) <= 2 and 0 <= hist.best_epoch < 2
    prob = unet.predict(model, xs[te[0]], p, stride=48)
    assert prob.shape == ys[te[0]].shape and 0 <= prob.min() and prob.max() <= 1
    unet.save(model, tmp_path / "m.pt")
    again = unet.load(tmp_path / "m.pt", p)
    assert np.allclose(unet.predict(again, xs[0], p, stride=48), unet.predict(model, xs[0], p, stride=48), atol=1e-5)


def test_evaluate_metrics():
    t = np.zeros((4, 4), bool); t[1, 1] = t[2, 2] = True
    p = np.zeros((4, 4), bool); p[1, 1] = p[0, 0] = True
    m = unet.evaluate(p, t)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["iou"] == 1 / 3
