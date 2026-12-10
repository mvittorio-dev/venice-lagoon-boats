"""Train the U-Net on annotated patches and learn the RGB limits of the threshold stage.

    python scripts/train_unet.py --patches annotations --out unet.pt

Reads every <name>.tif with a matching <name>_mask.tif (from scripts/make_patches.py and your
GIS), learns the per-band limits from the boat pixels (Section 3.3) and writes them to
limits.json, trains with the paper's set-up (Sections 3.3-3.4), scores the held-out 15% once and
writes metrics.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from lagoonboats import threshold, unet
from lagoonboats.config import UNetParams


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patches", default="annotations")
    ap.add_argument("--out", default="unet.pt")
    ap.add_argument("--epochs", type=int, default=None, help="default: 50, as in the paper")
    ap.add_argument("--batch", type=int, default=None, help="default: 16; lower it if memory is short")
    ap.add_argument("--no-pretrained", action="store_true", help="random encoder weights (offline)")
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-4, as in the paper")
    ap.add_argument("--pos-weight", type=float, default=None,
                    help="weight of boat pixels in the loss; default 1 as in the paper (10 helps with few, sparse boats)")
    a = ap.parse_args()
    import rasterio
    xs, ys = [], []
    for m in sorted(Path(a.patches).glob("*_mask.tif")):
        img = m.with_name(m.name.replace("_mask.tif", ".tif"))
        if not img.exists():
            continue
        with rasterio.open(img) as s:
            xs.append(np.moveaxis(s.read().astype("float32"), 0, -1))
        with rasterio.open(m) as s:
            ys.append(s.read(1) > 0)
    if len(xs) < 7:
        raise SystemExit(f"found {len(xs)} annotated patches; at least 7 are needed for a 70/15/15 split")
    lim = threshold.learn_limits(np.concatenate([x.reshape(-1, 3) for x in xs])[None],
                                 np.concatenate([y.ravel() for y in ys])[None])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name("limits.json").write_text(json.dumps({"bands": ["red", "green", "blue"],
                                                        "low": lim.low.tolist(), "high": lim.high.tolist()}, indent=2))
    p = UNetParams(encoder_weights=None if a.no_pretrained else "imagenet",
                   **({"batch_size": a.batch} if a.batch else {}), **({"lr": a.lr} if a.lr else {}),
                   **({"pos_weight": a.pos_weight} if a.pos_weight else {}))
    model, hist, (tr, va, te) = unet.train(xs, ys, p, max_epochs=a.epochs)
    unet.save(model, out)
    scores = [unet.evaluate(unet.predict(model, xs[i], p) >= p.prob_threshold, ys[i]) for i in te]
    metrics = {k: float(np.nanmean([s[k] for s in scores])) for k in scores[0]} if scores else {}
    metrics.update(n_train=len(tr), n_val=len(va), n_test=len(te), best_epoch=hist.best_epoch + 1)
    out.with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
