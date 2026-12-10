"""Sections 3.3-3.4: U-Net with an ImageNet-pretrained ResNet-34 encoder for boat segmentation.

Set-up from the paper:
- 256 x 256 RGB patches, each band stretched to its 1st-99th percentiles;
- augmentation: horizontal and vertical flips, rotations of +/-15 degrees, mild brightness and
  contrast jitter;
- binary cross-entropy, Adam, learning rate 1e-4, batch 16, at most 50 epochs, early stopping on
  validation loss with patience 10, keeping the weights with the lowest validation loss;
- 70 / 15 / 15 split into training, validation and an untouched test set.

The paper's implementation used TensorFlow. This one uses PyTorch and segmentation-models-pytorch,
which build the same network (U-Net decoder on a ResNet-34 encoder with ImageNet weights).

Requires the ``unet`` extra: ``pip install -e ".[unet]"``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .config import UNetParams
from .preprocess import stretch_rgb


def build(p: UNetParams = UNetParams()):
    import segmentation_models_pytorch as smp
    return smp.Unet(p.encoder, encoder_weights=p.encoder_weights, in_channels=3, classes=1)


def split_indices(n: int, p: UNetParams = UNetParams(), seed: int = 0):
    """Random 70/15/15 split of ``n`` patches into train, validation and test indices."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    a = int(round(p.split[0] * n))
    b = a + int(round(p.split[1] * n))
    return idx[:a], idx[a:b], idx[b:]


def augment(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, p: UNetParams = UNetParams()):
    """x: (H, W, 3) in 0-1, y: (H, W) in {0, 1}."""
    from scipy import ndimage
    if rng.random() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    if rng.random() < 0.5:
        x, y = x[::-1], y[::-1]
    ang = rng.uniform(-p.rotation_deg, p.rotation_deg)
    x = ndimage.rotate(x, ang, axes=(0, 1), reshape=False, order=1, mode="reflect")
    y = ndimage.rotate(y.astype(float), ang, reshape=False, order=0, mode="reflect")
    c = 1 + rng.uniform(-p.contrast_jitter, p.contrast_jitter)
    b = rng.uniform(-p.brightness_jitter, p.brightness_jitter)
    x = np.clip((x - x.mean()) * c + x.mean() + b, 0, 1)
    return np.ascontiguousarray(x), np.ascontiguousarray(y > 0.5)


def _to_tensor(xs, ys=None):
    import torch
    X = torch.from_numpy(np.stack(xs).transpose(0, 3, 1, 2).astype("float32"))
    if ys is None:
        return X
    return X, torch.from_numpy(np.stack(ys)[:, None].astype("float32"))


@dataclass
class History:
    train_loss: list
    val_loss: list
    best_epoch: int


def train(patches_rgb, masks, p: UNetParams = UNetParams(), seed: int = 0, device: str | None = None,
          max_epochs: int | None = None, verbose: bool = True):
    """Train on lists of (256, 256, 3) reflectance patches and (256, 256) boat masks.

    Returns (model, history, (train_idx, val_idx, test_idx)). The test indices are returned so the
    held-out patches can be scored once, after training, with ``evaluate``.
    """
    import torch
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    X = [stretch_rgb(np.asarray(x, float)) for x in patches_rgb]
    Y = [np.asarray(m, bool) for m in masks]
    tr, va, te = split_indices(len(X), p, seed)
    model = build(p).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=p.lr)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([p.pos_weight], device=device))
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch, wait = np.inf, None, -1, 0
    hist_tr, hist_va = [], []
    for epoch in range(max_epochs or p.max_epochs):
        model.train()
        order, losses = rng.permutation(tr), []
        for i in range(0, len(order), p.batch_size):
            pairs = [augment(X[j], Y[j], rng, p) for j in order[i:i + p.batch_size]]
            xb, yb = _to_tensor([a for a, _ in pairs], [b for _, b in pairs])
            opt.zero_grad()
            loss = lossf(model(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl = [lossf(model(xb.to(device)), yb.to(device)).item()
                  for xb, yb in (_to_tensor([X[j] for j in va[i:i + p.batch_size]], [Y[j] for j in va[i:i + p.batch_size]])
                                 for i in range(0, len(va), p.batch_size))] if len(va) else [np.mean(losses)]
        hist_tr.append(float(np.mean(losses))); hist_va.append(float(np.mean(vl)))
        if verbose:
            print(f"epoch {epoch + 1}: train {hist_tr[-1]:.4f}  val {hist_va[-1]:.4f}")
        if hist_va[-1] < best:
            best, best_state, best_epoch, wait = hist_va[-1], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= p.patience:
                break
    model.load_state_dict(best_state)
    return model, History(hist_tr, hist_va, best_epoch), (tr, va, te)


def predict(model, rgb: np.ndarray, p: UNetParams = UNetParams(), water: np.ndarray | None = None,
            stride: int = 192, device: str | None = None) -> np.ndarray:
    """Boat probability for a whole scene, tiled with overlap (the centre of each tile is kept).
    Each tile is stretched to its own 1st-99th percentiles, exactly as the training patches are."""
    import torch
    device = device or next(model.parameters()).device
    H, W = rgb.shape[:2]
    x = np.nan_to_num(np.asarray(rgb, float))
    size, m = p.patch, (p.patch - stride) // 2
    prob = np.zeros((H, W), "float32")
    model.eval()
    with torch.no_grad():
        for r in range(0, max(H - size, 0) + stride, stride):
            for c in range(0, max(W - size, 0) + stride, stride):
                tile = x[r:r + size, c:c + size]
                h, w = tile.shape[:2]
                tile = stretch_rgb(np.pad(tile, [(0, size - h), (0, size - w), (0, 0)], mode="reflect"))
                out = torch.sigmoid(model(_to_tensor([tile]).to(device)))[0, 0].cpu().numpy()[:h, :w]
                r0, c0 = (0 if r == 0 else m), (0 if c == 0 else m)
                prob[r + r0:r + h, c + c0:c + w] = out[r0:, c0:]
    if water is not None:
        prob[~water] = 0
    return prob


def evaluate(pred_mask: np.ndarray, true_mask: np.ndarray) -> dict:
    """Pixel precision, recall, F1 and IoU."""
    p, t = np.asarray(pred_mask, bool), np.asarray(true_mask, bool)
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    return {"precision": prec, "recall": rec, "f1": f1, "iou": tp / (tp + fp + fn) if tp + fp + fn else np.nan}


def save(model, path):
    import torch
    torch.save(model.state_dict(), path)


def load(path, p: UNetParams = UNetParams()):
    import torch
    model = build(UNetParams(**{**p.__dict__, "encoder_weights": None}))
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()
