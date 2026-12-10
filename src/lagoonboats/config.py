"""Study settings and every numeric parameter of the method, with the paper section it comes from.

Kanan, Vittorio & Giupponi (2026), "A Deep Learning Approach for Boat Detection in the Venice
Lagoon", Remote Sensing 18(3), 421, https://doi.org/10.3390/rs18030421.

Where the paper gives two values for one quantity, both are recorded and the choice is a
parameter; docs/method.md lists these cases.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources

import pandas as pd

# Section 2 of the paper gives 45.10-45.35 N, 12.10-12.40 E, but that box holds only the southern
# lagoon (Chioggia, Pellestrina): Venice (45.44 N), Murano, Burano and the airport, shown in
# Figure 1 and discussed in the results, lie north of it. This box covers the lagoon of Figure 1.
LAGOON_BBOX = (12.13, 45.17, 12.60, 45.58)          # west, south, east, north (EPSG:4326)
PAPER_BBOX_AS_PRINTED = (12.10, 45.10, 12.40, 45.35)
UTM_EPSG = 32632                                    # Sentinel-2 tiles over the lagoon: 32TQQ and 32TQR
PIXEL_M = 10.0                                      # Sentinel-2 B02/B03/B04, Sentinel-1 GRD resampled


def study_dates() -> pd.DataFrame:
    """The 22 cloud-free Sentinel-2 dates of Table 1 (2023-2025).

    ``weekday`` is computed from the date. Table 1 lists a different weekday for 28 Jan 2024
    (Sunday, listed as Tuesday), 30 Jan 2024 (Tuesday, listed as Thursday) and 4 May 2024
    (Saturday, listed as Sunday); the paper's column is kept as ``weekday_in_paper_table1``.
    All three are "winter" images, which the paper does not split by day of the week.
    """
    with resources.files("lagoonboats").joinpath("data/dates.csv").open() as f:
        df = pd.read_csv(f, parse_dates=["date"])
    return df


@dataclass
class ThresholdParams:
    """Section 3.3: rule-based RGB candidates."""
    low_pct: float = 1.0               # per-band thresholds from annotated boat pixels: 1st ...
    high_pct: float = 99.0             # ... and 99th percentile
    reflectance_floor: float = 0.0     # "additional minimum and maximum caps to limit outliers"
    reflectance_cap: float = 0.6       # (values not given in the paper; these are ours)
    rel_brightness: float = 0.15       # brighter than the 3x3 and 5x5 neighbourhood mean by 15-20%
    windows: tuple = (3, 5)


@dataclass
class UNetParams:
    """Sections 3.3-3.4: U-Net with an ImageNet ResNet-34 encoder."""
    encoder: str = "resnet34"
    encoder_weights: str | None = "imagenet"
    patch: int = 256
    batch_size: int = 16
    lr: float = 1e-4
    max_epochs: int = 50
    patience: int = 10
    rotation_deg: float = 15.0
    brightness_jitter: float = 0.1     # "mild brightness and contrast jitter" (amount not given)
    contrast_jitter: float = 0.1
    split: tuple = (0.70, 0.15, 0.15)
    prob_threshold: float = 0.5
    pos_weight: float = 1.0            # weight of boat pixels in the loss; 1 = plain BCE as in the paper


@dataclass
class WakeParams:
    """Section 3.5: moving / standing classification from wake evidence."""
    radius: int = 9                    # 19 x 19 window (R = 9, ~190 m)
    intensity_units: str = "reflectance"  # "reflectance" or "stretched": see docs/method.md
    green_weight: float = 0.6          # I = 0.6 G + 0.4 B  (Equation 4)
    blue_weight: float = 0.4
    gauss_sigma: float = 0.6           # 0.6 in high-contrast scenes ...
    gauss_sigma_noisy: float = 0.8     # ... 0.8 in noisier areas
    ring_offset: int = 3               # background ring at radius ~ R - 3 ...
    ring_thickness: int = 2            # ... ~2 px thick
    ring_clip_top: float = 0.15        # drop the brightest 15% of ring pixels (glint, piers)
    core_pct: float = 80.0             # core threshold T = max(T80, T_Otsu)  (Equation 6)
    n_rays: int = 36                   # 10-degree increments
    tau_abs: float = 0.03              # tau = max(0.03, k_sigma * sigma_i)
    k_sigma: float = 0.8
    max_step_increase: float = 0.25    # brightness may not rise more than 25% between steps
    run_min_excess: float = 0.040      # each run's mean excess above background must exceed 0.040
    max_rho: float = 0.2               # Spearman rho(distance, brightness) <= 0.2
    uniqueness: float = 1.3            # L(1) / L(2) >= 1.3
    min_wake_px: int = 3               # moving: confirmed wake >= 3 px ...
    long_wake_px: int = 6              # ... or any wake >= 6 px. Section 3.5.4 also says 5 px.
    moving_min_excess: float = 0.035   # E* >= 0.035 in the classification rule
    standing_max_core_px: int = 9      # standing: |C| <= 9 px,
    standing_max_contrast: float = 0.12  # Delta <= 0.12,
    standing_max_wake_px: int = 2      # L* <= 2,
    standing_max_excess: float = 0.045  # E* <= 0.045


@dataclass
class IndexParams:
    """Section 3.7: WRI and WTI maps."""
    cell_m: float = 250.0              # grid for counting boats before interpolation (ours)
    variogram: str = "spherical"
    out_cell_m: float = 100.0
    n_closest: int = 64                # kriging neighbourhood (ours)


@dataclass
class CfarParams:
    """Sentinel-1 comparison (not part of the paper)."""
    guard: int = 3
    background: int = 12
    pfa: float = 1e-6
    enl: float = 4.4                   # nominal IW GRDH looks; "auto" estimation is used by default
    min_pixels: int = 1
    min_ratio: float = 20.0            # "bright target": >= 13 dB above the local background ...
    min_vv_db: float = -10.0           # ... and VV >= -10 dB (heavy-tailed lagoon clutter, see s1.py)


@dataclass
class Settings:
    threshold: ThresholdParams = field(default_factory=ThresholdParams)
    unet: UNetParams = field(default_factory=UNetParams)
    wake: WakeParams = field(default_factory=WakeParams)
    index: IndexParams = field(default_factory=IndexParams)
    cfar: CfarParams = field(default_factory=CfarParams)
