# Method: from the paper to the code

This repository rebuilds the method of

> Kanan, A.H., Vittorio, M., & Giupponi, C. (2026). A Deep Learning Approach for Boat Detection in the Venice Lagoon. *Remote Sensing*, 18(3), 421. https://doi.org/10.3390/rs18030421

from the published text (`method="paper"`), and adds an improved detector that is the default (see [paper-vs-repo.md](paper-vs-repo.md#the-improved-detector-default) and [accuracy.md](accuracy.md)). Every numeric value of the paper lives in [`config.py`](../src/lagoonboats/config.py), with the section it comes from. This page maps the paper's sections to the code, then lists every place where the text leaves a choice open, with the choice made here and the reason.

## Map

| Paper | Step | Code |
|---|---|---|
| 3.1, Table 1 | 22 cloud-free Sentinel-2 L2A dates, 2023-2025 | `config.study_dates()`, `src/lagoonboats/data/dates.csv` |
| 3.1 | Download, lagoon bounding box (45.10-45.35 N, 12.10-12.40 E) | `download.py`, `scripts/download_scenes.py`; the paper's openEO route in `scripts/download_openeo.py` |
| 3.2 | Mosaic tiles, clip, mask land | `download.lagoon_grid`, `preprocess.water_mask`, `pipeline.scene_water` |
| 3.3 | RGB thresholds from annotated boats (1st-99th percentile, capped), brighter than the 3x3 and 5x5 neighbourhood by 15-20%, connected components, brightest pixel per component | `threshold.learn_limits`, `threshold.candidate_mask`, `threshold.points_from_mask` |
| 3.3-3.4 | U-Net, ResNet-34 encoder (ImageNet), 256x256 patches, 1st-99th percentile stretch, flips, +/-15 degree rotations, brightness and contrast jitter, BCE, Adam 1e-4, batch 16, 50 epochs, early stopping (patience 10), 70/15/15 split | `unet.py` |
| 3.5.1 | 19x19 window, I = 0.6 G + 0.4 B, Gaussian sigma 0.6 / 0.8, background ring, top 15% clipped, median and 1.4826 x MAD | `wake.intensity`, `wake.smooth`, `wake.classify_one` |
| 3.5.2 | Core threshold max(T80, Otsu), 1-px opening, head = brightest core pixel, core area and contrast | `wake.classify_one` |
| 3.5.3 | 36 rays, tau = max(0.03, 0.8 sigma), fading (rise <= 25% per step), mean excess > 0.040, Spearman rho <= 0.2, uniqueness L(1)/L(2) >= 1.3 | `wake._runs`, `wake.classify_one` |
| 3.5.4 | Moving / Standing / third level; Table 2 sensitivity | `wake.classify_one`, `wake.sensitivity` |
| 3.6 | Accuracy on test patches | `unet.evaluate` (pixel precision, recall, F1, IoU) |
| 3.7 | WRI (standing) and WTI (moving) maps, Ordinary Kriging, scaled 0-1 | `indices.py` |
| 4 | Counts by season (Figure 5) and summer weekday/weekend (Figure 7) | `indices.counts_by_group` |
| none | Sentinel-1 comparison | `s1.py`, `study.run_s1`, `study.compare` |
| none | Improved detector (default): local-background candidates, features, recurrence, random forests | `improved.py`, `pipeline.detect_s2(method="improved")`, `study.run_s2`; scored in [accuracy.md](accuracy.md) |
| none | Reference set and scoring | `data/reference/`, `scripts/evaluate_reference.py` |

## Choices the text leaves open

1. **Intensity units in the wake analysis (3.5).** Section 3.5.1 stretches G and B to their 1st-99th percentiles before I = 0.6 G + 0.4 B. Section 3.5.4 describes the thresholds as fractions of brightness ("3% brighter", "about 12% brighter", "4.5% brighter"), which reads as reflectance. The two readings give very different results on the real data. On 28 July 2024 (a summer Sunday), the 1,789 candidates over the lagoon split as follows:

   | Units | Moving | Standing | Unclassified |
   |---|---|---|---|
   | stretched 0-1 | 1,503 | 5 | 281 |
   | reflectance | 458 | 508 | 823 |

   With stretched units, real hulls are 0.3-0.6 brighter than the water, so the standing rule (Delta <= 0.12) almost never passes, which contradicts the large numbers of standing boats in the paper's results. **Default: reflectance** (`WakeParams.intensity_units`). The authors' input files are reflectance x 10,000, and the authors' processing scripts convert them to reflectance (DN / 10,000, clipped to 0-1). The reflectance reading is used here; it is also the one consistent with the many standing boats the paper reports.

2. **Long-wake rule (3.5.4).** A boat is moving if a confirmed wake is at least 3 px long, "or L* >= 6 px regardless of secondary conditions"; the explanation that follows gives 5 px (about 50 m). **Default: 6 px** (`long_wake_px`), the value in the rule.

3. **Two excess thresholds.** Each run's mean excess must exceed 0.040 (3.5.3), and the classification rule asks E* >= 0.035 (3.5.4). Both are applied where the text puts them (`run_min_excess`, `moving_min_excess`).

4. **"Standing" for "moving" in 3.5.4.** The paragraph after the rule says "the algorithm classifies the boat as standing if all the following conditions are met: smooth fading..., ≥3 pixels long". These are the conditions for a *moving* boat, as the rule above it states; implemented as moving.

5. **Where a wake run starts.** Runs are counted from the first pixel next to the head, hull included. Otsu's threshold usually puts a bright wake inside the "core", so skipping the core first would hide the wake. (An earlier version of this code skipped it and missed most synthetic wakes.)

6. **Uniqueness, L(1)/L(2) >= 1.3.** With rays 10 degrees apart, neighbouring rays cross the same wake and have almost the same length, so comparing the two longest rays would reject nearly every real wake. L(2) is taken as the longest run more than 30 degrees away from the best direction (`wake.EXCLUDE_DEG`).

7. **Opening of tiny cores.** A 1-px opening removes cores of one or two pixels, which are common for small boats at 10 m. If the opening removes the whole core, the unopened core is used.

8. **Gaussian sigma 0.6 or 0.8.** The paper uses 0.8 "in more noisy areas" without a rule; 0.6 is the default, and `classify(..., smooth_sigma=0.8)` applies the other value.

9. **Combining thresholding and U-Net.** Described as "thresholding for initial candidates + U-Net for refinement". `pipeline.detect_s2(mode=...)` offers `"threshold"`, `"unet"` and `"refine"` (threshold candidates the U-Net confirms, plus U-Net detections no candidate explains).

10. **Threshold caps (3.3).** "Additional minimum and maximum caps to limit outliers" have no values in the text; `ThresholdParams.reflectance_floor` and `reflectance_cap` (0 and 0.6) are ours. Without annotated boats, `pipeline.default_limits()` gives generic limits (0.04-0.6 in each band); these are not from the paper.

11. **Study area and land mask.** The paper masks land with a polygon of the lagoon's physical boundary and analyses the open lagoon only; the polygon was not published. Here the study area is an approximate lagoon polygon derived from Sentinel-2 (`src/lagoonboats/data/lagoon_area.geojson`: water connected to the Adriatic through the three inlets removed, islands and salt marshes filled in, 491 km²), and within it water is NDWI > 0.1 shrunk by 20 m from every shore, without cloud. The shore buffer matters: without it, mixed pixels along salt-marsh edges, island shores, quays and causeways outnumber boats (4,539 candidates on 28 July 2024, against 1,789 with it). Pass the official boundary (*conterminazione lagunare*) with `run_study.py --area` to match the paper more closely.

12. **Index maps (3.7).** ArcGIS Pro's Geostatistical Analyst is replaced by PyKrige. Boats are first counted on a 250 m grid and divided by the number of images in which each cell was observed, so that dates with partial coverage do not bias the maps.

13. **Framework.** The paper used TensorFlow; this code uses PyTorch and segmentation-models-pytorch, which build the same network.

## Facts checked against the data

- **Weekdays in Table 1.** Three dates have a different weekday from the calendar: 28 January 2024 was a Sunday (listed as Tuesday), 30 January 2024 a Tuesday (listed as Thursday), and 4 May 2024 a Saturday (listed as Sunday). All three are "winter" images, which the paper does not split by day of the week, so the published results are not affected. `dates.csv` keeps both columns.
- **Acquisition time.** Sentinel-2 images the lagoon at about 10:08 UTC or 10:18 UTC depending on the orbit, that is 11:08-12:18 local time; the paper's "around 10:05 a.m." is in UTC.
- **Coverage.** On the 10:08 UTC dates, the edge of the swath crosses the lagoon and the western part has no data (about 70% of the study box is covered on those dates). `inventory.csv` lists the coverage of every date, and the index maps divide by the number of observations per cell.
- **Reflectance scaling.** All 22 dates are on processing baseline 05.x. The Earth Search files are already harmonised, so only the scale (0.0001) is applied; `download.check_reflectance` checks that median water reflectance in B03 is plausible on every date.
- **Study box.** Section 2 gives 45.10-45.35 N, 12.10-12.40 E, which holds only the southern lagoon; Venice, Murano, Burano and the airport (Figure 1 and the results) lie north of it. The authors' original image for 9 July 2023 covers 12.09-12.68 E, 45.15-45.61 N, so the printed box is a typo. The box used here is 12.13-12.60 E, 45.17-45.58 N (`config.LAGOON_BBOX`; the printed box is kept as `PAPER_BBOX_AS_PRINTED`).
- **Clouds.** Over the lagoon polygon, the scene classification marks as cloud or cirrus 95% of the water on 14 September 2024, 83% on 29 May 2024, 81% on 4 February 2024 (thin cirrus), 43% on 28 January 2024 (the southern lagoon entirely), 34% on 4 May 2024 and 32% on 11 June 2025. Much of this is haze: on 14 September 2024 the authors outlined 39 boats in water the classification marks as medium-probability cloud or thin cirrus. So only thick cloud (SCL 9) and cloud shadow (SCL 3) are removed from the water searched (`pipeline.cloud_mask`), and every count table gives the share flagged as any kind of cloud (`per_date.csv`).
- **Sentinel-1 clutter.** Over calm lagoon water the terrain-corrected VV backscatter has an equivalent number of looks of 5.4-7.8 in the bulk of the distribution (`s1.estimate_enl`, measured per scene away from bright targets) but a much heavier tail than a Gamma law. A plain CFAR therefore fires thousands of times per scene; only bright targets (>= 13 dB above background, VV >= -10 dB) are counted. Salt marshes and mudflats exposed at the Sentinel-1 tide are bright in radar, so Sentinel-1 uses water from its own image.
- **Sentinel-1 on the same days.** 15 of the 22 dates have a Sentinel-1 pass over the lagoon (Sentinel-1A, and Sentinel-1C in June 2025), at about 05:19 UTC (descending) or 16:58-17:07 UTC (ascending). The 7 others have none, a consequence of Sentinel-1B's loss in December 2021.

## What this repository cannot reproduce

The authors' boat outlines are included (`data/annotations/`), and `scripts/evaluate_annotations.py` scores both methods against them. Two parts of the published pipeline are not part of the repository: the trained U-Net, and the polygon the authors used as land mask. Retrained on the outlines of three dates, the U-Net does not generalise to a new date ([accuracy.md](accuracy.md#against-the-authors-annotations)), so `--method paper` runs the threshold stage and the wake rule, with generic colour limits (limits learned from the outlines do no better), and an approximate lagoon polygon stands in for the land mask. Counts therefore differ from the paper's. A network trained on more annotations can be passed with `--model`, and both evaluation scripts will score it.
