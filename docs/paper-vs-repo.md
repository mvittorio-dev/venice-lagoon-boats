# The paper and this repository, side by side

> Kanan, A.H., Vittorio, M., & Giupponi, C. (2026). A Deep Learning Approach for Boat Detection in the Venice Lagoon. *Remote Sensing*, 18(3), 421. https://doi.org/10.3390/rs18030421

The repository rebuilds the paper's method from the published text and keeps its parameters: `--method paper` in `scripts/run_study.py`, `method="paper"` in `pipeline.detect_s2`. It is the reference. The default detector is an improved method, summarised after the table and scored against the paper's in [accuracy.md](accuracy.md). Each step of the paper's method below is marked:

- **As published**: the same step with the same values.
- **Interpreted**: the text allows more than one reading; the reading used here and the reason are in [method.md](method.md#choices-the-text-leaves-open), and the other reading is one parameter away.
- **Added**: not in the paper; added for reproducibility or for the Sentinel-1 comparison, and switchable or separate from the paper's steps.

| Step | Paper | Repository | Status |
|---|---|---|---|
| Images | 22 cloud-free Sentinel-2 L2A dates, 2023-2025 (Table 1) | The same 22 dates; weekday computed from each date | As published (3 weekday corrections, see below) |
| Download | openEO API, Copernicus Data Space Ecosystem | `scripts/download_openeo.py` (same route, needs your login); `scripts/download_scenes.py` (same L2A product from public STAC archives, no login) | As published + added |
| Study area | Physical boundary of the lagoon, open lagoon only, land masked with a polygon | Approximate lagoon polygon derived from Sentinel-2 (`src/lagoonboats/data/lagoon_area.geojson`), replaceable with the official boundary | Interpreted (the polygon was not published) |
| Water | Land mask | NDWI water, 20 m away from every shore | Added |
| Clouds | Cloud-free images selected | Thick cloud and cloud-shadow pixels (scene classification) removed from the water searched; haze kept, as boats are visible through it | Added |
| Candidates | RGB thresholds at the 1st-99th percentile of annotated boat pixels, brighter than the 3x3 and 5x5 neighbourhood by 15-20%, connected components, brightest pixel per boat | `threshold.py`, same rule; limits learned from your annotations with `learn_limits` | As published (generic limits are used only when no annotations are given) |
| Segmentation | U-Net, ResNet-34 encoder pre-trained on ImageNet, 256 x 256 RGB patches, 1st-99th percentile stretch, flips, +/-15 degree rotation, brightness/contrast jitter, BCE, Adam 1e-4, batch 16, 50 epochs, early stopping (patience 10), 70/15/15 split | `unet.py`, same architecture and training set-up in PyTorch (the paper used TensorFlow); optional weighting of boat pixels in the loss (`pos_weight`, default 1 = as published). Retrained on the authors' outlines it does not generalise to a new date ([accuracy.md](accuracy.md#against-the-authors-annotations)), so no trained network is shipped | As published (framework differs) |
| Combining the two | "Thresholding for initial candidates + U-Net for refinement" | Three modes: threshold only, U-Net only, refine (default with a model) | Interpreted |
| Wake analysis | 19 x 19 window, I = 0.6 G + 0.4 B, Gaussian 0.6/0.8, background ring with top 15% clipped, median and 1.4826 x MAD | `wake.py`, same | As published |
| Boat core | T = max(80th percentile, Otsu), 1-px opening, brightest pixel = head, core area and contrast | Same; unopened core used if the opening removes it | As published + one fallback |
| Wake scan | 36 rays, tau = max(0.03, 0.8 sigma), fading <= 25% rise, mean excess > 0.040, Spearman rho <= 0.2, uniqueness >= 1.3 | Same values; uniqueness compares directions more than 30 degrees apart | As published + one interpretation |
| Intensity units | Bands stretched 1st-99th percentile, thresholds described as % brighter | Reflectance by default (`intensity_units`), stretched available | Interpreted. The authors' input files are reflectance x 10,000 (int16), read here as reflectance (DN / 10,000, as in the authors' processing scripts), the reading consistent with the paper's standing-boat counts |
| Moving / standing rule | Moving if valid wake >= 3 px, or >= 6 px (also given as 5 px) regardless; standing if core <= 9 px, contrast <= 0.12, wake <= 2 px, excess <= 0.045 | Same; long-wake value 6 px by default, a parameter; third label "unclassified" | As published |
| Sensitivity | Table 2: moving counts for thresholds of 2-5 px | `wake.sensitivity`, reproduces Table 2's arithmetic exactly (test) | As published |
| Accuracy | Visual check of ~500 boats in 10 test patches | `unet.evaluate` on the held-out 15% (pixel precision, recall, F1, IoU); a labelled reference set of 185 boats in five areas, scored with `scripts/evaluate_reference.py` | Added |
| Index maps | WRI (standing) and WTI (moving), Ordinary Kriging in ArcGIS Pro, 0-1 | Counts per 250 m cell divided by the number of clear observations, Ordinary Kriging (PyKrige), 0-1 | As published, with coverage correction added |
| Counts | Figures 5 and 7 | `counts_by_season.csv`, `counts_summer_by_day_type.csv` | As published |
| Sentinel-1 | Discussed (does not detect small wooden or fibreglass boats), not processed | CFAR on terrain-corrected VV over radar-derived water, clutter estimated per scene, fixed structures removed, compared date by date | Added |

## The authors' input images

One of the authors' original files (`openEO_2023-07-09Zsu.tif`, downloaded through openEO) was checked against the image this repository downloads for the same date:

- **Extent:** 12.09-12.68 E, 45.15-45.61 N, the whole lagoon.
- **Grid:** UTM zone 33N (EPSG:32633), 10 m; this repository uses zone 32N (EPSG:32632), so pixels are offset but the area is the same.
- **Bands:** B04, B03, B02 only, int16, Level-2A reflectance x 10,000 with the processing-baseline offset applied (small negative values over dark water). No near-infrared and no scene classification, so the paper's pipeline had no NDWI water mask and no cloud mask; it relied on the land polygon.
- **Values:** over lagoon water, the authors' values / 10,000 and this repository's reflectance agree pixel for pixel (median difference 0.0000 in all three bands). The same product is used.
- **Boat annotations:** the authors' outlines of 219 boats on 28 July, 14 September and 21 September 2024 are in `data/annotations/`, and `scripts/evaluate_annotations.py` scores both methods against them ([accuracy.md](accuracy.md#against-the-authors-annotations)).
- **Processing scripts:** the authors' scripts read the three visible bands, divide by 10,000 and clip to 0-1 before the network; boat annotations were drawn as polygons on 28 July, 14 September and 21 September 2024 and rasterised to masks; a land mask and the study-area polygon are in UTM 33N.
- **Other dates:** the authors' folders hold files for 15 of the 22 dates of Table 1, all from the same openEO collection. The repository's downloads are taken to match the authors' images for all 22 dates.

## The improved detector (default)

Added after publication, so that users get the most accurate version of the software. The paper remains the reference; `--method paper` runs it.

| Step | Paper | Improved detector | Why |
|---|---|---|---|
| Candidates | Fixed RGB limits learned from annotated boats, 15-20% brighter than the neighbourhood | Peaks at least 4 robust standard deviations above the local water background, the noise measured locally (about 350 m) | Works without annotations; follows the turbidity of the water instead of one colour range |
| Boat or not | U-Net segmentation | Random forest on contrast, size, shape, distance to land, water texture, wake measures and recurrence across dates | Shores, quays, structures and textured water were two-thirds of the paper rule's detections without the paper's trained network |
| Fixed objects | Not addressed (the land polygon removes land) | Recurrence: share of the other dates with a bright spot at the same place | Piles, markers and berths recur on most dates; boats in the open lagoon rarely do |
| Moving or standing | Wake rule; a third of the boats stay unclassified | Random forest on the paper's wake measures plus the shift of the boat between bands (B02 to B04: 1.005 s) | Every boat gets a label; agreement with the reference 0.81 vs 0.74 |
| Accuracy on the reference set | F1 0.49 (generic limits, no U-Net) | F1 0.86 | [accuracy.md](accuracy.md) |

## Where the published text and the data disagree

These were found while rebuilding the method. None changes the method; several matter for anyone repeating the study.

1. **Coordinates of the study area.** Section 2 gives 45.10-45.35 N, 12.10-12.40 E. That box contains only the southern lagoon (Chioggia, Pellestrina, the Brenta mouth); Venice (45.44 N), Murano, Burano and the airport, shown in Figure 1 and discussed in the results, lie north of it. **Settled by the authors' files:** the image used for 9 July 2023 covers 12.09-12.68 E, 45.15-45.61 N, the whole lagoon, so the printed box is a typo and the analysis covered the whole lagoon. The repository uses 12.13-12.60 E, 45.17-45.58 N, inside that extent.
2. **Weekdays in Table 1.** 28 January 2024 was a Sunday (listed as Tuesday), 30 January 2024 a Tuesday (listed as Thursday), 4 May 2024 a Saturday (listed as Sunday). All are "winter" images, which are not split by weekday, so Figures 5 and 7 are not affected.
3. **Clouds on listed dates.** The scene classification flags much of the lagoon as cloud or haze on several listed dates: 14 September 2024 (95% of the lagoon water), 29 May 2024 (83%), 4 February 2024 (81%, thin cirrus), 28 January 2024 (43%, the whole southern lagoon) and 4 May 2024 (34%). The authors' download log confirms the listed dates were the images used (product IDs in `data/paper_products.csv` for the five winter dates), cloud included. Much of it is haze that boats are visible through (the authors outlined 39 boats on 14 September), and the repository searches it; the archive also has a clear Tuesday, 23 January 2024, that could replace 28 January in a future run.
4. **Acquisition time.** "Around 10:05 a.m." is in UTC: the lagoon is imaged at about 10:08 or 10:18 UTC, 11:08-12:18 local time.
5. **Coverage.** On the 10:08 UTC orbit the edge of the swath crosses the lagoon and its western part has no data; the index maps here divide by the number of clear observations per cell.
6. **Section 3.5.4 wording.** The paragraph after the rule says "classifies the boat as standing" where the conditions listed are those for a moving boat.
