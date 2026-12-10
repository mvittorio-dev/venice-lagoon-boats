# Small boats in the Venice lagoon from Sentinel-2 (and what Sentinel-1 sees)

Code and samples for

> Kanan, A.H., Vittorio, M., & Giupponi, C. (2026). **A Deep Learning Approach for Boat Detection in the Venice Lagoon.** *Remote Sensing*, 18(3), 421. https://doi.org/10.3390/rs18030421 (open access)

The paper maps where small boats move and stop in the Venice lagoon from free Sentinel-2 images, and turns them into two indices: the **Water Transportation Index** (WTI, moving boats along the canals) and the **Water Recreation Index** (WRI, standing boats where people stop to fish, swim and sunbathe). Comparing summer with winter, and summer weekends with weekdays, shows where the lagoon is used for recreation and which routes carry the most traffic.

This repository rebuilds that method in open Python code, step by step, with the paper's parameters, runs it on the 22 dates of the paper, and adds what the paper discussed but did not process: **the same days seen by Sentinel-1 radar**.

![Venice and the Lido inlet on Sunday 28 July 2024: Sentinel-2 at 10:08 UTC with moving and standing boats, Sentinel-1 at 17:07 UTC with one bright target](docs/figures/s1_vs_s2.png)

## What is here

| | |
|---|---|
| `src/lagoonboats/` | the method: download, water and cloud masks, RGB thresholding, U-Net, wake-based moving/standing classification, WRI/WTI maps, Sentinel-1 CFAR |
| `scripts/` | download the 22 dates (with or without a Copernicus account), run the whole study, train the U-Net, cut samples |
| `data/samples/` | small Sentinel-2 and Sentinel-1 crops of the lagoon to try the code without downloading |
| `src/lagoonboats/data/` | the 22 dates of Table 1, and an approximate lagoon polygon |
| `docs/paper-vs-repo.md` | **the paper and this code side by side**, step by step |
| `docs/method.md` | every parameter, where it comes from, and the choices the text leaves open |
| `docs/memory.md` | memory and time needed, and what to do on a small machine |
| `examples/demo.py` | every step on synthetic scenes with known boats, offline, in seconds |

## Quick start

```bash
pip install -e ".[download,maps,dev]"     # add ".[unet]" for the U-Net (PyTorch)
python examples/demo.py                   # synthetic scenes, no download
pytest                                    # 25 tests, including the real sample crops

python scripts/download_scenes.py --out data/scenes                    # 22 dates, ~5 GB, no account
python scripts/run_study.py --scenes data/scenes --out results         # detections, counts, maps
```

With your own annotations (boat pixels marked on a few scenes) and a trained U-Net, the full pipeline of the paper runs:

```bash
python scripts/train_unet.py --patches annotations/ --out unet.pt
python scripts/run_study.py --scenes data/scenes --limits limits.json --model unet.pt --out results
```

## How it works

1. **Images.** The 22 cloud-free Sentinel-2 Level-2A dates of the paper (2023-2025, 11 "summer" June-September and 11 "winter"; 6 summer weekdays and 5 summer weekends), blue, green, red and near-infrared at 10 m.
2. **Water.** The lagoon (not the open sea), water by NDWI, 20 m away from every shore, without cloud and cloud shadow.
3. **Candidates.** Pixels whose colour falls within the range of annotated boats and that are 15-20% brighter than their 3 x 3 and 5 x 5 neighbourhood; one point per boat.
4. **U-Net** (ResNet-34 encoder) refines the candidates where boats are packed together or blend with moorings, shallows and urban edges.
5. **Moving or standing.** Around each boat, 36 rays look for a wake: a trail of pixels brighter than the local water that fades with distance in one clear direction. A confirmed wake of at least 3 pixels (30 m) means moving; a small, faint boat with no wake means standing.
6. **WRI and WTI.** Standing and moving boats are counted on a grid, divided by the number of clear observations, and interpolated by Ordinary Kriging into maps from 0 to 1.
7. **Sentinel-1.** On the days with a radar pass, bright targets are found with CFAR on terrain-corrected VV backscatter over radar-dark water; structures that recur on many dates (channel markers, piles) are set aside.

## The paper and this code

The core method is the paper's, with its parameters. Where the text can be read in two ways, both readings are available and the choice is explained; what is new (cloud masking, the lagoon polygon, the Sentinel-1 comparison, tests) is marked as added. The full table is in **[docs/paper-vs-repo.md](docs/paper-vs-repo.md)**.

Rebuilding the method from the text also turned up a few places where the published text and the data disagree: the coordinates of the study area in Section 2 cover only the southern lagoon, three weekdays in Table 1 are off by one to two days, several listed dates are cloudy over the lagoon in the archive, and the "10:05 a.m." overpass is in UTC. They are listed in [docs/paper-vs-repo.md](docs/paper-vs-repo.md#where-the-published-text-and-the-data-disagree); none changes the method.

## Results on the 22 dates

Run with `scripts/run_study.py` over the whole lagoon, **with generic colour limits and no U-Net** (the paper's annotations and trained network were not published). These numbers show that the pipeline works and in which direction the data point; they are not the paper's results.

![Detections per date: Sentinel-2 moving, standing and unclassified boats, and Sentinel-1 bright targets](docs/figures/per_date.png)

Boats per image, averaged over each group of dates (all 22 dates; three are mostly under cloud):

| | Moving | Standing | All detections |
|---|---|---|---|
| Summer (11 images) | 277 | 361 | 1,399 |
| Winter (11 images) | 193 | 242 | 1,043 |
| Summer weekdays (6) | 254 | 354 | 1,465 |
| Summer weekends (5) | 304 | 369 | 1,321 |

Summer has more moving boats than winter (x1.4) and more standing boats (x1.5), and summer weekends have more moving boats than weekdays, the direction the paper reports. The paper's contrasts are stronger (about x2 for moving and x4 for standing boats in summer, more than x2 for standing boats at weekends); the trained U-Net and colour limits learned from annotated boats, which remove many false candidates, are the expected difference. Many candidates stay "unclassified": the rule asks for clear wake evidence one way or the other.

**Sentinel-1 on the same days** (15 of the 22 dates have a pass) finds between 1 and 109 bright targets over the lagoon, against several hundred to a few thousand Sentinel-2 detections. Most small boats are invisible to the radar at 10 m, as the paper states; the bright targets are most likely larger or metal-hulled vessels (not checked one by one), and they change from pass to pass. Getting there needed three corrections that matter for anyone using Sentinel-1 in a lagoon: water taken from the radar image itself (marshes and mudflats exposed at the Sentinel-1 tide are bright), clutter statistics estimated per scene (lagoon water is far from the nominal 4.4 looks and has a heavy tail), and only targets well above that clutter counted.

![Water Transportation Index and Water Recreation Index, summer and winter](docs/figures/indices.png)

The index maps are scaled 0-1 within each map, as in the paper, so they show where boats concentrate in each season, not how many there are.


## Limits

- **Resolution.** At 10 m a boat under 10 m long is a fraction of a pixel. Large boats are found reliably; small ones are missed more often (Section 3.6 of the paper).
- **What the code cannot reproduce on its own.** The paper's annotated patches, trained U-Net and land polygon were not published. Without them the candidate step runs with generic colour limits and the U-Net is skipped, so the counts here are a demonstration of the pipeline, not the paper's results. Adding annotations (see below) closes the gap.
- **Wakes.** Intersecting wakes, strong wind, haze and moored clusters confuse the moving/standing rule; many boats stay "unclassified".
- **Sentinel-1 and Sentinel-2 never see the same boats.** Sentinel-2 passes at about 10:10 UTC, Sentinel-1 at about 05:20 or 17:00 UTC. The comparison is between how many boats each sensor can see and where, not boat by boat.
- **Ground truth.** Boats move; there is no complete list of boats on the water at 10:10 UTC. Accuracy rests on annotated images.

## Annotating boats and training the U-Net

`scripts/make_patches.py` cuts 256 x 256 patches from downloaded scenes as GeoTIFFs. Mark boat pixels in any GIS (the paper used ArcGIS Pro; QGIS works) as a mask GeoTIFF with the same name plus `_mask`. Then:

```bash
python scripts/train_unet.py --patches annotations/ --out unet.pt   # also writes limits.json for step 3
```

The split is 70/15/15 and the last 15% is scored once, after training.

## Memory

A full run over the lagoon for all 22 dates needs a few GB of RAM; [docs/memory.md](docs/memory.md) gives the measured numbers and what to change on a smaller machine (process one date at a time, packed masks, tiles, smaller kriging neighbourhood, smaller U-Net batches).

## Data and licences

- Sentinel-2 and Sentinel-1 data: Copernicus, free and open; contains modified Copernicus Sentinel data (2023-2025). Sentinel-2 L2A served by Element 84 Earth Search; Sentinel-1 RTC by Microsoft Planetary Computer; both can also be obtained from the Copernicus Data Space Ecosystem.
- Code: MIT (see `LICENSE`). Samples in `data/samples/`: CC BY 4.0, derived from Copernicus Sentinel data.

## Citation

If you use this code, please cite the article (see `CITATION.cff`).

## Acknowledgements

The research was supported by the Fondazione Eni Enrico Mattei (FEEM), Climate Change Adaptation Programme, Venice. The code was rebuilt from the published article with the help of AI tools.
