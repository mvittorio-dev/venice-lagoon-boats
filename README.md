# Small boats in the Venice lagoon from Sentinel-2 (and what Sentinel-1 sees)

Code and samples for

> Kanan, A.H., Vittorio, M., & Giupponi, C. (2026). **A Deep Learning Approach for Boat Detection in the Venice Lagoon.** *Remote Sensing*, 18(3), 421. https://doi.org/10.3390/rs18030421 (open access)

**Contact for the algorithm and this code:** Michele Vittorio (see [Contact](#contact)).

The paper maps where small boats move and stop in the Venice lagoon from free Sentinel-2 images, and turns them into two indices: the **Water Transportation Index** (WTI, moving boats along the canals) and the **Water Recreation Index** (WRI, standing boats where people stop to fish, swim and sunbathe). Comparing summer with winter, and summer weekends with weekdays, shows where the lagoon is used for recreation and which routes carry the most traffic.

This repository does three things:

- **rebuilds the paper's method** in open Python code, step by step, with the paper's parameters (`--method paper`), as the reference;
- adds an **improved detector**, the default, which finds boats against the local water instead of fixed colour limits and tells moving from standing boats with a classifier trained on a labelled reference set. It finds 81% of the boats the authors outlined by hand, against 65% for the paper's rule without its network; on the reference set about 5 of 6 of its detections are boats, against 1 in 3, and it labels every boat where the paper's rule leaves a third unclassified ([docs/accuracy.md](docs/accuracy.md));
- runs both on the 22 dates of the paper and adds what the paper discussed but did not process: **the same days seen by Sentinel-1 radar**.

![Venice and the Lido inlet on Sunday 28 July 2024: Sentinel-2 at 10:08 UTC with moving and standing boats, Sentinel-1 at 17:07 UTC with one bright target; the open sea beyond the Lido is dimmed](docs/figures/s1_vs_s2.png)

The study area is the lagoon, as in the paper: boats on the open sea beyond the Lido (dimmed above) are not searched for or counted.

## What is here

| | |
|---|---|
| `src/lagoonboats/` | download, water and cloud masks, the improved detector (`improved.py`), the paper's pipeline (RGB thresholding, U-Net, wake rule), WRI/WTI maps, Sentinel-1 CFAR |
| `scripts/` | download the 22 dates (with or without a Copernicus account), run the whole study, score both methods (against the authors' outlined boats and the reference set), train the U-Net, cut samples |
| `data/samples/` | small Sentinel-2 and Sentinel-1 crops of the lagoon to try the code without downloading |
| `data/annotations/` | the authors' own outlines of 219 boats on three dates, and the scores of both methods against them |
| `data/reference/` | the reference set: five labelled 4 km crops, the labels and the scores |
| `src/lagoonboats/data/` | the 22 dates of Table 1, an approximate lagoon polygon, the training table of the improved detector |
| `docs/paper-vs-repo.md` | **the paper and this code side by side**, step by step |
| `docs/accuracy.md` | **how accurate each method is**, against the authors' outlined boats and a reference set, and the limits of both checks |
| `docs/method.md` | every parameter, where it comes from, and the choices the text leaves open |
| `docs/memory.md` | memory and time needed, and what to do on a small machine |
| `examples/demo.py` | every step on synthetic scenes with known boats, offline, in seconds |

## Quick start

```bash
pip install -e ".[download,maps,dev]"     # add ".[unet]" for the U-Net (PyTorch)
python examples/demo.py                   # synthetic scenes, no download
pytest                                    # 32 tests, including the real sample crops and the demo

python scripts/download_scenes.py --out data/scenes                    # 22 dates, ~5 GB, no account
python scripts/run_study.py --scenes data/scenes --out results         # improved detector: detections, counts, maps
python scripts/evaluate_reference.py                                   # accuracy of both methods on the reference set
python scripts/evaluate_annotations.py --scenes data/scenes             # ... and against the authors' outlined boats
```

The paper's pipeline, as published, runs with `--method paper`; with your own annotations (boat pixels marked on a few scenes) and a trained U-Net it runs in full:

```bash
python scripts/run_study.py --scenes data/scenes --method paper --out results_paper
python scripts/train_unet.py --patches annotations/ --out unet.pt
python scripts/run_study.py --scenes data/scenes --method paper --limits limits.json --model unet.pt --out results_paper
```

## How it works

Common to both methods:

1. **Images.** The 22 cloud-free Sentinel-2 Level-2A dates of the paper (2023-2025, 11 "summer" June-September and 11 "winter", the rest of the year; 6 summer weekdays and 5 summer weekends), blue, green, red and near-infrared at 10 m.
2. **Water.** The lagoon (not the open sea), water by NDWI, without thick cloud and cloud shadow (boats are still searched for under haze).

**Improved detector** (default, `improved.py`):

3. **Candidates.** Every peak in the visible bands at least 4 times the local noise above the water around it; one point per peak. Measuring the noise locally keeps textured water (uncovered shallows, ripples, haze) from filling with false boats.
4. **Features.** For each candidate: brightness and contrast in each band, size and elongation, distance to land, the paper's wake measures (run length, excess, uniqueness), and the shift of the boat between bands. Sentinel-2 records the bands a fraction of a second apart (red 1.0 s after blue), so a fast boat moves between them.
5. **Recurrence.** How often a bright spot sits at the same place on the other dates. Piles, markers and berths come back; boats in the open lagoon do not. This is the single strongest clue to "fixed object, not a boat".
6. **Classifiers.** Two random forests trained on the reference set decide boat or not, then moving or standing. Every boat gets a label.

**Paper's pipeline** (`--method paper`):

3. **Candidates.** Pixels whose colour falls within the range of annotated boats and that are 15-20% brighter than their 3 x 3 and 5 x 5 neighbourhood.
4. **U-Net** (ResNet-34 encoder) refines the candidates where boats are packed together or blend with moorings, shallows and urban edges, when a trained network is passed with `--model`.
5. **Moving or standing.** Around each boat, 36 rays look for a wake that fades with distance in one clear direction. A wake of at least 3 pixels (30 m) means moving; a small, faint boat with no wake means standing; otherwise unclassified.

Then, for both:

7. **WRI and WTI.** Standing and moving boats are counted on a grid, divided by the number of clear observations, and interpolated by Ordinary Kriging into maps from 0 to 1.
8. **Sentinel-1.** On the days with a radar pass, bright targets are found with CFAR on terrain-corrected VV backscatter over radar-dark water; structures that recur on many dates are set aside.

## The paper and this code

`--method paper` follows the paper, with its parameters. Where the text can be read in two ways, both readings are available and the choice is explained; what is new (the improved detector, cloud masking, the lagoon polygon, the Sentinel-1 comparison, the reference set, tests) is marked as added. The full table is in **[docs/paper-vs-repo.md](docs/paper-vs-repo.md)**.

Rebuilding the method from the text also turned up a few places where the published text and the data were not fully aligned: the coordinates of the study area in Section 2 cover only the southern lagoon (the authors' images cover the whole lagoon), three weekdays in Table 1 are off by one to two days, some listed dates are partly cloudy or hazy over the lagoon, and the "10:05 a.m." overpass is in UTC. They are listed in [docs/paper-vs-repo.md](docs/paper-vs-repo.md#differences); none changes the method.

## Results on the 22 dates

Run with `scripts/run_study.py` over the whole lagoon with the improved detector (the default). They are not the paper's numbers: the paper's counts come from its own trained network, which is not part of this repository.

![Detections per date: Sentinel-2 moving and standing boats, and Sentinel-1 bright targets](docs/figures/per_date.png)

Boats per image, averaged over each group of dates (all 22 dates; three are mostly under cloud or haze):

| | Moving | Standing | All detections |
|---|---|---|---|
| Summer (11 images) | 297 | 397 | 694 |
| Winter (11 images) | 127 | 164 | 291 |
| Summer weekdays (6) | 237 | 379 | 616 |
| Summer weekends (5) | 368 | 418 | 787 |

Summer has about 2.3 times as many moving boats as winter and 2.4 times as many standing boats, and summer weekends have 1.6 times as many moving boats as weekdays, the directions the paper reports (about x2 moving and x4 standing in summer, more than x2 standing at weekends). The weekend contrast in standing boats is weaker here: one summer weekday, 2 June 2023, has the highest count of all, much of it on shallow water with the bottom showing, where standing counts are least certain ([docs/accuracy.md](docs/accuracy.md#shallow-water-with-the-bottom-showing)). The paper's method, run with generic limits and no U-Net (`--method paper`), gives the same directions with weaker contrasts and a third of the detections unclassified.

**Sentinel-1 on the same days** (15 of the 22 dates have a pass) finds between 1 and 176 bright targets over the lagoon, against about 140 to 1,270 Sentinel-2 detections. Most small boats are invisible to the radar at 10 m, as the paper states; the bright targets are most likely larger or metal-hulled vessels (not checked one by one), and they change from pass to pass. Getting there needed three corrections that matter for anyone using Sentinel-1 in a lagoon: water taken from the radar image itself (marshes and mudflats exposed at the Sentinel-1 tide are bright), clutter statistics estimated per scene (lagoon water measures 5.4-7.8 looks, not the nominal 4.4, and has a heavy tail), and only targets well above that clutter counted.

![Water Transportation Index and Water Recreation Index, summer and winter](docs/figures/indices.png)

The index maps are scaled 0-1 within each map, as in the paper, so they show where boats concentrate in each season, not how many there are.


## Limits

- **Resolution.** At 10 m a boat under 10 m long is a fraction of a pixel. Large boats are found reliably; small ones are missed more often (Section 3.6 of the paper).
- **Accuracy is measured two ways**, both small: against 198 boats the authors outlined on three dates (the improved detector finds 81%, the paper's rule without its network 65%), and against a reference set of 185 boats in five areas labelled by eye and by recurrence across dates. See [docs/accuracy.md](docs/accuracy.md).
- **Shallow water with the bottom showing** (the northern lagoon in late spring and summer) still produces false standing boats; treat those counts with caution.
- **Moving vs standing** agrees with the reference for about four boats in five: at 10 m a slow boat's short wake and a small boat with no wake look alike.
- **The paper's U-Net.** Retrained on the authors' outlines from three dates it does not generalise to a new date (too few annotated boats; [docs/accuracy.md](docs/accuracy.md#against-the-authors-annotations)), so `--method paper` runs its threshold stage and wake rule, and a network trained on more annotations can be passed with `--model` (see below).
- **Sentinel-1 and Sentinel-2 never see the same boats.** Sentinel-2 passes at about 10:10 UTC, Sentinel-1 at about 05:20 or 17:00 UTC. The comparison is between how many boats each sensor can see and where, not boat by boat.

## Annotating boats and training the U-Net

`scripts/make_patches.py` cuts 256 x 256 patches from downloaded scenes as GeoTIFFs. Mark boat pixels in any GIS (the paper used ArcGIS Pro; QGIS works) as a mask GeoTIFF with the same name plus `_mask`. Then:

```bash
python scripts/train_unet.py --patches annotations/ --out unet.pt   # also writes limits.json for step 3
```

The split is 70/15/15 and the last 15% is scored once, after training. The authors' outlines in `data/annotations/` (28 July, 14 and 21 September 2024) are the paper's training data and can be rasterised into these masks; the ImageNet encoder weights are downloaded on first use.

## Memory

A full run over the lagoon for all 22 dates takes about 22 minutes and 2.6 GB of RAM; [docs/memory.md](docs/memory.md) gives the measured numbers and what to change on a smaller machine (process one date at a time, packed masks, tiles, smaller kriging neighbourhood, smaller U-Net batches).

## Data and licences

- Sentinel-2 and Sentinel-1 data: Copernicus, free and open; contains modified Copernicus Sentinel data (2023-2025). Sentinel-2 L2A served by Element 84 Earth Search; Sentinel-1 RTC by Microsoft Planetary Computer; both can also be obtained from the Copernicus Data Space Ecosystem.
- Code: MIT (see `LICENSE`). Image crops in `data/samples/` and `data/reference/`: CC BY 4.0, derived from Copernicus Sentinel data. Labels and boat outlines in `data/reference/` and `data/annotations/`: CC BY 4.0.

## Related

For small-object detection in Sentinel-1 and Sentinel-2 anywhere, not only in the lagoon, with ship detection on radar, per-object features and matching against AIS, see [s1s2-small-objects](https://github.com/mvittorio-dev/s1s2-small-objects).

## Authors

- Akbar Hossain Kanan (kanan.sust@gmail.com)
- Michele Vittorio, **contact person for the algorithm and this repository**
- Carlo Giupponi (cgiupponi@unive.it)

## Contact

Michele Vittorio is the contact person for the algorithm and the code in this repository, both the paper's method as rebuilt here and the improved detector. For questions, bug reports or suggestions about them, please [open an issue](https://github.com/mvittorio-dev/venice-lagoon-boats/issues). For questions about the published article, contact its corresponding author, Akbar Hossain Kanan (kanan.sust@gmail.com).

## Citation

If you use this code, please cite the article (see `CITATION.cff`).

## Acknowledgements

The research was supported by the Fondazione Eni Enrico Mattei (FEEM), Climate Change Adaptation Programme, Venice.

**Use of AI.** The code of this repository was written with the assistance of Claude (Anthropic), an AI model, rebuilding the method from the published article. Claude also helped label the reference set that trains and scores the improved detector, as stated in [docs/accuracy.md](docs/accuracy.md); the second accuracy check uses the authors' own boat outlines as its reference instead.
