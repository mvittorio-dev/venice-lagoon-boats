# Memory and compute

Measured on a cloud machine with 8 GB of RAM and no GPU, for the whole lagoon (a 4,710 x 3,872 px grid at 10 m, 22 Sentinel-2 and 15 Sentinel-1 dates): `scripts/run_study.py` with the improved detector (two passes over the dates: recurrence maps, then candidates, features and classifiers; Sentinel-1 CFAR; eight kriging maps) took **about 22 minutes and peaked at 2.5-2.6 GB of RAM**; the per-scene Sentinel-1 speckle estimate adds about 4 seconds per radar date. The paper's method (`--method paper`, threshold stage and wake classification) took about 28 minutes and peaked at 2.1 GB. The recurrence maps are kept as packed bits, one per date, so the second pass adds little memory. An earlier version that kept every date's masks as full boolean arrays peaked at 3.1 GB on a grid 2.6 times smaller; storing them as packed bits is what keeps memory flat as dates or area grow. The U-Net stage adds its own needs, below.

## Where the memory goes

| Item | Size | Why |
|---|---|---|
| One Sentinel-2 scene on the lagoon grid | 4,710 x 3,872 px x 5 bands x 4 bytes ≈ **365 MB** (about 240 MB as a compressed file) | float32 reflectance; intermediate arrays (RGB, intensity, filters) roughly double it while a date is processed |
| One Sentinel-1 scene | 2 bands ≈ **146 MB** | float32 linear power |
| Water and observed masks kept for every date | 18.2 M px x 2 masks x 22 dates: **800 MB** as booleans, **100 MB** packed (`study.Packed`, the default) | needed for the index maps and the comparison |
| Kriging | a full solve over *n* cells needs an *n* x *n* matrix: 10,000 cells ≈ **800 MB**, 20,000 ≈ 3.2 GB | avoided with a moving neighbourhood of 64 cells (`IndexParams.n_closest`) |
| U-Net training | batch 16 x 3 x 256 x 256 plus ResNet-34 activations ≈ **2-4 GB** (GPU or RAM) | the paper's batch size |
| U-Net prediction | one 256 x 256 tile at a time | `unet.predict` tiles the scene with overlap |
| Download | read window by window from cloud-optimised GeoTIFFs | only the lagoon box is read, never whole 110 km tiles |

## If you run out of memory

- **Process one date at a time.** `study.run_s2` loads one scene, keeps only its detections and masks, and frees it. Run `scripts/run_study.py --no-maps` to skip the maps, and make them later from the saved detections.
- **Keep fewer masks.** Masks are already stored as packed bits (`study.Packed`, 8 x smaller); recomputing them when a map needs them saves the rest.
- **Use a smaller area.** Change `LAGOON_BBOX` in `config.py`, or crop the GeoTIFFs (`rasterio` windows), to work on the central lagoon only.
- **Store reflectance as integers.** Saving bands as uint16 (reflectance x 10,000) halves the files and memory; convert to float only inside the window being analysed.
- **Tile large rasters.** For larger areas or many more dates, read and process in blocks (`rasterio` block windows, or `rioxarray` with `dask` chunks); the threshold and wake steps only need a margin of 10 px around each block (the 19 x 19 wake window), so blocks can overlap by 10 px and be stitched.
- **Kriging.** Keep `n_closest` small (32-64), raise `cell_m` (fewer cells), or replace kriging with a kernel density estimate for quick looks.
- **U-Net.** Lower the batch size (8 or 4) and use mixed precision on a GPU (`torch.autocast`); on CPU, train on fewer patches first to check the set-up. Keep `stride` in `unet.predict` at about 3/4 of the patch so that tile edges are not used.
- **Sentinel-1.** CFAR uses moving-window sums (`scipy.ndimage.uniform_filter`), whose memory is a few copies of the image; split the scene into blocks with a margin of `background` pixels if needed.

## Time

- Download: 2-6 minutes per date for Sentinel-2 and Sentinel-1 together over the whole lagoon (about 5.8 GB for 22 dates), depending on the connection; dates can be downloaded in parallel into separate folders.
- Threshold + wake classification: about 1 minute per date on one CPU core for the whole lagoon; the wake step loops over detections, so dates with thousands of candidates take longest.
- Per-candidate features: each wake window is cut from the scene without padding the whole image (an earlier version padded the full 18-megapixel scene for every candidate and was many times slower).
- Kriging: a few minutes for the eight maps with a 64-cell neighbourhood.
- U-Net training: minutes per epoch on a GPU for a few hundred patches; much longer on CPU.
