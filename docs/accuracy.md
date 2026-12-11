# How accurate is it?

The paper assessed accuracy visually, on about 500 boats in ten test patches (Section 3.6). No complete list of the boats on the lagoon at 10:10 UTC exists. This repository scores the paper's rule and an improved detector in two ways, and ships everything needed to repeat both:

- against **the authors' own boat outlines** on three dates (`data/annotations/`, `scripts/evaluate_annotations.py`): a check by people, but of whether boats are found, not of false alarms or of moving vs standing;
- against a **reference set** built for this repository (`data/reference/`, `scripts/evaluate_reference.py`): every bright spot in five areas labelled, so it measures false alarms and labels too, but the labels are Claude's.

## Reference set

- **Areas:** five 4 km x 4 km crops, chosen for variety. The central 3 km x 3 km of each is labelled:

  | Crop | Date | What it covers |
  |---|---|---|
  | `venice_summer` | Sunday 28 July 2024 | Venice and the Lido inlet |
  | `venice_winter` | Tuesday 19 December 2023 | the same area in winter |
  | `south_chioggia` | Sunday 9 July 2023 | the open southern lagoon near Chioggia |
  | `north_burano` | Saturday 21 September 2024 | the northern lagoon around Burano |
  | `north_shallows` | Friday 2 June 2023 | northern channels and shallows with the bottom showing, added after the full study exposed this case (see below) |

- **Candidates:** every local brightness peak on water at least 4 times the local noise above the water around it, peaks at least 3 px apart. That is 852 spots in the labelled areas. Boats with long wakes and boats packed in moorings each get their own marker.
- **Visual labels:** each spot was inspected on 1 km tiles enlarged 8x and labelled moving boat (wake or trail), standing boat, not a boat (shore, structure, turbid or textured water, the trail of another boat) or can't tell. The inspection was done by Claude (Anthropic's AI model) and **should be checked by a person**, as the paper's was. The tile images can be regenerated from the crops.
- **Recurrence:** for every spot, the share of the other 21 dates on which a bright spot sits at the same place (within 1 px, clear-sky observations only). Fixed objects (piles, markers, marina berths, structures) recur; boats in the open lagoon do not:

  | Visual label | Median recurrence |
  |---|---|
  | moving boat | 11% |
  | not a boat | 54% |
  | standing boat (visual) | 92%, mostly berths and structures |
  | can't tell | 34%, with quartiles at 6% and 94% |

  Recurrence also corrected a visual guess: rows of small spots in the southern lagoon, first taken for channel markers, recur on only 7% of dates, so they are transient objects (most likely boats).
- **Reference label:**
  - **moving** if the visual label is moving;
  - **standing** if the spot is compact, not visibly moving and recurs on 20% of dates or fewer;
  - **fixed** if it recurs on 50% or more;
  - **unsure** in between (ignored in scoring);
  - **not a boat** otherwise.

  Result: **100 moving and 85 standing boats**, 83 fixed objects, 564 non-boats and 20 unsure.

The paper's WRI is about boats stopping in the open lagoon for recreation, so boats tied up at a permanent berth count as fixed here. Change the thresholds in `data/reference/reference_labels.csv` to count them as boats.

## Scores

A detection within 2 px (20 m) of a reference boat is a hit. Detections on unsure spots are ignored; any other detection is a false alarm. The improved detector is scored **leave-one-area-out**: each area is scored by models trained only on the other four, so no area is scored by a model that has seen it.

| | Precision | Recall | F1 | Moving/standing agreement, labelled boats | Left unclassified | Boats found and correctly labelled |
|---|---|---|---|---|---|---|
| Paper rule (threshold, generic limits, wake rule) | 0.34 (0.30-0.39) | 0.86 (0.81-0.91) | 0.49 | 0.74 | 33% | 80 of 185 (43%) |
| Improved, single date | 0.85 (0.79-0.89) | 0.83 (0.77-0.87) | 0.84 | 0.79 | 0% | 121 of 185 (65%) |
| **Improved, with recurrence** (default in `run_study.py`) | **0.82 (0.76-0.87)** | **0.90 (0.85-0.94)** | **0.86** | **0.81** | 0% | **135 of 185 (73%)** |

95% Wilson intervals in brackets. `data/reference/scores.csv` holds the full table.

F1 by area (improved with recurrence / paper rule):

| Area | Improved | Paper rule | False alarms, improved / paper |
|---|---|---|---|
| Venice, summer | 0.94 | 0.70 | 3 / 32 |
| Venice, winter | 0.96 | 0.50 | 0 / 26 |
| Southern lagoon | 0.95 | 0.75 | 7 / 39 |
| Northern lagoon, Burano | 0.70 | 0.57 | 3 / 30 |
| Northern shallows | 0.55 | 0.09 | 23 / 177 |

**What improved.**
- **False alarms:** two-thirds of the paper rule's detections were shorelines, quays, structures, turbid or textured water; about 1 in 6 are now, and about 1 in 13 outside the shallows. The improvement comes from contrast against the local water and its local noise (instead of fixed colour limits), shape, distance to land and recurrence across dates.
- **Labels:** every boat now gets a moving/standing label, and four in five agree with the reference. The paper rule leaves a third unclassified.

**What improved less.** Moving vs standing agreement rises only from about three in four to four in five. At 10 m, a slow boat's short wake and a small boat with no wake are often indistinguishable, and the reference labels share that uncertainty. The band-to-band shift helps for fast boats: B04 is recorded 1.005 s after B02 (Heiselberg, *Sensors* 19(13), 2873, 2019, https://doi.org/10.3390/s19132873), so a boat at 18 km/h moves only half a pixel between them. It cannot see slow ones.

## Shallow water with the bottom showing

The first full run over the 22 dates, with a detector trained on the first four areas, found 1,300-2,300 standing boats on six dates against 100-600 on the others. On those dates the shallows of the northern lagoon are textured, with the bottom or uncovered flats showing in patches. Every bump on them passed as a standing boat, and recurrence did not help, because the texture changes from date to date. None of the first four reference areas had this kind of water, so the leave-one-area-out scores could not reveal it.

Three changes followed:

1. **Local noise:** contrast is measured against the noise of the water within about 350 m, or the scene-wide noise where that is larger. Smooth water scores as before; textured water needs a much stronger peak. A test (`test_textured_water_is_not_full_of_boats`) keeps it that way: on synthetic textured water the old rule gives 409 candidates and the new one at most a handful.
2. **Water-texture features:** the local noise ratio and the background brightness in red and near-infrared, which rises where the bottom shows.
3. **A fifth reference area** of exactly this water (`north_shallows`), which the shipped model is trained on.

Scored without it (leave-one-area-out), the improved detector still makes 23 false alarms in that area, against 177 for the paper rule: the case is reduced, not solved. **Treat standing-boat counts on shallow, bottom-visible water with caution, and check a sample by eye.**

## Against the authors' annotations

For the paper, the authors outlined boats by hand on three dates: 28 July, 14 September and 21 September 2024, 219 outlines around Venice and the Lido inlet. 198 of them are inside the lagoon (the others are at sea off the Lido, outside the study area). A boat counts as found when a detection falls on its outline or within 10 m of it. The improved detector is scored with models trained without the reference area that overlaps these outlines, so it has seen none of them.

| | 28 Jul 2024 | 14 Sep 2024 (haze) | 21 Sep 2024 | All |
|---|---|---|---|---|
| Boats outlined, inside the lagoon | 85 | 39 | 74 | 198 |
| **Improved detector** | 59 (69%) | 30 (77%) | 71 (96%) | **160 (81%)** |
| Paper rule, limits learned from the authors' outlines on the other two dates | 49 (58%) | 5 (13%) | 72 (97%) | 126 (64%) |
| Paper rule, generic limits | 53 (62%) | 5 (13%) | 71 (96%) | 129 (65%) |

- **Precision is not measured here.** The outlines are not a census: in the box around the outlines, both methods detect three to eleven times as many objects as were outlined (on 28 July, 270-410 detections for 85 outlined boats), and how many of those are unoutlined boats was not checked. The improved detector makes fewer detections than the paper rule (590 against 870-910) while finding more of the outlined boats.
- **14 September** is hazy. The scene classification marks every outlined boat as medium-probability cloud or thin cirrus, yet the authors could see them. This is why the cloud mask removes only thick cloud and shadow. The paper rule's fixed colour limits fail in the haze; the improved detector, which measures contrast against the local noise, does not.
- **What the improved detector misses on 28 July** (26 boats):
  - a tight raft of about a dozen boats in the southern lagoon near Poveglia, where packed hulls merge into one bright patch;
  - boats moored in the Punta Sabbioni marina and at the end of the Lido breakwater. This repository treats boats at permanent berths as fixed objects; the authors counted them as boats;
  - five boats on pixels the water mask leaves out.
- **Most misses happen before classification.** Of the 85 boats outlined on 28 July, 18 never become candidates (too faint, or merged with a neighbour); the classifier accepts nearly all that do. Lowering the candidate threshold could not be checked for false alarms with the labels available, so it stays at 4.
- **The outlines are kept out of training.** Adding the outlined boats to the boat/not training data raised recall on the reference set (0.90 to 0.97, F1 0.86 to 0.88) but not on the outlines themselves (81%), and over the full scenes it accepted many more faint spots next to land and in haze (14 September 2024: 1,438 detections instead of 139). The outlines can only add boats, not non-boats, since they are not a census, so they shift the model towards accepting borderline spots. Kept out of training, they remain an independent check that the model has never seen.
- **Limits learned from the outlines** do not beat generic ones on these dates.
- **The paper's U-Net, retrained on the outlines.** The ResNet-34 U-Net was trained with the paper's set-up on 256 x 256 patches from two dates and tested on 28 July 2024:
  - **With the paper's settings** (plain cross-entropy, learning rate 1e-4, 50 epochs), it had not converged after 50 epochs and predicted no boat pixels on the held-out patches. Used to confirm the threshold candidates (limits learned from the other two dates), it lowered recall on the outlines from 58% to 35%.
  - **Adjusted settings** gave the boat pixels 10 times the weight in the loss and used a learning rate of 1e-3, as in the authors' development scripts, for up to 100 epochs. It converged, but on the held-out date its predictions reach 20-23 of the 85 outlined boats, and confirming candidates with it found 13 of 85.

  Three dates hold about 1,800 outlined boat pixels, too few for a 24-million-parameter network to generalise to a new date. `scripts/train_unet.py` reproduces the set-up (`--pos-weight`, `--lr`) for anyone with more annotations. The paper's U-Net, trained on the same outlines, is the step that should lift the paper rule; its weights are not part of this repository.

## Limits of this assessment

- **Small sample:** 185 boats in five areas and five dates. The intervals above are wide, and other seasons, wind conditions or parts of the lagoon may score differently, as the shallow-water case showed.
- **Reference-set labels by eye, from the same images:** the authors' outlines check whether boats are found, but not the reference set's moving/standing and fixed labels. A person checking a sample of those (`reference_labels.csv`) would make it stronger, and a field or high-resolution check stronger still.
- **Recurrence cannot separate boats from changing texture:** a standing boat and a bump in textured water are both transient. In `north_shallows` some spots labelled standing by the rule may be texture.
- **Recall is relative to the candidate list:** a boat too faint to make a 4-sigma peak is in neither the reference nor the detections. Sub-pixel boats in turbid water are the most likely to be missed.
- **The paper's U-Net is not part of the scores.** Retrained here on the authors' outlines (below), it does not generalise to a date it has not seen, so the paper's pipeline is scored with its threshold stage and wake rule.

## Reproduce

```bash
python scripts/evaluate_reference.py              # scores from the packaged feature table
python scripts/evaluate_reference.py --rebuild    # recompute features from the crops first
```
