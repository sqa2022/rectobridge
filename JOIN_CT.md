# Following 274 seams through the CT

[Join assembly](JOIN_STACK.md) · [Sampling plan](JOIN_CT_PROTOCOL.md) · [Per seam](results/join-ct-seams.csv) · [Per scan](results/join-ct-scans.csv) · [Build the viewer](#replay)

Across four scans, we sampled **12,657 bridges on 274 seams**. The CT score compares changes in intensity along each bridge with changes across the paper. A high score flags a possible crossing between layers.

The score separated candidate maps more clearly than nearby landing points on the same map. It flagged **901 of 944** distance-based pairs out of order and **52 of 297** in order. Where Join and the nearest point on the same map disagreed, Join had the lower angle in **751 of 1,443** measurable comparisons (52.0%).

![Warning rates for the map-order and controlled displacement tests](results/join-ct-warnings.svg)

## Follow a face

The [offline viewer](join_reader.html) opens with a surface, the matching XY projection and a section containing the crossing. Scroll through 25 depths with the slider or bracket keys. Disable the marks to follow fibres. Each seam has a long section along the upper-median bridge. A separate profile is available for every face. Select **Compare landings** for the same departure with two possible destinations. **Export selection** saves the source addresses and the centre in full-resolution scan coordinates.

| Scan | Seams | Scored / total faces | Warnings | Long sections, mm | Before / bridge / after, degrees |
|---|---:|---:|---:|---:|---:|
| PHerc0139 | 78 | 3,280 / 3,287 | 313 | 746.63 | 19.59 / 20.49 / 20.04 |
| PHerc1451 | 61 | 3,760 / 3,761 | 704 | 571.23 | 23.83 / 24.63 / 24.40 |
| PHerc0332 | 57 | 2,725 / 2,726 | 477 | 536.99 | 23.76 / 23.57 / 23.68 |
| PHercParis4 | 78 | 2,883 / 2,883 | 539 | 746.47 | 23.77 / 23.95 / 22.38 |
| **Total** | **274** | **12,648 / 12,657** | **2,033** | **2,601.31** | |

The last column gives the median across seams of each seam’s median angle on complete triplets. Subtracting the mean of the two flanks from the bridge angle gives median excesses of +0.23°, +0.26°, +0.23° and +0.39° in table order. The other 44 seams are on PHerc0842, whose [registration uses a separate reconstruction](https://github.com/AndreasHad04/voluta-pherc0842/tree/5398226ae8f5d75e7972330d6c18d78313467b4c) with no matching public array identified.

**[Long sections](results/join-ct-rows.csv).** Each section follows the same row for up to 32 cells on each side of the bridge, ending at the first gap. The median length including both original flanks was 9.90 mm and the minimum was 2.56 mm. All 274 centre lines had nonzero CT samples throughout. Nine faces lacked support for the wider angle measurement.

**Survey fields.** Each seam has a 5 × 5-cell view. A [fixed sample](JOIN_CT_PROTOCOL.md#visual-review) of 32 seams per scan also has 13 × 11-cell views. Black cells mark gaps. The XY view projects both endpoints onto the plane through the bridge centre. The perpendicular view contains both edge midpoints.

**Paired views.** We took the first eight seams per scan where the two methods disagree, using the same sampling order. The viewer compares the upper median disputed face with the nearest eligible landing on the same map. Both 33 × 33-cell fields share the XY plane and contrast. The [hidden-interval test](JOIN_STACK.md#predicting-a-hidden-interval) measures placement against known coordinates.

## What the angle measures

The [angle](join_angle.py) compares CT intensity differences along the bridge and along the original cell normal. A fold or a change in texture can raise the angle even on a continuous surface. The [sampling protocol](JOIN_CT_PROTOCOL.md#ct-score-and-calibration) defines the offsets, exclusions and thresholds.

The [masked volumes](join_scan.py) use level 0 on PHerc0139 (9.362 µm) and level 2 on the other scans (9.596 or 9.600 µm).

**[Transfer between scans](results/join-ct-shifts.csv).** For each scan we fitted the threshold on original incoming cells and ±100 µm displacements from the other three scans. The four cutoffs were 31°, 30.5°, 30° and 30.5° in table order. Warning rates average both directions over complete offset series, weighting seams equally within each scan and scans equally.

| End moved along the normal | 0 µm | 25 µm | 50 µm | 100 µm | 150 µm |
|---|---:|---:|---:|---:|---:|
| Original incoming cell | 16.3% | 21.1% | 39.8% | 93.0% | 99.8% |
| Join bridge | 17.5% | 23.8% | 46.0% | 84.8% | 97.6% |

Moving a bridge endpoint by 100 µm raised the warning rate from 17.5% to 84.8%. The 16.3% rate on unmodified incoming cells gives a reference for interpreting these flags.

**[Map order](results/join-ct-order.csv).** Each of the 1,241 pairs that passed the distance and row-span rules contributed one path. We scored it before checking turn order. The ROC AUC for distinguishing out-of-order pairs from consecutive pairs ranged from 0.968 to 0.976 across scans.

**[Marked faults](results/join-ct-landmarks.csv).** We compared jumps and short-cut folds marked by the VOLUTA author on PHerc0139, PHerc1451 and PHerc0332 with nearby patches on the same turn. The marked site scored higher for **36 of 63 jumps** (6 of 14 on PHerc0139) and **26 of 35 folds**. In total, 63 of 80 jumps and 35 of 38 folds had enough paired readings. Paris 4 reports [whole strips](https://github.com/AndreasHad04/voluta-paris4/tree/e253afbde5f20b1b3d7671ce8dfc0b8a8daa9324/compare). [Landmark sampling](JOIN_CT_PROTOCOL.md#marked-faults)

## Seams after CT screening

[Strip inventory](results/join-ct-screen.csv) · [PHerc0139 cross-check](results/join-ct-support.csv)

Removing 2,033 flagged faces and nine unscored faces left six seams below the minimum support, excluding 31 more faces. The remaining **10,584 bridges** connect **296 maps along 268 seams** in 28 strips. The longest strip spans 55 maps, down from 60.

The connecting quads cover 2.758 cm² before screening and 2.325 cm² after screening, measured by splitting each quad along its first diagonal. The inventory lists the area of the existing, sometimes overlapping, source maps separately.

On PHerc0139, M7 marked paper at 1,219 of 1,722 covered centres below the cutoff and 102 of 168 at or above it. A single t2 chart supported the centre and all four corners on 704 of 2,967 bridges below the cutoff and 57 of 313 at or above it. Both checks use the available coverage of the same scan.

## Replay

Use the [Join setup](JOIN_STACK.md#reproduce) and the [source releases](NOTICE.md#turn-refinement-and-scan-atlas). Set `MAPS` to the parent of the native turn directories for the current scan. Run the first block once per scan, using PHerc0139, PHerc1451, PHerc0332 and PHercParis4 in turn. The CT cache is separate from the raw level-0 caches of other tools. Budget about 20 GiB for four scans, in addition to the original maps. Each download checks its new block budget. Omit `--download` for offline replay.

~~~sh
mkdir -p study
s=PHerc0139
python join_sites.py "$s" "$MAPS" "rolls/$s" "study/$s.npz"
python join_angle.py "study/$s.npz" ct-cache "study/$s-scores.npy" --download
python join_section.py "study/$s.npz" "$MAPS" ct-cache inspect-ct/s --download
python join_trace.py "study/$s.npz" "$MAPS" ct-cache inspect-ct/s --download
python join_wide.py "study/$s.npz" "$MAPS" ct-cache inspect-ct/wide --download
~~~

For the three landmark scans set `LABELS` to the corresponding `by_lot.csv` and run the optional diagnostic before creating the tables.

~~~sh
python join_marks.py "$s" "$MAPS" "$LABELS" ct-cache "study/$s-marks.csv" --download
~~~

After all four scans, set the four map paths below to their native chart folders. For the optional M7/t2 comparison add `--probes probed/rolls.js` from the [Join evidence run](JOIN_STACK.md#reproduce) to the screening command.

~~~sh
python join_report.py study tables --sections inspect-ct/s
python join_chart.py tables
python join_reader.py study ct-cache inspect-ct
python join_screen.py study rolls screened --maps PHerc0139 "$M139" --maps PHerc1451 "$M1451" --maps PHerc0332 "$M332" --maps PHercParis4 "$MP4"
python -m unittest test_join_ct
~~~

Open `inspect-ct/index.html` in a browser. To export and verify a screened mesh, pass its JSON and the original chart folder to `join_ply.py`. [Credits and data terms](NOTICE.md#turn-refinement-and-scan-atlas)
