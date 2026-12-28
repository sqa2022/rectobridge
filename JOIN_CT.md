# Following 274 seams through the CT

[Join assembly](JOIN_STACK.md) · [Sampling plan](JOIN_CT_PROTOCOL.md) · [Per seam](results/join-ct-seams.csv) · [Per scan](results/join-ct-scans.csv) · [Build the viewer](#replay)

**How often does a plausible connection leave the sheet?** We took every Join crossing on four scans and sampled the CT along the bridge and on both sides. We kept the geometry fixed. At the scale of a single face, the CT usually changes about as slowly along a bridge as it does along its neighbouring cells. A nearby edge on a different turn can behave very differently.

The test is strongest at separating *maps*. Of 944 distance-only candidates inconsistent with registered order, 901 raised a warning. Of 297 consistent with order, 52 also raised one. At the finer scale of two plausible landings on the **same** destination, Join had a lower score in 751 of 1,443 measurable disagreements (52.0%). On the author's hand-located jumps, the score was higher at the defect than in the comparison patch in only 36 of 63 usable pairs. Subtle sheet changes still need visual review.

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

For each seam we take the median within each column on complete triplets, then take the median over seams. On each face we also subtract the average of its two original flanks. The median of these seam-level excesses is +0.23°, +0.26°, +0.23° and +0.39° in table order. PHerc0842 has 44 more seams. Its [registration uses a separate reconstruction](https://github.com/AndreasHad04/voluta-pherc0842/tree/5398226ae8f5d75e7972330d6c18d78313467b4c) that we could not match to a public array.

**[Long sections](results/join-ct-rows.csv).** From the bridge centre we followed the middle of the same face row for up to 32 cells on either side. Each section ends at the first missing cell. The median is 9.90 mm, with a range starting at 2.56 mm. All 274 centre lines have nonzero CT samples along their measured extent. Nine face scores lack support in the wider measurement stencil. Length counts sampled paths, including the original charts. It says nothing about newly recovered area.

**Survey fields.** The 274 median-face fields include 128 larger fields selected by hash, 32 per scan. Sizes are 5 × 5 and 13 × 11 grid cells, respectively. Each uses 16 pixels per cell and 25 normal offsets, −12 to +12 voxels. The reader shows unconnected cells in black. A rectified row has 73 depths. In XY, endpoints are projected onto a plane at the bridge centre's Z. The perpendicular view contains both edge midpoints.

**Paired views.** For each scan take the first eight seams by the same hash among seams with any disagreement. Compare the upper-median disagreeing face against the closest eligible start on the same target map. The two 33 × 33-cell fields span about 5 mm per side before clipping. Both use the same contrast scale and XY plane. Two of the 32 departures coincide with survey centres. These are additional views of the same seams. The distance baseline selects a landing locally. It has no ordering or topology constraints. This comparison is separate from the [Winding Join hidden-interval test](JOIN_STACK.md#predicting-a-hidden-interval).

## What the angle measures

At 13 stations along each midline, [sample CT](join_angle.py) over three lateral offsets and nine depths. Compute the central difference one voxel to either side along the path, and again along the departure cell normal. Report atan2 of the two root-mean-square differences, in degrees. This is an intensity statistic. A strong change along the path can come from crossing a layer, a fold or changes in texture. A zero sample, degenerate direction or zero combined energy leaves the score blank.

Use the [masked public arrays](join_scan.py) in the map frame. PHerc0139 uses level 0 (9.362 µm). The other three use level 2 (9.596 or 9.600 µm). Rebuilding the 13,898 site records from the source maps and resampling reproduced the scores including missing values. An independent eight-corner interpolation check on 64 scored bridges per scan (NumPy default generator seeded with 261 per scan) differed by at most 0.0000011°.

**[Transfer between scans](results/join-ct-shifts.csv).** For each held-out scan, calibrate the warning on original incoming cells and ±100 µm endpoint displacements on the other three. The [protocol](JOIN_CT_PROTOCOL.md) defines the half-degree search, weighting and tie rule. The cutoffs are 31°, 30.5°, 30° and 30.5°. The table below averages both signs and gives equal weight to each seam within each scan, then to each scan. Keep complete offset series for each path type.

| End moved along the normal | 0 µm | 25 µm | 50 µm | 100 µm | 150 µm |
|---|---:|---:|---:|---:|---:|
| Original incoming cell | 16.3% | 21.1% | 39.8% | 93.0% | 99.8% |
| Join bridge | 17.5% | 23.8% | 46.0% | 84.8% | 97.6% |

Synthetic slips test sensitivity. The 16.3% baseline on original cells shows why counting warnings as errors would mislead.

**[Real proximity candidates](results/join-ct-order.csv).** Rebuild all 1,241 eligible distance-only pairs on these scans using the original eight-row and span requirements. Score one departure per pair without using turn order. The probability that an inconsistent pair scores higher than a consecutive one (ROC AUC) ranges from 0.968 to 0.976 across the four scans. This compares the score against map order. A map can have the right identity and still contain a jump.

**[Human landmarks](results/join-ct-landmarks.csv).** As a separate diagnostic, use every retained location in the author's `by_lot.csv` for PHerc0139, PHerc1451 and PHerc0332. These are faults in the original maps. In each turn use the nine nearest complete faces within five pitches. Compare with nine faces near a point 24 columns away, trying the opposite direction and then both row directions if necessary. Require the comparison faces to lie more than 12 pitches from every listed location on the turn. Take the 90th percentile of scores along both axes, requiring at least 12 of 18 readings. Of 80 jumps and 38 short-cut folds, 63 and 35 had paired support. The location scored higher in 36/63 and 26/35 respectively. Nearby comparison patches can have unlabelled faults. The PHerc0139 jump comparison was particularly weak (6/14). Paris 4 provides [strip verdicts](https://github.com/AndreasHad04/voluta-paris4/tree/e253afbde5f20b1b3d7671ce8dfc0b8a8daa9324/compare) with a different sampling unit.

## What happens if we remove every warning?

[Strip inventory](results/join-ct-screen.csv) · [PHerc0139 cross-check](results/join-ct-support.csv)

Remove 2,033 warned faces and nine missing scores, then reapply the original support requirement. Six seams lose support, removing 31 more faces. The remaining **10,584 bridges** connect **296 maps along 268 seams** in 28 strips. The longest goes from 60 to 55 maps. All 28 mesh files were re-read against the original charts, checking 84,786,959 vertices and 83,199,355 faces.

The geometric version contains 2.758 cm² of new connecting quads on the four scans. The screened version contains 2.325 cm². Areas split a quad along its first diagonal. The much larger source areas in the inventory count existing mapped surfaces, including potential overlap. Neither area establishes new text.

On PHerc0139 the M7 centre hit rate on covered sites was 1,219/1,722 below the cutoff versus 102/168 above or at it. A common t2 chart supported the centre and four corners on 704/2,967 versus 57/313. Both witnesses share the scan and have incomplete coverage. Keep the geometric recipes for comparison. The screened export is optional.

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

Open `inspect-ct/index.html` locally. To write and verify a screened mesh, pass its JSON to `join_ply.py` with the original scan's chart folder. Use fresh names for output files. The reader needs no network. Source volumes, registered images and full-resolution coordinates stay on the machine that builds it. [Credits and data terms](NOTICE.md#turn-refinement-and-scan-atlas).
