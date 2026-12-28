# Following fibres across the margins of a scroll

[Build and score](RIM_REPLAY.md) · [Turn support](results/rim-turns.csv) · [Fibre comparisons](results/rim-paired.csv) · [Scan atlas](results/atlas-scans.csv) · [Credits](NOTICE.md#turn-refinement-and-scan-atlas)

A small gap can leave a long hand-traced fibre without two surfaces to locate it. We extend the edge of an existing grid by up to two nodes and halve its pitch. On PHerc0139 this increases the share of fibre samples bracketed by surfaces from 82.30% to 85.77% while retaining every original triangle. Allowing the surface to bend improves winding consistency further, at a cost in distance to the reference maps.

## Choose a surface

* **Anchored** preserves the input triangles. Use it to extend a registration, measure distance or compare work done on the original grid. The midpoint of the NW–SE diagonal stays on that edge even when the four corners are not coplanar.
* **Rim** prioritises fibre continuity. On regular cells it restores some curvature along the local normal, with smaller corrections at abrupt bends. The two midpoint passes use cubic interpolation when there is enough support and the correction is below one eighth of the pitch.
* **Cubic** is the resolution control. It uses the same midpoint rule as Rim but leaves gaps and original nodes untouched.

Both extensions require agreement between at least two extrapolations from pairs of consecutive nodes. A second check rejects implausible edge lengths and inconsistent local face orientation. All proposals in a pass use the previous grid. This limits the reach of a bad prediction. The method inherits turn identities from the [five VOLUTA releases](NOTICE.md#turn-refinement-and-scan-atlas). It cannot correct a global winding slip.

## How much fibre stays on one winding?

We ran [Abd Elilah Tauil’s scorer](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair/tree/3842f827aa9f30bc022fc6a98f9697b3b5e254e0) unchanged on the main turns. Each column uses the same traced lengths, coordinate transform and reach. The scorer samples at 77 µm intervals. A sample counts if its estimated winding is within 0.25 of the fibre median. Samples with inadequate support remain in the denominator. The baseline omits the optional second layers.

| Trace set | Fibres | VOLUTA | Cubic | Anchored | Rim | Rim gain over VOLUTA, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0139 v21, 0–20,000 | 880 | 48.34% | 49.63% | 49.67% | 50.79% | +2.45 [2.26, 2.63] |
| PHerc0139 outside both development sets | 402 | 51.17% | 52.26% | 52.26% | 53.30% | +2.13 [1.73, 2.47] |
| PHerc1451 v21, published holdout | 85 | 41.39% | 43.44% | 42.89% | 45.13% | +3.74 [2.98, 4.48] |
| PHerc1451 v22, 1,800–14,970 | 757 | 45.30% | 46.72% | 46.39% | 48.34% | +3.04 [2.83, 3.25] |

The 139 development intervals are 5,320–7,980 and 8,000–11,000. The exclusion removes the **entire fibre** if it contributed to either development run. We fixed the geometry settings on 139 and used them unchanged on 1451. On the published 1451 list 73 fibres improve under Rim, 9 decline and 3 tie. The list matches 85 fibres in v21 and 83 in v22. These subsets overlap the broader tests.

Resampling at a finer pitch explains part of the improvement. Compared with Cubic, Rim gains 1.16 points [1.04, 1.27] on the full 139 evaluation and 1.62 [1.48, 1.76] on the broad 1451 evaluation. Anchored is close to Cubic on 139 and trails it by 0.33 points on 1451. Its advantage is preservation of the original geometry.

The scorer also uses a fixed 42 µm tolerance to check whether wider layer spacing makes the winding metric too forgiving.

| Trace set | VOLUTA | Cubic | Anchored | Rim |
|---|---:|---:|---:|---:|
| PHerc0139 v21 | 59.04% | 60.57% | 60.94% | 61.24% |
| PHerc1451 v21 holdout | 51.76% | 53.79% | 53.68% | 55.05% |
| PHerc1451 v22 | 53.87% | 55.50% | 55.43% | 56.68% |

The intervals resample paired fibres 10,000 times and recompute the length-weighted change. [Rim](results/rim-paired.csv) and [Anchored](results/rim-anchor.csv) give exact counts, intervals and a separate two-sided paired t-test on per-fibre rates, with each fibre weighted equally. These are raw p-values. Nearby traces can share damage or an annotation history. The intervals describe these sets of traces, not variability between scrolls.

## Does the original surface move?

The [PHerc0139 t2 comparison](results/rim-anchored-t2.csv) measures the nearest surface at 4,189,499 points on W023–059. Within three voxels, Anchored adds 21,633 hits and loses zero. Its hit rate rises from 78.45% to 78.97%. The same check at one, two and six voxels loses zero hits. At the three-voxel threshold 3,771 retained points change their nearest turn, including 112 changes larger than one turn. A closer surface can still belong to the wrong sheet.

[Rim](results/rim-t2.csv) reaches 77.26% at three voxels. It trades some local agreement for fibre continuity. [The full face audit](results/rim-faces.csv) reads the exported Anchored coordinates back from disk and checks 360,738,916 original triangles across 500 turns. Every original vertex, edge midpoint and interior diagonal matched float32 subdivision.

## Which predictions are reliable?

Five releases contain 500 main turns and 185,446,604 supported input nodes. The first pass supplies 2,654,015 candidate positions and the second 1,994,580 more on the original lattice. Subdivision brings the total to 751,500,352 nodes per edition. Interpolating more nodes does not add independent observations.

We hid 6 × 8 rectangles every 64 nodes, keeping only sites with a complete two-node collar and source mark 1 throughout. This produced 11,298 cuts on 479 turns. Of 542,304 hidden nodes, Rim returned 449,777. Of those, 383,060 lay within 42 µm of their original coordinates. The two-pass limit leaves the centre of a six-row gap open.

| Scroll | Turns | Hidden nodes | Returned | Within 42 µm | Median error of returned nodes |
|---|---:|---:|---:|---:|---:|
| PHerc0139 | 118 | 180,480 | 149,888 | 127,397 | 16.8 µm |
| PHerc1451 | 82 | 54,672 | 45,186 | 35,083 | 21.8 µm |
| PHerc0332 | 62 | 20,112 | 16,584 | 12,538 | 22.8 µm |
| PHerc0842 | 105 | 33,696 | 27,852 | 23,920 | 16.4 µm |
| Paris 4 | 133 | 253,344 | 210,267 | 184,122 | 15.1 µm |

[Separate pass errors](results/rim-cuts.csv) show a substantial cost at the outer edge. On 1451 the median grows from 16.6 to 36.8 µm. The experiment measures agreement with withheld input coordinates. Real tears and unsupported margins can be harder. Only 139 and 1451 have the external fibre comparison here.

`growth.tif` records the insertion pass at original resolution. The separate [support maps](rim_support.py) combine flags by bitwise OR over parent corners. Zero means missing. Bits 1, 2, 4 and 8 mean source paper, hole, stretch and winding doubt. Bits 16 and 32 flag first and second pass extrapolation. Bit 64 covers published numbering concerns on Paris 4 and PHerc0332. Bit 128 indicates a valid source node with no mark. These describe geometric support, not the entire numerical interpolation stencil.

## Trace directly from M7

The [scan path](RIM_REPLAY.md#scan-path) uses no VOLUTA turns. It traces M7 predictions over the full extent of 11 scans covering 10 catalogue numbers. PHerc0175A and B share a number. The first three scans use 1,536 rays and step 8. The eight additional scans use 768 rays and step 16. All 18,573 input blocks match the pinned inventories.

The tracer links 126,376 charts. The constrained flattening succeeds on 126,326 and the remaining 50 use integrated median pitch. Ordering and filtering yield 66,986 panels totalling 25,849 cm² by mesh area. [Coverage varies substantially](results/atlas-scans.csv). PHerc0490B has just 50 cm² of ordered panels. Panel areas can overlap and the result remains fragmented.

The offline atlas shows 528 cross-sections with 13,176,789 selectable sites. Each section point resolves to a chart, local grid address and native coordinates. The right panel displays one fixed 448 × 448 field from each scan. A geometry-only rule picks a well supported location from the 12 largest linked charts before loading CT. A total of 341 native blocks yield 2,166,270 complete profiles, each 21 voxels deep. One missing block on PHerc0358 stays masked. Reader V5 processes the original profiles. Predictions cover the sampled fields only.

**Depth check.** Divide the field into 16 × 16 checkerboard tiles. Estimate depth from the opposite colour only, smoothing contrast-weighted peak offsets over neighbouring profiles and penalising displacement quadratically. Evaluate the central 6 × 6 pixels of each tile. Across 304,650 complete test pixels, intensities below 70 fall from 27,007 to 11,092. Mean intensity increases in every [field](results/atlas-profiles.csv). This measures alignment with bright material. Neither brightness nor a Reader V5 score establishes the presence of writing.
