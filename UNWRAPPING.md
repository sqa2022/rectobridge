# Follow a sheet from the flat view back to the scan

[Build the reading room](UNROLL_REPLAY.md) · [Data credits](NOTICE.md#whole-scans-and-the-reading-room) · [Surface scores](results/unroll-variants.csv) · [Fibre scores](results/unroll-fibres.csv)

Open **Fibres**, pick a long view and drag the divider between the native CT texture and Reader V5. Each marker A, B or C selects a 129 × 129 pixel XY section. The four panels put the raw scan beside the independent strip, VOLUTA and the selected refinement at precisely the same height. The eight views have 24 such comparisons. Clicking a point pins its approximate XYZ. Use the edition selector to keep the location while changing the surface.

There are two ways into the scan. Starting with **M7 alone** produces new ordered strips. Starting with **VOLUTA v1.1** preserves an existing 118-turn layout and moves its vertices by at most three native voxels. Both routes follow some of the same papyrus. Their areas overlap.

## What grew from M7 alone?

The [tracer](full_scan.py) estimates the centre from the occupied mask, projects overlapping polar sectors and clips each back to its own angular interval. We [join their rims](meridians.py), [assign winding offsets](sweep_order.py) and [flatten the charts](atlas_uv.py). A second export [orders samples](spiral_scan.py) on a common grid, drops ambiguous or unsupported continuations and splits the survivors into bounded panels.

| Scan | M7 pitch in native voxels | Flat charts | Chart sum, cm² | Ordered panels | Panel sum, cm² | Largest panel, cm² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc0139, coarse comparison | 4 | 13,579 | 5,037 | 6,275 | 4,457 | 44.67 |
| PHerc0139 | 2 | 12,717 | 7,016 | 5,477 | 6,025 | 203.52 |
| PHerc0175A | 4 | 14,086 | 5,369 | 6,053 | 4,268 | 62.74 |
| PHerc0175B | 4 | 19,638 | 4,216 | 11,635 | 3,406 | 6.49 |

The last three rows cover three scan volumes from two catalogue entries. A and B are parts of PHerc0175. Their 23,165 ordered panels sum to 13,699.67 cm². These are areas of reconstructed triangles. Gaps, duplicate layers and offsets can affect how much distinct recto they represent. PHerc0175B remains especially fragmented.

On PHerc0139 the finer sweep raises [three-voxel coverage](results/unroll-sweep.csv) of the 4,189,499 t2 vertices from 1,887,183 to 2,656,177 before filtering and from 1,755,366 to 2,383,651 after filtering. The loss of 272,526 hits in the fine pass measures the cost of rejecting uncertain joins. The [native survey](HELIX.md) still covers more of the registered region. Its two large strips are the source of the detailed CT views.

**Controls.** We split charts at an interior meridian, reverse candidate order and check the recovered partner. Across the last three rows 78,747 of 78,748 proposed matches recover the known partner, with 87,681 possible. Real cuts between distinct pieces lack this known answer. All charts have a flat map. On 50 of 46,441 the constrained fit fell back to a monotone grid from median spacing. [Scan table](results/unroll-scans.csv) includes the minimum monotonicity margin and a separate triangle distortion check on the largest 12 charts per run.

## What changed on the 118 existing turns?

Two settings address different jobs. **Surface fit** follows the local M7 profile. **Continuity** keeps the slowly varying correction and restores some local curvature. Both preserve the VOLUTA UV addresses, original ink projection, holes and quality marks. The new review layer identifies edges with weak M7 support. Both exports round-trip through TIFXYZ at all 52,798,806 valid vertices. Neither introduced a reversed triangle on the tested diagonal. Two degenerate triangles were already present.

| Geometry | Within 3 voxels, all t2 | W038–059 | Quarter turn, Z 5320–7980 | Quarter turn, Z 8000–11000 |
| --- | ---: | ---: | ---: | ---: |
| VOLUTA v1.1, local rerun | 78.45% | 78.29% | 53.80% | 50.85% |
| Coarse profile | 80.33% | 80.12% | 53.16% | 50.49% |
| Surface fit | **80.50%** | **80.26%** | 52.79% | 50.28% |
| Continuity | 79.50% | 79.44% | **54.07%** | **51.49%** |

The [calibration](profile_fit.py) fits 429,479 local displacements against W023–035 using a robust linear fit to 13 profile samples, their contrasts and normal directions. W036–037 form a buffer. W038–059 did not supply targets. Earlier development inspected these surfaces, so this is a within-scroll comparison. We measure distance to the nearest triangle, which can belong to another sheet. [Counts by winding](results/unroll-points.csv) retain both gains and losses. Surface fit improves all 37 windings. Continuity improves 35, losing on W048 and W049. Its 126,951 new hits and 82,957 losses give a net 43,994.

For Continuity a Gaussian of width 2.5 grid steps smooths valid offsets. A second filter at one step estimates normal curvature from the original points. We subtract 0.35 of that residual after attenuating strong bends. A face guard restores vertices if the projected triangle area would drop below a quarter of its original value. The [four controls](results/unroll-variants.csv) are curvature smoothing alone (bend), displacement smoothing alone (smooth), the attenuated reverse step (crisp) and their chosen combination (hybrid). We compared settings in both fibre windows before scoring the full height.

### Does a long fibre stay on one sheet?

We registered all versions into the hand-tracing scan with the [published transformation](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json) and ran the same [external scorer](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair/blob/3842f827aa9f30bc022fc6a98f9697b3b5e254e0/spiralrepair/score.py) on each. It samples every 32 fibre voxels and counts how often inferred winding stays within a quarter turn of the fibre median, accounting for crossings of the angular cut. The denominator includes uncovered samples. A second criterion checks physical distance to that sheet. The two tests can move in opposite directions.

| Sample set | Fibres | Samples | Within ¼ turn, original → Continuity | Within 42 µm | Covered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full height | 880 | 799,648 | 48.34% → 48.72% | 59.04% → 58.87% | 82.30% → 81.77% |
| Excluding fibres from either comparison window | 402 | 264,636 | 51.17% → 51.44% | 61.94% → 61.52% | 83.39% → 82.75% |

Continuity gains 3,080 quarter-turn samples. Of the 880 fibres, 521 improve, 320 worsen and 39 tie. It loses 1,364 samples within 42 µm. The second row reuses the full-height scoring pass with the same cut, removing names seen in either window. The rows overlap. The [raw counts](results/unroll-fibres.csv) include the other tolerances. The original's local 53.80% differs slightly from [its published 54.2%](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac). All comparisons here use matched local runs.

### How much area survives review?

| Edition | Complete faces | All four corners clear in source | All four clear in both layers |
| --- | ---: | ---: | ---: |
| [Surface fit](results/unroll-area.csv) | 11,868.66 cm² | 8,624.77 cm² | 6,597.60 cm² |
| [Continuity](results/unroll-hybrid.csv) | 11,913.50 cm² | 8,658.82 cm² | 6,536.72 cm² |

We sum two triangles per complete cell on the same diagonal throughout. Passing the masks does not establish readability or correct winding identity. [Surface fit counts](results/unroll-surfaces.csv) include the original VOLUTA measurement, 11,879.50 cm² under this convention. Its area supplies the starting geometry.

At 28 previously reported jumps or shortcuts, a 24-voxel neighbourhood intersects an original alert in 24 cases and either alert in 27. The union also reaches 10,470 of 15,922 same-height control samples on Continuity. Those samples have unknown status. This is a broad review aid. [Continuity](results/unroll-hybrid-audit.csv) · [Surface fit](results/unroll-audit.csv)

## Five crossings

Under **CT sections**, switch between source, refinement, independent strip and local corrections. Step through 13 XY planes at each of five difficult W045–047 sites. For each pair we use only the two outer CT planes to find smooth transversal corrections, interpolate their displacements through the interval, and constrain motion toward the neighbouring trace. The 11 interior planes per site supply the check. This leaves 55 interior sections. Neighbouring planes are correlated.

At a fixed threshold of 70, the original VOLUTA traces have 3,286 dark samples among 14,166 paired interior positions. Anchoring reduces that to 1,037 (23.20% → 7.32%). All five sites improve. On the independent strips the same procedure gives 3,899 → 537 of 12,000. Brightness measures agreement with material. It cannot by itself identify which layer a trace follows. These local exports remain separate from the 118-turn scores. [Paired samples](results/unroll-hybrid-paired.csv) · [Unanchored line lengths](results/unroll-hybrid-sites.csv) · [Surface fit pairs](results/unroll-anchors.csv) · [Surface fit lengths](results/unroll-crossings.csv)

## Reading the textures

The inverse flat map samples 21 native CT layers per valid pixel. A pixel needs support from the cached blocks at every sampling depth. The viewer shows the centre layer, a new Reader V5 prediction, the existing Studio projection and the absolute radial discrepancy on common rays. The eight windows contain 11,760,818 valid pixel observations, including two long views of 3,968 × 832 and 1,184 × 3,120 pixels. The windows can overlap.

[Surface fit](results/unroll-windows.csv) reduces the median absolute radial gap to the independent strips in all eight windows. [Continuity](results/unroll-hybrid-windows.csv) does so in one. Choose Surface fit to compare local registration and Continuity to follow long fibres. The strips and the fit both draw on M7. The ink images are predictions, with no new text reading claimed.
