# Follow a winding across a seam

The [local correction](JOIN_STACK.md#predicting-a-hidden-interval) revisits the same 279 eligible pairs with a second fit to the visible shoulders. The window and placement results below document the earlier method.

[Pair measurements](results/flanks.csv) · [All window requests](results/joined-windows.csv) · [Data and software credits](NOTICE.md#winding-comparisons)

Two neighbouring windings share a strip of papyrus. An **interval test** hides some of the known correspondences and asks where the other grid should land. An **export test** asks for an actual connected piece across the seam, with all available geometry. The two procedures answer different questions.

## Join one pair

Install the requirements and put the root of a separate [Winding Join checkout](https://github.com/phantom755/winding-join/tree/d208c7cd668093dc4c8eb13bebce879b6faca512) on `PYTHONPATH`. The comparison uses commit `d208c7cd668093dc4c8eb13bebce879b6faca512`. Winding Join provides the grid loader, correspondences, seam search and cleanup. Get the winding archives from [Sheetwalk scrolls-1.1.0](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0). Keep local geometry with its source terms.

For example, with the two original PHerc0211 folders extracted, request row 270 of the inner winding. Supply a fresh output path.

```sh
python join_window.py 0211 PHerc0211/windings/w018 PHerc0211/windings/w017 270 crossing
```

The result has 25,669 nodes. Open `crossing/mesh` as TIFXYZ. In `source.npz`, owner 1 means the outer winding, 2 means the inner and 0 marks missing data. The `rc` array maps back to original zero-based TIFF rows and columns. For fractional coordinates use bilinear interpolation. The cut is stored in the display frame. `source.json` records the inputs and pitch. The three releases use increasing rows and reversed columns.

## Export results

For each eligible pair take the nearest 25th, 50th and 75th percentiles of its distinct matched rows. Check the exact requested rows against the published list. Keep the same centre, dimensions (42 × 18 mm) and source order. The two baseline columns use the upstream [0.2.0 comparison](https://github.com/phantom755/winding-join/blob/d208c7cd668093dc4c8eb13bebce879b6faca512/UPDATES.md) and its [per-pair flags](https://github.com/phantom755/winding-join/blob/d208c7cd668093dc4c8eb13bebce879b6faca512/examples/placement.csv).

| PHerc | Requests | Classic | Quadratic | Here | Gained / lost vs quadratic | Reconstructed nodes |
|---|---:|---:|---:|---:|---:|---:|
| 0211 | 225 | 187 | 196 | 208 | 13 / 1 | 4,893,652 |
| 0139 | 306 | 278 | 279 | 284 | 6 / 1 | 6,837,824 |
| 1447 | 306 | 269 | 275 | 287 | 12 / 0 | 7,567,759 |
| All | 837 | 734 | 750 | **779** | **31 / 2** | **19,299,235** |

At least one window succeeds on 274 of 279 pairs, versus 271 for quadratic. The two losses are the middle requests for PHerc0139 w020–w019 and PHerc0211 w037–w036. One fails the proximity check and the other the minimum fraction of crossing rows. Totals include overlapping windows. All accepted outputs passed disk round trips. The largest discrepancy between saved positions and separately interpolated source positions was zero at float32 precision. This checks provenance. A nearby wrong turn can still agree geometrically.

[Alignment](window_align.py) estimates a rigid rotation, deposits measured displacements onto the output lattice and smooths them with their observation counts. It projects the residual along the local tangent plane. A second pass on rejected windows uses a wider rigid estimate, shorter reach for the deformation and two local corrections normalised by the available support. That rescued four windows after we studied the first 775 successes.

Reject reversed or excessively stretched maps. Use Winding Join's classic path search, then require agreement at **both ends** of every surviving cross-source edge. Require separation below 0.32 steps, normal separation below 0.10 steps along either normal and normal cosine above 0.91. Remove bad edges and folded cells. The retained component needs a crossing within 1 mm of centre, at least 25% of rows crossing, and at least 10% of window area in nodes from each side. Across 94,943 cross-source edges the maximum endpoint separation was 0.31905 steps or less.

## Placement over hidden intervals

[Fit](flanks.py) a cubic displacement in row and column to visible anchors within 15 mm of each missing interval's centre. Give more weight to the closest rows, reduce the influence of wide rows, balance the sides and downweight large residuals twice. The map predicts a left position given a right position. Only use it between supported flanks.

Replay the classic results on all 339 adjacent pairs and check match counts, evaluation counts, eligibility and baseline percentiles. Hide every fourth group of approximately 8 mm in four passes. Score exactly the same held-out correspondences as classic. Compare with **published** quadratic scores. The [checker](flank_check.py) runs classic and the new fit locally. The 60 ineligible pairs stay in the file.

| PHerc | Eligible | Scored anchors | Classic median (mm) | Quadratic median (mm) | Here (mm) | Lower than quadratic |
|---|---:|---:|---:|---:|---:|---:|
| 0211 | 75 | 1,289,837 | 0.25808 | 0.14316 | 0.09672 | 75 |
| 0139 | 102 | 708,146 | 0.06889 | 0.04258 | 0.03334 | 96 |
| 1447 | 102 | 1,102,796 | 0.19001 | 0.10851 | 0.07486 | 97 |
| All | 279 | 3,100,779 | 0.17482 | 0.09971 | **0.07033** | **268** |

Take the median error within each pair, then the median across pairs. The median pair P90 falls from 0.65659 to 0.48166 mm (244 wins) and P99 from 3.11069 to 1.98176 mm (193 wins). Across all anchors the count over 3 mm falls from 89,042 to 32,733.

On PHerc0211 the initial development set used every fourth eligible pair in descending winding order (19). Upstream flags 15 development pairs. Excluding the union leaves 249 pairs and 2,584,192 scored anchors. The median falls from 0.09111 to 0.06731 mm and 238 pairs improve. On those pairs 696 of 747 windows pass versus 669. We have seen benchmark outcomes, including failed windows, during development. The exclusion is a sensitivity check.

## Reproduce

Place the three unexpanded `PHercNNNN-windings.tar.xz` files in `archives`. The reader verifies SHA-256 before decoding grids. Use fresh output paths. Set `WJ` to the same checkout used for imports.

```sh
export PYTHONPATH="$WJ:$PYTHONPATH"
python -m unittest test_window_align test_flanks
for id in 0211 0139 1447
do
  python overlap_inputs.py "$id" archives "$WJ" "$id.npz"
  python flank_check.py "$id" "$id.npz" "$WJ" "$id-pairs.csv"
  python window_replay.py "$id" archives "$WJ" "$id.npz" "$id-windows.csv" --roundtrip
done
```

The published files concatenate the corresponding per-scroll tables. With `--roundtrip` each output is written, checked and released before the next one. Use `--example folder` to retain the first success on a request the quadratic method skipped. Without these flags the checker verifies source positions in memory.
