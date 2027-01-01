# Which sheet continues?

A torn sheet may have very little texture at either edge. The neighbouring sheets give a second clue. Take a section across the stack on each side of the tear and count how many layers lie above and below the departing sheet. Its continuation usually occupies a similar place in the stack.

[Rankings](results/layer-trials.csv) · [Other tears](results/layer-missing.csv) · [Scan sections](results/layer-scan.csv) · [Overlapping maps](#placement-in-an-overlap)

## Across a tear

On [FiberJoin's published sites](https://github.com/rotem4997/fiberjoin/tree/4d9455b7547828dcace62ec214911b9a3ad19a1a/results), a hit means agreement with a reference trace. The last two columns give the number of automatic matches and how many were correct.

| Scroll | Tears | Local fit | Layer order | Combined | Automatic | Correct |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0139 | 66 | 44 | 60 | 64 | 24 | 24 |
| PHerc0172 | 20 | 10 | 20 | 20 | 4 | 4 |
| PHerc1667 | 51 | 33 | 50 | 51 | 17 | 17 |
| Three scrolls | 137 | 87 | 130 | **135** | **45** | **45** |
| PHerc0009B | 21 | 16 | 19 | 19 | 0 | 0 |
| Artificial gaps, 2 and 5 mm | 311 | 236 | 304 | 303 | 122 | 122 |

[plymatch](https://github.com/CarlQLange/vesuvius-plymatch/blob/8c2031e029a9bea10990c86c0a844c59fa3df974/docs/results.md) reports 106 of 137 first choices and 42 correct out of 44 automatic matches. FiberJoin reports 78 and 17 of 17. **The input differs.** RectoBridge uses surrounding meshes as well as the published measurements. Restricting the far bank to shortlisted surfaces drops the combined score to 105 of 137. These panels were used to develop the rule.

[Sections](layer_section.py) places rays every 0.4 mm. A tangent fitted to the incoming surface sets the direction across the gap. Each bank supplies its own local planes. [The ranker](layer_order.py) receives signed depths and a list of candidate rows. It weights well-populated sections most heavily and adds a layer score to the [local fibre and extension score](tear.py). Permuting the two banks and the shortlist independently leaves all decisions unchanged.

An automatic match needs the same winner locally and across the entire stack. Weaker fibre evidence also needs repeated sections with two neighbours on each side. Removing the reference from the list, then from the far bank altogether, produced zero automatic matches in either control across all 469 sites.

**Missing layers matter.** Adding independent 20 µm RMS depth noise kept 135 first choices correct. Dropping 10% of the intersections at random gave 124, with 21 correct automatic matches. Hiding one unrelated layer independently on each bank gave 12 wrong in 300 automatic matches across 1,370 perturbations of the same 137 sites. Inspect incomplete stacks by hand.

## Where a shortlist is missing

The [full set](https://github.com/rotem4997/fiberjoin/blob/4d9455b7547828dcace62ec214911b9a3ad19a1a/results/windcon/places.json) has 239 held tear sites. On the other 102 we rank every available surface from geometry alone. A second reading changes the inset from 0.4 to 0.6 mm and the spacing from 0.4 to 0.5 mm. Both use a 24 mm window.

| Scroll | Sites | Ranked | Correct first choice | Strong on both readings | Correct among those |
|---|---:|---:|---:|---:|---:|
| PHerc0139 | 25 | 24 | 24 | 3 | 3 |
| PHerc0172 | 6 | 6 | 4 | 0 | 0 |
| PHerc1667 | 71 | 71 | 65 | 8 | 8 |
| Total | 102 | 101 | **93** | 11 | 11 |

These are review suggestions. Removing the correct sheets gave one strong alternative. The two banks come from the same surface release.

**Local CT control.** At the centre of each bank we resampled three 2.4 mm wide sections from the volume. Fine texture picked the reference in 12 of 114 scorable cases. Requiring reciprocal first choices left 4 of 48. Counting layers in the small, ridge-centred sections gave 45 of 107. The wide-window ranking above uses the published fibre scores and mesh sections.

## Placement in an overlap

When two maps cover the same sheet, the task is to recover a missing part of their coordinate map. [Three probes](flank_probe.py) check how far the map moves when the fit gives more weight to dense rows. Where the two flanks both have ample support and the predictions differ by over 1.5 mm, the dense fit carries most of the prediction. Elsewhere a short, bounded correction adjusts the local fit.

[All pairs](results/flank-probe.csv) · [Ten largest tails](results/flank-paths.csv) · [Winding Join comparison and grid inputs](FLANKS.md)

We hide every fourth 8 mm band in four passes. Each method scores the same points. Median errors in mm are medians of pair medians. The 249 pairs exclude the original development lists. We inspected their errors when designing the probe.

| Pairs | Points | Winding Join quadratic | Local | Probe | Errors over 3 mm, quadratic / local / probe |
|---|---:|---:|---:|---:|---:|
| 249 | 2,584,192 | 0.09111 | 0.05959 | **0.05567** | 72,850 / 26,154 / **24,174** |
| 279 | 3,100,779 | 0.09971 | 0.06352 | **0.05867** | 89,042 / 32,749 / **30,960** |

On the 249 pairs, 2,662 points moved below or onto the 3 mm threshold and 682 crossed in the other direction. The median pair P99 fell from 1.6064 to 1.5980 mm. Across all 279 it rose from 1.9638 to 1.9685 mm.

The ten largest local error counts include 8,059 points over 3 mm. Of those, 154 landed outside the target, 4,320 landed on missing or distorted cells, and another 1,066 crossed such a cell. The other 2,519 moved along intact grid paths. None of the measurable destinations lay within two mesh steps of the reference in XYZ. This test measures placement on a given winding pair. Layer identity is tested separately above.

## Reproduce

Install [requirements](requirements.txt) and use new output directories. Set `FJ` to the [FiberJoin checkout](https://github.com/rotem4997/fiberjoin/tree/4d9455b7547828dcace62ec214911b9a3ad19a1a). The optional CT control reads about 8.8 GiB before compression and stores the blocks locally.

~~~sh
python layer_fetch.py "$FJ" mesh
python layer_panels.py "$FJ" mesh out
python layer_missing.py "$FJ" mesh out/layer-missing.csv
for id in 0139 0172 1667; do
  python layer_reciprocal.py "$FJ" mesh scans "out/ct-$id.csv" "PHerc$id" --download
done
~~~

Concatenate the three CT tables in the order above with one header. For the overlap tests, prepare the three archives and correspondence arrays as in [Flanks](FLANKS.md#reproduce). Set `WJ` to [Winding Join](https://github.com/phantom755/winding-join/tree/d208c7cd668093dc4c8eb13bebce879b6faca512).

~~~sh
export PYTHONPATH="$WJ:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
python -m unittest test_layer_order test_flanks
python flank_probe_score.py . out/flank-probe.csv
python flank_paths.py archives "$WJ" . out/flank-paths.csv
~~~
