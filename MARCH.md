# Follow a sheet from many short starts

See [following the inner face](SKIN.md) for the newer regional coverage and point-guided options. Both build on the ridge tracer below.

[Eight scans](results/march.csv) · [Best grids by strip](results/march-strips.csv) · [Automatic choices](results/march-picks.csv) · [Mask checks](results/march-probes.csv)

The local tracer follows papyrus for up to 200 native voxels on either side of each start. You can trace a whole region without a seed, or give one XYZ location to inspect the sheet passing through it. A regional run retains many overlapping alternatives. If you need one sheet to work with, the second mode ranks those alternatives using agreement across starts.

## Inspect a location

Use a [survey mask cache](SURVEY.md) for the selected scan. The first command builds a small CPU library on Linux. On Windows with MinGW use `-static -shared` and a DLL path. Choose a fresh output directory.

```sh
g++ -O3 -std=c++17 -fPIC -shared march.cpp march_score.cpp -o libmarch.so
python -m pip install -r requirements.txt
MARCH_LIB=./libmarch.so python -m unittest test_march
python march_local.py PHerc0483B masks review --library ./libmarch.so --near 3864 5997 4366
```

Read `choices.json` in order. Each choice has a TIFXYZ directory with its input description and a record of the decision. The first result here follows Y as depth. Across 21 starts, 22,103 of 22,911 shared vertex comparisons agree within three voxels. At (2800, 4145, 3199) on the same scan, both axes return `review`. Inspect the traces before using either.

For a whole box, allow space for overlapping patches. The export below writes the three largest patches.

```sh
python march_local.py PHerc0483B masks region.zip --library ./libmarch.so
python survey.py export region.zip selected --limit 3
```

## How much of the paper is present?

We measured [First-pass Sheets v1.0.0](https://github.com/ArcheyChen/herculaneum-first-pass-sheets/releases/tag/v1.0.0), the [earlier three-view reconstruction](STAGGER.md) and the local tracer on the same 728 strips. Each strip contributes 336 points. A hit requires a triangle within three native voxels along the reference normal in either direction. We use complete quads with sides up to 45 voxels, a NW–SE split and an absolute normal cosine of at least 0.85.

The **any** columns allow a different grid to supply each point. The **one** columns measure the best individual grid per strip, chosen after scoring. **Either set** takes that same maximum over earlier and local grids together. These last columns measure what is available to a reader who can find the best chart. They give no credit for combining points from different grids. All scores are percentages.

| Scan | Strips | First-pass any | Local any | First-pass one | Earlier one | Local one | Either set, one |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc0175A | 196 | 79.41 | 91.87 | 77.86 | 77.32 | 77.26 | 79.26 |
| PHerc0175B | 24 | 79.33 | 90.69 | 75.04 | 71.52 | 75.52 | 76.18 |
| PHerc0306B | 128 | 79.48 | 93.81 | 77.66 | 77.59 | 78.99 | 80.45 |
| PHerc0483A | 13 | 80.31 | 95.97 | 77.45 | 76.28 | 78.21 | 80.33 |
| PHerc0483B | 7 | 77.72 | 88.69 | 76.40 | 68.54 | 70.07 | 73.38 |
| PHerc0490A | 4 | 73.07 | 95.76 | 66.67 | 65.25 | 64.58 | 66.82 |
| PHerc0846A | 167 | 38.81 | 90.22 | 36.52 | 70.61 | 72.63 | 74.42 |
| PHerc0846B | 189 | 39.54 | 87.01 | 38.43 | 67.49 | 68.78 | 70.91 |
| Equal weight per scan | | 68.46 | **91.75** | 65.75 | 71.82 | 73.26 | **75.22** |
| All 244,608 points | 728 | 59.72 | 90.60 | 57.93 | 72.91 | 74.12 | 75.98 |

First-pass supplies whole windings. Local patches have a much smaller field of view and overlap heavily. The earlier run reached 82.07% for any grid with equal weight per scan. The local run covers 221,605 points across all eight scans. For a single grid the local run improves on the earlier one on 336 strips, loses on 346 and ties on 46. Keeping both sets brings the total to 185,861 points, against 141,699 on First-pass. The combined lead on PHerc0490A is just two points. PHerc0483B trails by 71.

We repeated the run with the mask origin shifted by four native voxels in all dimensions and launch index 18 instead of 8. Averaged over scans, local coverage reaches 91.96%, and the best single grid from the earlier and shifted sets reaches 74.95%. The same seven scans lead on that latter measure. These are development regions selected for dense annotations. PHerc0846A and B supply 356 strips. Extra geometry away from the references, identity along a whole winding and legible text require other tests.

## Can the program select the right sheet?

We give the selector exactly one coordinate per strip, at row 24, column 56 of its 48 × 112 grid. It gets no reference normals. The 336 test positions begin at (1, 1) with stride four and exclude the marked point. We score only the first returned grid. This is a point-guided task. The table above has no selection step.

| Decision | Strips | Hits within three | Coverage |
|---|---:|---:|---:|
| Supported | 443 | 97,855 | 65.74% |
| Review | 270 | 36,282 | 39.99% |
| No grid | 15 | 0 | 0% |
| All | 728 | 134,137 | 54.84% |

With equal weight per scan the result is 55.27%. The gap to 73.26% on the best single local grid shows how much depends on choosing the right patch. The flags measure agreement between starts and can miss a shared error.

For each in-plane launch position and axis we take the nearest qualifying chart within four depth voxels of the mark. On all overlaps with other starts we count vertex pairs whose depths differ by at most three. Rank by the count divided by the number compared plus 500, using distance to the mark to break ties. Retain one result per axis. Prefer a result with at least three starts, 200 comparisons and 65% agreement, then apply the same ranking between axes.

## Recenter the search on the mark

The fixed launch lattice often puts the mark near the edge of a trace. For a known point, the [focused tracer](march_focus.py) centres a new five-by-five lattice on it. This needs only a local crop of the survey mask. The full regional run and the point-guided run answer different questions. The focused run receives the exact XYZ mark and can generate a grid absent from the regional collection.

```sh
python march_local.py PHerc0483B masks focused --library ./libmarch.so --near 3864 5997 4366 --focus
python march_pick.py strips masks counts/march-focus.csv --library ./libmarch.so --focus
```

For each axis we use 24 native voxels between launch positions. At the central site try nine depths in two-voxel steps around the mark. At other sites start on bounded peaks up to six mask voxels thick. Keep the closest crossing per site within five depth voxels of the mark. Clip all traces to a common square, 320 native voxels across. Compare shared vertices from different sites. Each pair within three voxels contributes a vote. We exclude self-votes.

The score adds two terms. Divide the votes by the overlap count plus 1,600. Then add 0.6 times the local quality, computed as `(centre hits − 0.4 × sum of side hits) / (probe count + 200) − 0.04 × depth error`. Select the highest score across both axes. Keep the component of complete faces containing the mark and keep its measured depths unchanged. The agreement flag uses the same thresholds as above.

| Scan | Strips | Fixed grid | Focused grid | Missing after focus |
|---|---:|---:|---:|---:|
| PHerc0175A | 196 | 59.26 | 73.31 | 3 |
| PHerc0175B | 24 | 51.96 | 71.25 | 0 |
| PHerc0306B | 128 | 58.54 | 73.92 | 3 |
| PHerc0483A | 13 | 63.97 | 74.52 | 0 |
| PHerc0483B | 7 | 51.36 | 62.97 | 1 |
| PHerc0490A | 4 | 54.84 | 60.86 | 0 |
| PHerc0846A | 167 | 53.32 | 67.12 | 2 |
| PHerc0846B | 189 | 48.95 | 61.96 | 9 |
| Equal weight per scan | | 55.27 | **68.24** | |
| All points | 728 | 54.84 | **68.84** | 18 |

[Paired results](results/march-focus.csv) use the same marks and the same 336 test points per strip. Of 728 strips, 516 gain hits, 139 lose hits and 73 tie. The total rises by 34,247 to 168,384. The 554 supported choices cover 77.82% of their points, the 156 review choices cover 44.89%, and the 18 missing results count as zero. The fixed grid had 15 missing results.

We developed the focused search on the first 32 sorted strips each of PHerc0175A, PHerc0306B and PHerc0846A. Coverage on the other 632 strips goes from 54.70% to 68.77% with equal weight per point. On the five scans outside that pilot, the equal-scan result rises from 54.21% to 66.31%. Those scans were already used to measure the regional tracer. These are paired checks of the change to the search.

## What the tracer checks

1. In the level-two M7 mask, sample every 20 indices in each projected direction. For both depth axes, start at each bounded positive run up to five indices thick. Score 49 local slopes in a five-by-five neighbourhood.
2. Grow a 51 × 51 chart at eight native voxels per step. Nearby tangent estimates predict the next depth. Stop where the estimates disagree or five unsupported steps have already passed. Four alternating sweeps reconcile opposite sides of short gaps.
3. Round to a quarter voxel, cut depth jumps above 18 and keep the edge-connected component of complete faces at the start. Require 80 faces. Outside the initial neighbourhood, probe the face centres and points twelve voxels away on both sides. Require 64 probes, 40% centre support and a six percentage point margin over each side.
4. For scoring only, skip a stack when its entire projected square cannot intersect any six-voxel test segment. The tracer receives the same mask and launches at every depth in a retained stack. Of 1,463,211 starts the scorer visits 603,711 and keeps 452,162 charts. The centre and two control hit rates are 67.36%, 19.93% and 19.90% over 1,036,427,411 comparisons. These probes participate in selection and reuse the mask.

## Reproduce the tables

Follow [the earlier run](STAGGER.md#reproduce) for the eight mask regions, ATLAS strips and `three-all`. The [baseline counts](results/normal-rays.csv) come from the pinned First-pass archives. Use fresh output paths. The per-strip tables use the zero-based order of sorted strip IDs within each scan.

```sh
python march_score.py strips masks primary --library ./libmarch.so
python march_score.py strips masks shifted --library ./libmarch.so --alternate
python march_summary.py three-all primary shifted counts
python march_pick.py strips masks counts/march-picks.csv --library ./libmarch.so
```

[Source credits and data terms](NOTICE.md) · [Connected sheets across the height of a scan](HEIGHT.md)
