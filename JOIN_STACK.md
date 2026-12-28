# RectoBridge Join

**[CT follow-up](JOIN_CT.md)** · Follow the same seams on four scans, compare alternative landings and recheck the mesh after screening.

[All 36 strips](results/join-strips.csv) · [318 seams](results/join-seams.csv) · [Controls](results/join-controls.csv) · [Mask and t2 checks](results/join-mask.csv) · [Build instructions](#reproduce) · [Credits](NOTICE.md#turn-refinement-and-scan-atlas)

Select a seam in the local inspector to see the ink on either side, the two original faces, the bridge between them and its four native coordinates. The longest output follows **60 consecutive maps** on PHercParis4. Every point of the output mesh has an integer address on an original map.

## Assemble a roll without the turn numbers

We start with the 500 primary VOLUTA maps in five native scan frames. We know the scan, orientation and grid pitch of each map. We shuffle the maps within each scan, identify facing edges and assemble paths. Turn numbers enter the comparison after matching. This measures how much of an existing registration we can reconnect. The area of the source maps does not count as newly recovered papyrus.

| Scan | Maps | Adjacent pairs in release | Matched | Other pairs selected | Connected maps | Strips | Longest | New quads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PHerc0139 | 118 | 117 | 78 | 0 | 89 | 11 | 43 | 3,287 |
| PHerc1451 | 82 | 81 | 61 | 0 | 63 | 2 | 59 | 3,761 |
| PHerc0332 | 62 | 61 | 57 | 0 | 58 | 1 | 58 | 2,726 |
| PHerc0842 | 105 | 104 | 44 | 0 | 57 | 13 | 11 | 1,367 |
| PHercParis4 | 133 | 132 | 78 | 0 | 87 | 9 | 60 | 2,883 |
| **Total** | **500** | **495** | **318** | **0** | **354** | **36** | **60** | **14,024** |

[Selvage matching](selvage.py) keeps the largest edge-connected set of complete cells on each map. On each row it takes the first and last exposed vertical edges in the outer 35% of the width. All four corners of the adjacent cell must carry the paper mark. Facing edges point half a grid step out of their source cells. A spatial index looks for their counterparts anywhere in the same scan.

Both ends of a proposed crossing must travel forward by more than 0.43 steps along each local tangent, span less than 1.9 steps and depart by less than 0.16 steps along either normal. We check both edge directions and both endpoint lengths. Dynamic programming chooses an ordered set of bridges that rewards support and discounts normal and extrapolation error. Two bridges can touch only along a whole shared edge. Each seam needs at least eight bridges spanning at least 16 rows on both maps. Branches and cycles stay open.

The [writer and verifier](join_ply.py) stream binary PLY with original XYZ, source index, row, column and mark per vertex. Every bridge creates one quad between two complete source faces. Sparse support leaves openings between bridges. A path can therefore be long while its continuous width is small. Readback verified all **96,011,915 vertices and 94,080,536 faces**, including every cross-map edge index and its order. Reversing the shuffled input preserved every pair and face address.

## What can fool a matcher?

The search space contains 52,706 ordered pairs of distinct maps within a scan. We compared the full method with midpoint proximity on the same marked margins. Proximity requires at least eight distinct rows spanning 16 rows per side within a radius of 1.9 grid steps. It accepts 351 registered neighbours and 1,045 other ordered pairs. The geometric tests retain 318 neighbours and zero others, leaving **177 registered boundaries open**. Moving the left margin in by one supported face leaves 267 matches, moving the right leaves 276 and moving both leaves 177. None of these stress tests selects an out-of-order pair.

Release order tests identity. It cannot establish physical continuity through a fold. On PHerc0139 we probed all 3,287 bridge centres in another surface prediction and against the [t2 registrations](CHAIN.md). For each centre we also tested two points displaced by 12 voxels along the local normal.

| Check | Denominator | Centre | −12 | +12 |
|---|---:|---:|---:|---:|
| M7 paper hit, all three positions available | 1,896 | 1,325 | 342 | 418 |
| Within three voxels of a t2 face | 3,287 | 1,088 | 578 | 539 |

For 761 bridges the nearest t2 chart is the same at the centre and all four corners, within three voxels at every site. The t2 reference covers part of the scan. Missing coverage and a wrong connection can both give a miss. The M7 and t2 checks use the same scan and cover PHerc0139 only.

## Missing maps in the t2 stack

[Deletion experiments](results/join-drop.csv) · [Decisions](results/join-t2.csv) · [TIFXYZ strips](results/join-t2-strips.csv)

The 37 overlapping t2 maps are a separate input with a different failure mode. A small overlap can agree closely even if the interiors lie far apart. We removed one or two consecutive maps at each interior location **before** shuffling and reranking. Each trial scores the proposed connection across that gap. The original stack provides the 36 intact comparisons.

| Pair | Cases | Local seam | Radial spacing and order | With interior check |
|---|---:|---:|---:|---:|
| Consecutive | 36 | 32 | 31 | 29 |
| One missing | 35 | 23 | 4 | 0 |
| Two missing | 34 | 4 | 0 | 0 |

The [interior check](chain_core.py) measures point-to-triangle distances in both directions over the middle two thirds of each map. For each radius we take the larger of the two coverage fractions to allow partial maps. At least half must lie within one grid step. If fewer than 90% lie within two steps, we also require 98% radial agreement. The four former jumps were visible during development. The test measures regression on this stack. W025–024 and W024–023 move to review. The four remaining strips have 7,168 crossing edges and 3,531,999 vertices with zero float32 reconstruction error.

## Predicting a hidden interval

[Every pair](results/join-intervals.csv) · [Original procedure](FLANKS.md) · [Local correction](flank_local.py)

We reran Winding Join's four-fold placement test on the same 3,100,779 hidden correspondences in 279 eligible pairs. For each hidden band we average visible anchors in 0.9 mm cells and fit a Matérn displacement field with an affine trend. Its influence on the [earlier fit](flanks.py) decreases with distance from visible support and disagreement between the fits. The correction has a maximum magnitude of 0.061 mm. The mask and all query locations stay fixed.

| Scan | Pairs | Winding Join quadratic | Earlier fit | Local correction | Lower than quadratic |
|---|---:|---:|---:|---:|---:|
| PHerc0211 | 75 | 0.14316 | 0.09672 | 0.08716 | 75 |
| PHerc0139 | 102 | 0.04258 | 0.03334 | 0.03314 | 97 |
| PHerc1447 | 102 | 0.10851 | 0.07486 | 0.06854 | 98 |
| **All** | **279** | **0.09971** | **0.07033** | **0.06352** | **270** |

Each value is the median of per-pair median errors in millimetres. Across pairs, the median 90th percentile changes from 0.48166 to 0.47359 mm and the median 99th percentile from 1.98176 to 1.96376 mm relative to the earlier fit. Errors above 3 mm increase slightly from 32,733 to 32,749. The published quadratic count is 89,042. The local correction lowers 172 pair medians against the earlier fit, including 39 of 102 on PHerc0139.

We compared candidate corrections on the same 19 development pairs of PHerc0211. Excluding development pairs from both projects leaves 249 pairs. Their median changes from 0.06731 to 0.05959 mm, with 240 below the published quadratic median for their pair. The earlier workflow already examined these releases. This benchmark measures coordinate placement across withheld intervals separately from the mesh exports.

## Reproduce

Use Python 3.12 and the [desk setup](DESK_REPLAY.md). For the native roll supply the folder containing the primary turn directories with `x.tif`, `y.tif`, `z.tif` and `mark.tif`. Keep native orientations and scales. The ink directory is only needed for the local inspector. All commands use fresh output paths.

~~~sh
python join_roll.py turns PHerc0139 rolls/PHerc0139
python join_ply.py turns rolls/PHerc0139/PHerc0139_t065-t023.json replay.ply
python join_view.py rolls desk/ink inspect --source PHerc0139 turns
~~~

Open `inspect/index.html` locally. The ticks represent bridge positions along the left chart. Select a tick to examine the crops. Tilt the three faces to examine the crossing. Export selection saves the source addresses and native coordinates. For multiple scans run the first command once per scan with its own output folder and repeat the `--source` argument. The five complete PLY sets take about 3.2 GiB. A JSON recipe and the original maps suffice to rebuild one strip.

For t2 and the interval test use the [separate Winding Join checkout and archives](FLANKS.md#join-one-pair), the [37 original maps](CHAIN.md) and the [M7 cache](HEIGHT.md#reproduce) for the optional evidence table.

~~~sh
export PYTHONPATH="$WJ:$PYTHONPATH"
g++ -O3 -std=c++17 -fPIC -shared radial_distance.cpp -o libdistance.so
export RADIAL_DISTANCE=./libdistance.so
python chain_run.py joined windings/meshes/0139_w0* --core-library ./libdistance.so
python chain_drop.py windings/meshes ./libdistance.so deletions.csv
python join_evidence.py rolls/PHerc0139 turns native windings/meshes ./libdistance.so mask.csv
python join_view.py rolls desk/ink probed --source PHerc0139 turns --evidence native windings/meshes ./libdistance.so
for id in 0211 0139 1447
do
  python overlap_inputs.py "$id" archives "$WJ" "$id.npz"
  python flank_check.py "$id" "$id.npz" "$WJ" "$id-intervals.csv" --local
done
python -m unittest test_selvage test_join_core test_flanks test_turn_chain
~~~

The t2 loader checks membership in the registered set. With `--core-library` it uses geometry for ordering and acceptance. Without the option, the original [registration check](CHAIN.md) is unchanged. See [source terms](NOTICE.md#winding-comparisons) for both experiments.
