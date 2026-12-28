# Join overlapping papyrus patches

Two people trace the same fibres and stop at different places. A single translation can line up the centres and still put the two edges several cells apart. RectoBridge learns the change of coordinates in the overlap. It resamples the second patch beyond the first and leaves every valid vertex of the first where it was.

**[Four examples with both inputs and the joined meshes](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/seam-examples.zip)** (6.9 MB) · [All 434 outcomes](results/seam-audit.csv) · [Correspondences](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/seam-contacts.npz) (13.8 MB)

![Four real seams with source footprints, texture before and after the join and the corresponding axial cut](results/seam-views.jpg)

The left panel shows the base in black and the addition in grey. The square marks the middle two views. Their black margins are missing geometry. Both use the same CT and contrast limits. The white trace in the XY cut intersects the joined mesh at the indicated Z. These four examples had continuous CT coverage around a seam in our local cache. Each texture spans 72 grid steps, nominally 144 voxels. Try pair 327 to follow a fibre across the old top edge.

## Align the actual edge

For a first attempt use `python join.py base.tifxyz donor.tifxyz out.tifxyz --offset`. This keeps the global agreement requirements below. If the overlap disagrees away from the seam, try `--collar` on a fresh output path and inspect the join. The output records which policy was allowed. The original command without a flag still reproduces the four examples.

The new fit uses two six-cell lattices. Shift the second origin three cells along both axes, fit both to the same targets and average the two predictions. The tension and curvature weights are 0.000005 and 0.005. Offset mode retries the original fits on a registration mismatch. All 295 accepted offset results here used the six-cell fit.

| Geometry check | Pairs | Scrolls | Fixed base vertices | Added vertices | Seam edges | Median gain over larger input |
|---|---:|---:|---:|---:|---:|---:|
| [Original](results/seam-audit.csv) | 282 | 13 | 14,561,577 | 7,464,274 | 70,316 | 30.9% |
| [Offset, same checks](results/seam-offset-audit.csv) | 295 | 13 | 15,304,809 | 7,886,960 | 73,183 | 31.5% |
| [Offset, also allow local support](results/seam-collar-audit.csv) | 404 | 15 | 21,046,266 | 11,561,979 | 87,210 | 38.4% |

The offset run retained all 282 original pairs. The local policy left all 295 offset successes unchanged. **109 additional joins need local review.** These failed global 3D agreement. We require at least half the overlapping nodes and at least 300 to agree within two voxels. For every new vertex touching the base, the 5 × 5 window must have at least eight verified base nodes and every base node in it must agree. All three runs check every new crossing edge for a length between one and three voxels.

### Predicting the seam from farther inside

We selected each candidate seam with all matches, then [removed](collar_test.py) every match whose target was within six cells of a base vertex on that seam. We refit each map to the interior only. Of 404 pairs, 396 have hidden points and sufficient remaining support. This checks extrapolation at a selected seam. It cannot verify the identity of the paper beyond that seam.

| [Withheld edge](results/seam-collar-test.csv) | Pairs | Points | Mean error in cells, original → offset | Within one cell | Lower mean error |
|---|---:|---:|---:|---:|---:|
| Global | 288 | 43,499 | 0.217 → 0.151 | 97.58% → 98.50% | 248 |
| Local additions | 108 | 8,698 | 0.327 → 0.236 | 94.80% → 96.85% | 89 |
| Both | 396 | 52,197 | 0.247 → 0.174 | 96.82% → 98.05% | 337 |

On the [larger masks](results/seam-offset.csv) below, mean error falls from 0.806 to 0.773 forward and 0.992 to 0.953 in reverse. Errors over five cells increase from 1.78% to 1.85% and 2.77% to 2.94% respectively. We chose the offset settings on every fourth qualifying pair in the forward test. Across the other 325 pairs, forward error falls from 0.813 to 0.797 and reverse error from 1.021 to 0.983. All averages give each pair equal weight.

```sh
python seam_test.py offset.csv --offset
python seam_build.py atlas/data global.csv --offset
python seam_build.py atlas/data local.csv --collar
python collar_test.py atlas/data held-edge.csv
```

## Try the four examples

Download the ZIP and extract it into `examples`. From the repository root, with Python 3.12, run

```sh
python -m pip install -r requirements.txt
python join.py examples/327/base.tifxyz examples/327/donor.tifxyz attempt.tifxyz
python -m unittest test_seam
```

The first command after installation produces 68,585 donor vertices for pair 327. The tests read all four packaged pairs and recompute their coordinates, origins and masks.

For your own data, give [join.py](join.py) two TIFXYZ folders from the same scan, at two voxels per grid step and at most 1,024 nodes per side. Put the segment whose coordinates you want to preserve first. Give the output a fresh folder. The tool checks common volume metadata where present. When those fields are absent, check scan and scale before joining.

The output includes `x.tif`, `y.tif`, `z.tif`, `meta.json`, a white-on-black `donor.png` and `join.json`. Add `origin_rc` to an old row and column to locate it in the new grid. Inspect the seam and outer edges against the CT before using the surface. The tool keeps enclosed holes for [separate repair](README.md#repair-irregular-holes).

## How far does a match carry?

We searched the 12,868 [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f) surfaces marked eligible across 28 scrolls, one scan at a time. [Coarse search](mates.py) samples every fifth node in each direction and checks distance, local plane agreement and normal offset. A minimum of five contacts yielded [576 candidate pairs](results/seam-pairs.csv).

For each pair, A is the first grid in dataset order. We sampled B every three nodes and located its points in A using the nearest 3D vertex and A's local tangent vectors. We kept offsets below one cell in each dimension, normal agreement above 0.93 in absolute value and 3D residuals below 0.7 voxels. The resulting matches come from existing geometry. They are not independent human annotations.

We required at least 300 matches with a standard deviation of at least ten cells along the narrower principal axis in B. **434 pairs on 16 scrolls** qualified, with **1,092,704 matches**. A pair can share an input with other pairs.

We hid a contiguous part of the overlap and predicted its coordinates using only the visible matches. The forward test withholds about 30% towards the middle of B. We used this split to choose grid spacing and regularisation. For the reverse check we froze the settings, swapped direction and hid about 25% along one of four edges selected by hashing the pair IDs. Both checks reuse the same underlying matches. There are 328,022 forward and 274,544 reverse predictions per method.

| Map | Forward mean error | Within one cell | Reverse mean error | Within one cell |
|---|---:|---:|---:|---:|
| Rigid, allowing reflection | 2.736 | 29.56% | 3.007 | 25.75% |
| Affine least squares | 2.056 | 39.47% | 2.269 | 35.85% |
| Thin plate spline on 12-cell bins | 0.988 | 72.15% | 1.100 | 70.00% |
| Thin plate spline on 8-cell bins | 0.983 | 72.13% | 1.050 | 71.13% |
| **RectoBridge** | **0.806** | **76.95%** | **0.992** | **73.31%** |

Each row averages the per-pair mean Euclidean errors in the receiving grid's row and column coordinates. One cell corresponds to roughly two scan voxels along the surface. The splines use bin means to bound memory and zero smoothing. Against the 8-cell spline, the new map has lower mean error on 318 of 434 pairs forward and 284 in reverse. The geometric tests below check the physical join separately.

[Every prediction summary](results/seam-scores.csv) · [Benchmark and comparators](seam_test.py) · [Registration](registration.py)

## Building a surface

1. Fit a translation and an orthogonal map, allowing the patch axes to be swapped or reversed. Fit the residual displacement on a 12-cell lattice with bilinear interpolation. The objective sums squared correspondence errors, squared first differences weighted by 0.0001 and squared second differences weighted by 0.02, counting the mixed term twice.
2. Require a 95th percentile correspondence error of at most 0.75 cells. Project complete donor quads as triangles. Discard reversed or badly scaled triangles and conflicting samples. Compare the dense overlap directly in 3D. Require at least 300 common nodes and a 95th percentile distance of at most two voxels.
3. If the sparse or dense agreement test fails, try a four-cell lattice with identical thresholds. Keep only exterior additions. Remove points closer than 0.99 voxels to the base and new vertices incident to a horizontal or vertical edge outside one to three voxels. Each retained component needs at least 100 vertices and 12 contacts with the base.

The 12-cell chart produced 239 candidates. The finer retry recovered 43 more. Of the remaining 152 pairs, 137 failed dense agreement, one failed sparse agreement and 14 yielded no connected extension. The 282 candidates span **13 scrolls**. All 14,561,577 base vertices were preserved across these outputs and all 70,316 seam edges passed the spacing check. In 275 cases the joined grid contains more valid vertices than either input. The median gain over the larger input is **30.9%**.

The 7,464,274 added vertices count resampled observations from existing donor surfaces. Some candidates overlap. These counts measure how much of a patch can be used in one coordinate frame. They do not establish unique new papyrus area or correct sheet identity in every case.

## Replay

The [contact archive](results/seam-contacts.npz) is sufficient to repeat both masked tests. Pair numbers index the [pairs CSV](results/seam-pairs.csv) from zero. For pair `i`, `ci` stores B row, B column, A row, A column and tangent-fit residual. `di` gives the shapes of A and B. Times and scan intensity do not enter the fit.

```sh
python seam_test.py scores.csv
```

For the full scan, get the [pinned Parquet shards](REPRODUCE.md#source-grids) in `atlas/data`. Rebuilding the contacts uses a fresh temporary directory. These commands require no CT.

```sh
python mates.py atlas/data pairs.csv
python mates.py atlas/data pairs.csv --matches local-matches
python seam_test.py rebuilt.csv --pairs pairs.csv --collect local-matches --archive contacts.npz
python seam_build.py atlas/data audit.csv --pairs pairs.csv --archive contacts.npz
python seam_build.py atlas/data selected.csv --select 13 146 327 575 --export candidates
```

To rebuild the figure and ZIP, run the following in fresh folders. This uses 23 level-zero CT blocks (46 MiB plus metadata). Leave off `--fetch` when they are already cached. The [block checksums](results/seam-blocks.csv) identify the exact inputs. [Data credits](NOTICE.md#overlapping-patches).

```sh
python seam_samples.py four-pairs output --source atlas/data --cache chunks --fetch
```
