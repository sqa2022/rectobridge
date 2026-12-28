# Trace paper at a bend

[Automatic blocks](results/incline-blocks.csv) · [PHerc0175A](results/incline-175.csv) · [Transfer to PHerc0800](results/incline-800.csv) · [Credits](NOTICE.md#full-width-bands)

An upright grid can run across a tilted sheet. Here the coordinate frame follows the local paper. The automatic scan takes a block identifier and a mask. The interactive tool takes one XYZ point on a sheet and returns one connected TIFXYZ patch.

## Automatic tracing

Before tracing, choose the 768³ block with the most ATLAS marks in each PHerc0175A band and the two most populated blocks in PHerc0800. These five deliberately dense regions contain 115 strips. Use a 256-voxel halo where the masks are available. In each of two orthogonal cross-sections, cast rays on a 128-voxel lattice and start at foreground runs up to 24 native voxels wide. The tracer has no access to the ATLAS sites within the block. A model fitted on the other height bands adjusts each trace.

At each of 336 points per strip, intersect a ray along the reference normal with the output triangles. Count hits within three native voxels where the normals agree up to sign within 15°. “Any” allows different grids at different points. “One” picks the grid with the most hits for the whole strip **after scoring**, for every method. It measures how much of a strip one surface can cover, not how well a reader can find it.

| Block | Strips | Patches | Any, [winding-scan](https://github.com/damsolanke/winding-scan/releases/tag/v1) | Any, earlier | Any, inclined | One, release | One, earlier | One, inclined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 175A low | 24 | 1,956 | 23.43% | 69.11% | 83.06% | 22.98% | 62.51% | 70.66% |
| 175A middle | 28 | 1,877 | 40.13% | 65.13% | 85.36% | 36.75% | 54.94% | 75.99% |
| 175A high | 41 | 1,378 | 74.02% | 75.86% | 88.23% | 72.15% | 66.97% | 77.40% |
| 800 east | 11 | 1,533 | 39.26% | 64.20% | 88.80% | 36.17% | 61.26% | 68.64% |
| 800 west | 11 | 1,584 | 26.87% | 32.52% | 55.90% | 25.14% | 28.08% | 43.24% |
| All | 115 | 8,328 | 47.37% | 66.58% | **83.41%** | 45.33% | 58.85% | **71.55%** |

The earlier grids are the [combined PHerc0175A reconstruction](TOWER.md) and [extended PHerc0800 tiles](DIRECTIONS.md). At three voxels automatic patches hit 32,231 of 38,640 points. Tightening the limit to two gives 29,114 hits and widening it to six gives 34,447. One inclined grid wins 96 strips and loses 19 against the release. The many local grids overlap. Coverage rewards redundancy and says little about false sheets elsewhere. Winding-scan follows long turns. The block experiment measures local detail only.

## Grow through an overlap

Starting with those same 8,328 grids, [project neighbouring faces](extend_faces.py) onto each grid's tangent plane. This adds support without moving the original vertices. The [matched scores](results/face-growth.csv) count all 115 strips in the same five blocks.

| Region | Grids extended | Any, extended | One, extended |
|---|---:|---:|---:|
| 175A low | 1,174 | 83.92% | 72.40% |
| 175A middle | 1,422 | 86.14% | 78.55% |
| 175A high | 737 | 88.80% | 80.02% |
| 800 east | 430 | 89.26% | 69.83% |
| 800 west | 454 | 56.17% | 43.37% |
| Total | 4,217 | **84.06%** | **73.59%** |

One extended grid covers 28,436 of 38,640 points, up by 791. It improves on 48 strips, ties on 67 and loses none relative to the inclined grids. Against winding-scan v1, it wins 99 and loses 16. Allowing more than one grid gives 32,479 hits, up by 248. In the table file, `before` refers to inclined grids, `auto` to the extended grids and `previous` to the earlier full-width reconstructions. The corresponding `_one` columns take the best single grid per strip.

Recover a grid's plane from its native node spacing and the depth residual after fitting an affine map. Sample every third node on both axes. Require seven near pairs within 15 voxels with absolute depth-axis cosine above 0.76. [Rasterise](project_faces.cpp) full quads as two triangles. Discard near-degenerate triangles and ambiguous depths. A neighbour needs 50 shared nodes, with at least 50%, 90% and 99% of differences within 1.5, 3.5 and 6 native voxels respectively. Average supported additions only where their depth range is at most four voxels. Reject depth jumps over eight voxels and retain the face-connected patch containing the original.

The [geometry check](face_audit.py) found every original vertex unchanged and one connected component of faces per extension. Across 314,642 edges between old and new support, lengths ranged from 7.999 to 11.314 voxels (median 8.124). The output adds 7,588,034 nodes to 11,476,319 original nodes. Neighbouring grids can represent the same material, so the node count includes repeated surface.

After the block commands below, run:

```sh
g++ -O3 -std=c++17 -fPIC -shared project_faces.cpp -o libproject.so
python extend_faces.py high.npz high-grown.npz high-growth.csv ./libproject.so --sample largest --scroll PHerc0175A
python face_audit.py high.npz high-grown.npz
python incline_compare.py strips high high-grown.npz high-grown.csv
PROJECT_LIB=./libproject.so python -m unittest test_extend_faces
```

Use fresh destinations. The optional sample writes the grid with the most added nodes to a TIFXYZ folder, then checks its coordinates on disk. Repeat for the remaining four regions, using PHerc0800 for east and west. The audit accepts multiple pairs of archive paths.

## Starting from one point

Give each method the same mark at row 24, column 56. The old [click test](TOWER.md#from-a-mark-to-a-sheet) selects the nearest triangle in an existing collection within eight voxels. Here we spend additional computation to retrace from the mark. No target angle, neighbours or choice among scored grids enters the prediction. A missed strip receives zero.

| PHerc0175A, 815 strips | Returned | Hits at 3 / 273,840 | Coverage |
|---|---:|---:|---:|
| Click on winding-scan v1 | 395 | 81,055 | 29.60% |
| Click on earlier grids | 783 | 150,904 | 55.11% |
| Trace in the tangent plane | 810 | 166,234 | 60.70% |
| Also correct the depth | 810 | **203,564** | **74.34%** |

Against the earlier grids this improves 737 strips, ties seven and loses 71. Against tracing in the tangent plane alone, the update improves 778, ties seven and loses 30. Two-voxel hits rise from 130,663 to 173,137 and six-voxel hits from 196,222 to 224,314. On 56 strips with at least 12 sites eight or more voxels to either side of a height cut, 42 cover at least half the sites on each side, up from 34.

On PHerc0800 the same correction fitted on PHerc0175A returns a grid for all 51 marks and increases hits from 7,918 to 9,914 of 17,136 (46.21% to 57.85%). It improves 43 strips, ties one and loses seven. West remains the hardest automatic block.

## How it works

Estimate the local normal from weighted mask gradients in a 17³ neighbourhood. Rotate the binary level-two M7 volume into that frame, run the [multi-start tracker](march_focus.py), and sample 25 mask values along the normal at each lattice point. A six-layer convolutional model uses those profiles, surface heights and launch agreement to adjust the depth. It keeps the original support. Keep only a face-connected surface at the mark, up to 41 by 41 nodes on an eight-voxel pitch.

Fit on PHerc0175A with one entire 1,536-voxel height band held out. Exclude training centres within 416 native voxels of that band as well, to separate the input cubes. From low to high there are 459, 349 and 478 training marks, and 242, 317 and 256 test marks. Optimise distance and normal alignment for 1,600 steps per fold. The three held-out scores are 72.28%, 73.76% and 77.00%. Use the high-band model unchanged for PHerc0800. The held-out bands separate fitting and scoring. We used these scans in development, including earlier tests near the upper end of PHerc0175A.

## Run on CPU

Use the [source grids](REPRODUCE.md#source-grids) as `strips` and the [four-band M7 cache](BANDS.md#repeat-on-cpu) as `masks`. Only the M7 blocks and one local model are needed for tracing. Install requirements and a CPU build of PyTorch (tested with 2.8.0). Training creates three small NumPy weight archives. Use fresh output paths.

```sh
g++ -O3 -std=c++17 -fPIC -shared march.cpp march_score.cpp march_skin.cpp -o libmarch.so
python incline_score.py prepare strips a.npz --scroll PHerc0175A --cache masks --library ./libmarch.so
python incline_train.py a.npz models
python incline_score.py score strips a.npz --scroll PHerc0175A --models models --output a.csv
python incline_score.py prepare strips b.npz --scroll PHerc0800 --cache masks --library ./libmarch.so
python incline_score.py score strips b.npz --scroll PHerc0800 --models models --output b.csv
python incline_blocks.py masks models high.npz --region high --library ./libmarch.so --export patches
python incline_compare.py strips high high.npz high.csv
```

Repeat the last two commands for `low`, `middle`, `east` and `west`, changing the paths too. Omit `--export patches` to keep just the grid archive. The comparator looks up the earlier per-strip counts in this repository. To trace at a known point in the high band instead, supply native voxel coordinates in XYZ order.

```sh
python incline.py masks models/band-2.npz sheet.tifxyz --point "$X" "$Y" "$Z" --scroll PHerc0175A --library ./libmarch.so
```
