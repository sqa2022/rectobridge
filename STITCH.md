# Continuing W047 across a change of sheet

The seam in [Villa #3076](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-8041655375) runs through six PHerc0139 registrations. Keeping a surface close to the registration can reproduce the jump. We let one edge pick the neighbouring M7 ridge and let paths from the other edge decide how far to follow it.

**[Download the meshes](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/stitch-vc3d.zip)** · **[Download the offline CT viewer](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/stitch.html)** · [Full-resolution plate](results/stitch.jpg)

## What to look for

1. Open the downloaded HTML file. The top row shows fibres on a common surface grid. The bottom row shows the same axial CT plane in each column. At site 1, move to Z 3641 and switch on T047. The original trace runs through a gap. Follow the right-hand trace around the bend.
2. Select a point on a texture. Each panel gives the XYZ of that vertex on its own surface. The slider moves the axial plane. Turn off the overlays to inspect the paper underneath.
3. At site 2, follow the trace near (4432, 3613, 3568). Part of the gap persists after fitting. Where sheets touch, inspect consecutive slices before choosing a continuation.
4. In Volume Cartographer use scan **20250728140407** at **9.362 microns**, level zero. Extract the ZIP and import `segments/RB047-sheet` as a separate TIFXYZ segment. Preserve the original alongside it. The origin of this rectangle is W047 row 24, column 16. Four mesh intervals span one t2 interval.

The six full rectangles are proposals. The smaller `patches` folders isolate changed areas for review. Every retained vertex started more than six voxels from the target turn and ended within three of a complete target face with all four corners marked 1. Four-connected components need at least 2 mm² of complete cells. Leaving out W045 gives **12 patches, 145,415 vertices and 3.18 cm²** within the 11.90 cm² fitted area. Find each origin in [stitch-pieces.csv](results/stitch-pieces.csv), in subdivided grid indices relative to its full rectangle.

## Six windows

Fraction of grid vertices within three voxels (28.1 microns) of the target surface. Distance is to the nearest point on a triangle of the specified turn. All complete faces participate in this table. The quality filter above applies only to the smaller exports.

| Registration | VOLUTA v1.1 | Vertices | Original | Both ends anchored | Next ridge |
|---|---|---:|---:|---:|---:|
| W044 | T044 | 51,153 | 41.41% | 52.24% | 78.27% |
| W045 | T045 | 51,153 | 49.00% | 66.03% | 95.08% |
| W046 | T045 | 51,153 | 48.94% | 65.88% | 95.10% |
| W047 | T047 | 138,945 | 39.48% | 39.62% | 78.57% |
| W048 | T048 | 138,945 | 46.36% | 47.75% | 71.35% |
| W049 | T049 | 133,281 | 48.56% | 62.42% | 81.24% |
| Pooled without W045 | | 513,477 | **44.84%** | **51.61%** | **78.93%** |

W045 and W046 nearly coincide. The pool counts W046 once and omits W045. At six voxels the pooled figures are 58.64%, 57.81% and 86.89%. All triangles in the six fitted rectangles have positive projected area relative to the local reference normal. [Counts, area and smallest projected double area](results/stitch-metrics.csv).

These windows follow a known defect. The intact bottom edge identified the comparison turn in [VOLUTA v1.1](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac/turns). Use the file IDs above as earlier discussions used other numbering. We consulted the comparison maps and CT during development. The fit uses the registration and M7 alone. Agreement measures how often two reconstructions follow the same path within tolerance. Both can still follow the wrong sheet.

## Check the scan separately

Intersect the meshes with 12 axial planes, Z 3192 through 3896 every 64 voxels. Split each segment into equal intervals at most one voxel long and sample the CT at their midpoints. Sum actual lengths, so the empty W044 intersection at 3896 contributes zero. The table shows the percentage of length below each intensity threshold on alternating check planes, pooled as above.

| Surface | Texture offset | Below 60 | Below 70 | Below 80 |
|---|---:|---:|---:|---:|
| Registered | 0 | 22.29% | 28.10% | 34.54% |
| Both ends | 0 | 22.08% | 27.49% | 33.48% |
| Next ridge | 0 | 21.50% | 26.86% | 32.97% |
| Both ends | +2 | 15.48% | 20.70% | 27.09% |
| Next ridge | +2 | 15.52% | 20.77% | 27.20% |

The main drop in weak samples comes from moving the **texture sampling position**. Starting at Z 3192, we used every other plane to choose the offset in −9 to +9 that minimized length below 70 on the next-ridge fits. Both fits use that same +2 voxel offset in the figure. The saved meshes stay at zero offset. The two fits have almost identical weak fractions at +2 even when their paths differ markedly.

[All offsets on the calibration planes](results/stitch-calibration.csv) · [Per-plane measurements](results/stitch-cuts.csv)

![Three paired W047 regions with axial sections, fitted traces and T047](results/stitch.jpg)

## Run on another rectangle

Use a t2 mesh at approximately 20.5 voxel pitch, a corresponding level-zero M7 Zarr array (ZYX, uint8) and a new output folder. Put the edge to move at the **first row** and the reliable edge at the last row. Bounds are inclusive, zero-based and ordered row, column, row, column. The positive direction is the column tangent crossed with the row tangent. Choose `--side -1` for the reverse direction. The mask must cover the entire search depth.

```sh
python -m pip install -r requirements.txt
g++ -std=c++17 -O3 -fPIC -shared stitch.cpp -o libstitch.so
python stitch.py ./libstitch.so /data/m7.zarr/0 /data/W047.tifxyz new-W047.tifxyz --box 24 16 68 212 --side 1
```

The rectangle must be complete. Each t2 triangle is subdivided fourfold along both grid axes. The solver samples M7 at integer offsets from −44 to +100 along normals estimated on a smoothed copy. The end priors act on ten rows at either end. The next-ridge prior penalizes offsets below ten voxels at the upper edge and gently favours 21. The control uses the same zero-centred prior at both edges.

A forward and a backward pass find the cheapest path through every possible depth at every vertex along a column. A lower envelope of parabolas handles the quadratic step cost in linear time. The excess cost over the best path feeds the same operation across rows. We average depths with exponential weights and smooth abrupt changes. The two chain passes are exact individually. At a sharp fold a single normal can intersect the same sheet twice. The CLI rejects a local triangle reversal. Always check the continuation against CT before joining segments.

## Reproduce the figures and exports

[The manifest](results/stitch_files.txt) lists SHA-256, byte length and relative path for 1,904 files (324.81 MiB). It pins 488 M7 blocks, 24 t2 files, 20 VOLUTA files and 1,372 byte ranges from the original CT. Use the fetch command once. Omitting `--fetch` verifies a local cache. The study expects a fresh output directory.

```sh
g++ -std=c++17 -O3 -fPIC -shared radial_distance.cpp -o distance.so
STITCH_LIB=./libstitch.so python -m unittest test_stitch
python stitch_fetch.py inputs --fetch
python stitch_study.py inputs ./libstitch.so ./distance.so output
python stitch_calibration.py inputs output
python stitch_views.py inputs ./libstitch.so output
```

On Windows with MinGW replace `-fPIC` with `-static`, use `.dll` instead of `.so` and set `$env:STITCH_LIB = (Resolve-Path ./libstitch.dll).Path` in PowerShell before running the tests.

All six source windows use rows 24–68 inclusive. W044–046 use columns 140–212, W047–048 use 16–212 and W049 uses 24–212. The viewer uses three W047 CT windows centred at (4323, 2684, 3644), (4414, 3550, 3568) and (3482, 2206, 3649). [Data sources, attribution and licences](NOTICE.md#sheet-repair).
