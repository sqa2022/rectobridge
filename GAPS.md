# Where the number of sheets changes

A pair of registered windings can be neighbours in one part of the scroll and skip a sheet a few millimetres away. We followed the gap at W046–047 in PHerc0139, then searched **all 36 consecutive intervals from W023 to W059**. The result is a set of small surfaces that can be opened individually in Volume Cartographer.

**[Download 29 TIFXYZ charts](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/gaps.zip)** · **[Open the map and sections offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/gaps.html)** · [All intervals](results/gap-survey.csv) · [Area by chart](results/gap-clearance.csv)

## Inspect a patch

1. Download `gaps.html` and open it locally. The largest patch comes first. Choose a row in the Chart menu, then zoom to a connected patch or click anywhere on the grid for the closest exported vertex.
2. Use the filename above the coordinates to find the matching folder inside `gaps.zip`. Open the TIFXYZ on **PHerc0139, scan 20250728140407**. The grid follows the lower winding. XYZ in the viewer is rounded to a quarter voxel.
3. Below the map, choose one of eight CT windows. **Locate on map** selects the centre vertex. Step through 17 axial sections with the arrow keys. Press **H** for the raw scan. In the two-sheet example the blue and orange lines are different surfaces.

![Two local layer counts compared at matched XY positions and a common fibre texture crop](results/gap-views.png)

The same count is supplied to Scroll Between for these images. The full textures are in the viewer. The two methods often put a single trace in nearly the same place. Choosing how many traces to place makes the larger difference here.

## What is in the download?

We measured **27.05 cm²** of candidate surface across **25 intervals**. W046–047 contributes 20.38 cm². The remaining 6.67 cm² includes W044–045 (1.74), W039–040 (1.28) and W040–041 (1.19). The archive holds 84,360 vertices and 71,834 complete quads. At W046–047 this is an alternative to the [single-count fit](INFILL.md), so their areas overlap. See the earlier investigations by [nerln](https://github.com/ScrollPrize/villa/issues/1547) and [mrluker](https://github.com/ScrollPrize/villa/issues/3076).

| Stage | Candidate area |
|---|---:|
| Local count and depth checks, geometry checks, connected patches | 35.87 cm² |
| Drop vertices within 8 voxels of any of the 37 t2 registrations | 28.25 cm² |
| Also drop vertices within 8 voxels of another proposed chart | 28.12 cm² |
| Remove fragments below the minimum patch size again | **27.05 cm²** |

The [distance check](clearance.py) measures distance to triangle faces including edges. Testing only the nearest grid vertex would miss overlaps between samples. It tests the proposed vertices, so a crossing inside a face can still escape it. The area sums complete quads after screening. It describes review candidates relative to the t2 collection. Other reconstructions already cover parts of these sheets, and folds, tears and false joins need inspection before reading ink.

## How the local fit works

The [same trained network](infill.py) sees the lower and upper surfaces and m7 profiles. Each ray votes for zero to three intervening sheets. We average the two depth orientations on that ray and pass the winning count to the position head. Each count has separate output grids so a change of count cannot create a connecting face. A suffix such as `k2-layer1` means the first of two sheets measured from the lower surface.

The [exporter](variable.py) requires both a count score and a position mass of at least 0.60 for every proposed layer on that ray. It cuts steps above eight voxels, rejects faces whose triangles reverse relative to the lower chart and keeps patches of at least 64 edge-connected complete quads. The subsequent distance screen applies separately to each chart. A gap in one layer may remain visible in its partner.

The [survey](gap_survey.py) used the opposite training block for each interval. Neither endpoint appears in the assigned model's training set. Of 2,983,893 available rays longer than eight voxels, three on W026–027 touched an unavailable m7 chunk. The fit used the other 2,983,890. It chose zero on 2,745,690 rays, one on 222,867, two on 11,777 and three on 3,556 before screening.

## Check against a second reconstruction

We used [VOLUTA v1.1](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac), turns 043–050, for comparison. The fit and the geometry screen use no VOLUTA inputs. Both reconstructions use the same scan. Agreement is useful evidence of where to look, and both can make mistakes. We examined W046–047 first and added six nearby brackets. Several intervals overlap.

A ray qualifies when each endpoint is within four voxels of exactly one turn, the turns in between are consecutive and ordered, and there are no extra interior hits. In the table every hit also needs all four vertices of its interpolation cell marked **1** (read) by VOLUTA. The score requires the count to match and **every** corresponding position to be within two voxels. Two empty sets match. This comparison uses all qualifying rays **before** our patch screen.

| Interval | Constant count | Rays | RectoBridge, constant | Scroll Between | RectoBridge, local |
|---|---:|---:|---:|---:|---:|
| W046–047 | 1 | 61,902 | 61.73% | 64.41% | 75.97% |
| W047–048 | 0 | 60,059 | 95.39% | 95.39% | 96.33% |
| W048–049 | 0 | 57,732 | 94.80% | 94.80% | 96.70% |
| W049–050 | 0 | 26,997 | 95.73% | 95.73% | 97.10% |
| W047–049 | 1 | 60,580 | 69.50% | 68.99% | 77.03% |
| W048–050 | 1 | 28,037 | 63.49% | 63.24% | 79.28% |
| W047–050 | 2 | 26,965 | 49.45% | 49.32% | 62.66% |
| Pooled | | 322,272 | 77.36% | 77.75% | **84.62%** |

The two constant methods share the bracket-wide count supplied by RectoBridge. A zero means an empty prediction for both. Scroll Between takes a positive count from its caller. Restricting the comparison to the four positive-count brackets gives **62.80%, 63.50% and 74.83%** respectively. Across all seven, count agreement alone goes from 85.82% to 94.16%. The [full table](results/turn-audit.csv) includes one-to-one matches, anchor tolerances of two, three and four voxels, and rows without the mark filter. With four-voxel anchors and no mark filter, all-layer agreement is 75.27%, 75.75% and 81.91%.

[After export](results/chart-check.csv), 47,982 vertices passed the strict reference screen. The count matched at 46,607 of those vertices. Among count matches, 39,778 positions were within two voxels and one differed by more than eight. Use **Inspect the 8.83 voxel difference** to see it near XYZ (4621, 3845, 6097). Its CT crop begins close to the vertex on the left and top. The viewer also lets you step through count disagreements.

## Reproduce

For a CPU-only example use Python 3.11 or 3.12 from the repository root. The bundled input contains just W046–047. This produces the three charts before the 37-mesh distance screen.

```sh
python -m pip install -r requirements.txt "torch>=2.6,<3"
python variable.py results/bracket-46-47.npz local-fit
```

For the survey, put the pinned [Scroll Between checkout on the Python path](INFILL.md#reproduce-the-comparison). The first command below can download several GB from the official archive. Omit `--fetch` to require an existing cache. The omission reproduces the three dropped profiles. The second command reads the 37 meshes and the local fits.

```sh
python gap_survey.py windings/meshes m7 survey --fetch --omit 26 44 23 17
python clearance.py windings/meshes survey clear
```

To repeat the independent comparison, use the `pairs` generated by [the bracket study](INFILL.md#reproduce-the-comparison). Place only the VOLUTA `turns/PHerc0139_t043` through `t050` folders under `turns` with their original `x.tif`, `y.tif`, `z.tif` and `mark.tif`. The final rendering command that reads raw CT is `gap_views.py`. It accepts `--fetch` to populate a missing scan cache. The viewer is built from local files.

```sh
python turn_audit.py pairs windings/meshes turns comparison.csv
python chart_check.py clear windings/meshes turns chart-check.csv --flags flags
python gap_views.py clear windings/meshes m7 chunks cuts --pairs pairs
python gap_book.py clear flags cuts clear
python -m unittest test_variable test_infill
```

[Data and method credits](NOTICE.md) · [Comparison code](turn_audit.py) · [Post-export checks](chart_check.py)
