# Recovering a surface across three sampling grids

[Normal-ray counts](results/normal-rays.csv) · [Changes to the charts](results/stagger-charts.csv) · [Hidden tiles](results/tile-check.csv) · [Next 320 tiles](results/tile-next.csv) · [Torn fibres](results/tear-study.csv) · [Branch choices](results/fork-witness.csv)

We traced the same M7 volume from three origins. A ridge that breaks at a sampling point in one view can continue between those points in another. Two measurements matter to someone reading a strip. Does the surface turn up anywhere in the reconstruction? How much of the strip fits on one grid?

## The same 728 strips in eight volumes

The first column in each pair is our measurement of [First-pass Sheets v1.0.0](https://github.com/ArcheyChen/herculaneum-first-pass-sheets/releases/tag/v1.0.0). We used the released whole windings. RectoBridge uses only the [regional boxes](results/survey-boxes.json) and no external winding estimates. All figures are percentages within three native voxels.

| Scan | Strips | First-pass, any | RectoBridge, any | First-pass, one | RectoBridge, one |
|---|---:|---:|---:|---:|---:|
| PHerc0175A | 196 | 79.41 | 85.21 | 77.86 | 77.32 |
| PHerc0175B | 24 | 79.33 | 80.39 | 75.04 | 71.52 |
| PHerc0306B | 128 | 79.48 | 83.67 | 77.66 | 77.59 |
| PHerc0483A | 13 | 80.31 | 85.39 | 77.45 | 76.28 |
| PHerc0483B | 7 | 77.72 | 77.98 | 76.40 | 68.54 |
| PHerc0490A | 4 | 73.07 | 83.78 | 66.67 | 65.25 |
| PHerc0846A | 167 | 38.81 | 81.08 | 36.52 | 70.61 |
| PHerc0846B | 189 | 39.54 | 79.05 | 38.43 | 67.49 |
| **Mean of eight scans** | | **68.46** | **82.07** | **65.75** | **71.82** |
| **All points** | **728** | **59.72** | **82.16** | **57.93** | **72.91** |

First-pass covers more of a strip on one grid in six of eight scans. The two PHerc0846 scans supply 356 of 728 strips. Their large differences drive the overall single-grid lead. On PHerc0483B the difference for any grid is only six of 2,352 points. Repeated views give the any-grid measure more chances to hit. These boxes were selected for annotation density and used for development. They measure local coverage. Large-scale winding identity, false surfaces outside the references and readable ink require separate checks.

[Measurements](ray_check.py) use all 336 subsampled points on each eligible [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) strip from the [survey](SURVEY.md). We intersect the normal line in both directions with the two triangles of each complete quad, requiring four sides at most 45 voxels long and an absolute normal cosine of at least 0.85. Each point counts once. For the one-grid measure we take the largest hit count on a single input grid for each strip. A winding grid can have holes. RectoBridge splits fragments by edge-connected quad faces. These scores use actual line intersections and differ from the earlier chart-axis estimates.

### Does the join help?

| Equal weight per scan | Within 2 | Within 3 | Within 6 | One grid within 3 |
|---|---:|---:|---:|---:|
| First-pass | 53.63 | 68.46 | 83.43 | 65.75 |
| Original survey | 52.62 | 66.59 | 80.19 | 58.56 |
| Two views before joining | 67.29 | 79.85 | 91.60 | 69.45 |
| Two views joined | 68.02 | 80.33 | 91.82 | 70.21 |
| Three views before joining | 70.08 | 81.53 | 92.52 | 70.88 |
| Three views joined | 70.83 | 82.07 | 92.75 | 71.82 |

Most of the increase comes from tracing more surfaces. Joining adds 1,186 of 244,608 points to overall three-view coverage and 3,163 to the best single grids. The [scorer](stagger_score.py) also checks that every original vertex stays fixed and no covered probe is lost. Of 113,924 overlapping candidate charts, 111,985 grew in area. Their areas must not be summed.

[The tracer](stagger.py) runs along X and Y at native ZYX offsets (0,0,0), (4,4,4) and (0,4,4). A weighted local plane in a five-by-five neighbourhood guides up to six growth steps. New unsupported cells cannot supply fresh evidence to jump a second gap. The two orthogonal directions remain separate. Between phases we project only fully supported samples, count depth-bin votes and check up to four donors per other phase. A contact needs at least 26 votes and 12 complete quads with corner errors up to three voxels. Disagreements cut a one-cell halo out of the donor. A remaining component must share at least eight contact faces. Growth is bounded to 14 cells beyond the anchor's box. We keep the component containing the anchor.

## Can a second view reconstruct a missing tile?

We cut a ten-by-ten hole at the deepest interior point of each of the 40 largest phase-zero charts per scan. We removed those depths **before** matching. We compared the two shifted views with a harmonic fill from the four-neighbour boundary. [The guided solve](cavity.py) uses a second sparse linear system. A donor close to the boundary prediction has weight two. A six-voxel difference halves that weight. A missing donor contributes zero.

| 32,000 hidden depths in each group | Within 4 | Beyond 12 | All 100 within 4 |
|---|---:|---:|---:|
| Ranks 1–40, boundary | 29,811 | 4 | 199/320 |
| Ranks 1–40, donor alone | 31,142 | 32 | 251/320 |
| Ranks 1–40, guided | 31,745 | 3 | 285/320 |
| Ranks 41–80, boundary | 29,321 | 63 | 182/320 |
| Ranks 41–80, donor alone | 31,229 | 26 | 257/320 |
| Ranks 41–80, guided | 31,811 | 2 | 296/320 |

The donor left 529 and 592 cells empty. Empty cells count as misses and are excluded from the beyond-12 column. We added the guided solver after inspecting the first group's donor errors, then scored ranks 41–80 unchanged. The measurements check agreement across samplings of one underlying mask. Two grids can share a segmentation error. The guided fill is a separate option for enclosed holes and did not enter the normal-ray table.

## Reproduce

Build the CPU library as in [SURVEY.md](SURVEY.md). Use the [ATLAS extraction](REPRODUCE.md#source-grids) for `strips`. The following example uses one region. The first command fills its verified M7 cache. Existing survey users can start at the second command.

```sh
python survey.py trace PHerc0483B masks regions --library ./libradial.so --fetch
python stagger.py PHerc0483B --xy trace masks phases --library ./libradial.so
python stagger.py PHerc0483B --xy join phases joined
python survey.py export joined/PHerc0483B-0.zip selected --limit 3
python stagger_score.py strips phases three --xy --scroll PHerc0483B
```

For the table, trace each of the eight scans above with `--xy`. Place the eight original `PHerc*-windings.tar.xz` release files in `first`. The reader verifies their hashes before streaming the XYZ planes. Use fresh output paths.

```sh
python ray_check.py strips first first.csv --first-pass
python ray_check.py strips regions original.csv
python stagger_score.py strips phases two
python stagger_score.py strips phases three-all --xy
python ray_summary.py first.csv original.csv two three-all counts.csv
python contact_control.py phases tiles.csv
python contact_control.py phases next.csv --skip 40
python -m unittest test_ray_check test_stagger test_cavity
```

See [source credits and data terms](NOTICE.md). Keep private scan caches outside the checkout. For a different problem, choosing a link between two proposed continuations, see [the fibre comparisons](FIBRES.md).
