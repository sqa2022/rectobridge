# Automatic tracing on 25 more scans

One depth model fitted on PHerc0175A traced 20,117 patches across the other 25 [survey boxes](results/survey-boxes.json). We extended 7,224 through overlaps, adding 11,189,544 vertices. Patches overlap. Counting these vertices as unique paper area would overstate the result.

[All 25 scans](results/incline-transfer.csv) · [Three regressions](results/incline-union.csv) · [First-pass comparison](results/incline-dense.csv) · [Credits](NOTICE.md#regional-survey-and-direct-ct-tracing)

## Local coverage

Use one 768³ block per survey box. Of the 48 × 112 ATLAS strips inside each box with an eight-voxel margin, count the marks at row 24, column 56 by block. Take the most populated block with XYZ order breaking ties. This favours documented, densely labelled areas. Only the mask, block address and fitted parameters reach the [automatic tracer](incline_region.py). No trace starts at a reference point.

Use a 256-voxel halo where available. Start at foreground runs in both horizontal directions, on a lattice spaced 192 native voxels apart. Trace in the [rotated frame](INCLINE.md) and extend through matching faces. Compare with the earlier long survey sheets on the same 197,568 probes from 588 strips. Require a hit on the reference normal and direction agreement to 15° up to sign. Each strip has 336 probes.

| Hits | Long survey sheets | Local tracing | After extension |
|---|---:|---:|---:|
| Within 2 voxels | 94,821 | 125,551 | 126,932 |
| Within 3 | 116,876 | 143,846 | 144,990 |
| Within 6 | 134,287 | 161,282 | 162,400 |
| Within 3 on one grid per strip | 104,306 | 118,475 | 122,192 |

Three-voxel coverage rose from 59.16% to 73.39%. Giving every scan the same weight gives 55.22% and 69.22%. Removing PHerc1447, which supplies 118 strips, gives 58.03% and 71.99%. The lowest coverage was 25.60% on PHerc0268.

Allowing hits on different grids, 23 scans improved. Requiring one grid per strip, 22 improved. The single-grid choice is made **after** scoring. In the CSV the wins and losses columns count strips from the perspective of the extended method against the named comparator. Extension improved the single-grid score on 173 strips and lowered it on none relative to the same local traces.

We repeated all three scans where either measure dropped against the old survey, retaining the long sheets touching the block or its halo. Across their 36 strips, local grids alone covered 9,619 of 12,096 sites, long grids 9,022, both sets 10,382. The single-grid scores were 8,460, 8,700 and 9,297. Choosing from both sets raised both scores above either set alone on each affected scan. The sets stay separate.

## Seven scans in common with First-pass Sheets

We selected every scan above with a pinned [First-pass Sheets v1.0.0](https://github.com/ArcheyChen/herculaneum-first-pass-sheets/releases/tag/v1.0.0) comparison in the [earlier survey](STAGGER.md). Use the same 92 strips and 30,912 probes for both methods. To match that test, recompute our intersections with the original absolute cosine threshold of 0.85 (about 31.8°). This is looser than 15°. Compare only rows in this table with each other.

| Within three voxels | Any grid | One grid per strip |
|---|---:|---:|
| First-pass Sheets | 68.37% | 66.84% |
| Local, 192-voxel spacing | 80.68% | 70.68% |
| Also keep long sheets | 87.08% | 76.68% |
| Local, 128-voxel spacing | 89.76% | 78.83% |
| Also keep long sheets | **91.37%** | **80.05%** |

At [192-voxel spacing](results/incline-peer.csv) the combined single-grid score fell short on PHerc0490A by 14 hits. We then used the denser spacing from the five-block study on all seven scans. The denser combined set exceeded First-pass on both measures in each block. On individual strips it won 84, tied five and lost three for any grid. On one grid it won 67, tied two and lost 23. The smallest margin on one grid was 17 points on PHerc0483B, where only three strips qualify. These are development results. The sample covers small parts of long windings. The test rewards redundant coverage and does not measure false sheets away from a probe.

## From one click

In the [25-scan replay](results/incline-marks.csv) a single point at row 24, column 56 is the only input from each reference. At 15° the nearest long survey grid came within eight voxels of 523 of 588 clicks, covering 96,610 sites (48.90%). Spending an extra trace at each mark returned 587 patches covering 139,166 sites (70.44%). Missing patches count as zero. Retracing improved 520 strips, tied three and lost 65. The nearest survey grid won on PHerc0483B, 654 to 570. All other scans favoured retracing.

On PHerc0490A the denser run produced 2,007 patches and extended 233. We loaded them alongside the long survey sheets. Clicking the three reference centres and exporting the nearest mesh returned two long sheets and one local patch. All three TIFXYZ exports read back exactly. At 15° the nearest long sheets alone covered 389 of 1,008 probes, the nearest of either kind covered 477 and retracing covered 481.

## Run locally

Use the [source grids](REPRODUCE.md#source-grids), [survey setup](SURVEY.md) and [training commands](INCLINE.md#run-on-cpu) to obtain `strips`, the M7 cache and `models/band-2.npz`. Keep the working data and generated patches locally. Use new output paths.

```sh
g++ -O3 -std=c++17 -fPIC -shared march.cpp march_score.cpp march_skin.cpp -o libmarch.so
g++ -O3 -std=c++17 -fPIC -shared project_faces.cpp -o libproject.so
g++ -O3 -std=c++17 -fPIC -shared radial.cpp -o libradial.so
g++ -O3 -std=c++17 -fPIC -shared radial_distance.cpp -o libdistance.so
python incline_region.py PHerc0490A masks models/band-2.npz region ./libmarch.so ./libproject.so --block 3 8 10 --stride 32
```

The block index is in XYZ order, in units of 768 native voxels. Omit `--stride 32` for the sparser run. Add `--fetch` to retrieve missing M7 chunks for this survey box. The archive contains every surface. The default TIFXYZ export writes the largest three by node count and checks the round trip. Change `--limit` for more.

To pick from both sets of surfaces, build the survey for the same acquisition. The point is a native XYZ position in the block. A click farther than eight voxels from every triangle returns no mesh. To trace from the mark instead, use the last command with just the mask cache and the chosen model.

```sh
python survey.py trace PHerc0490A masks one --library ./libradial.so
python incline_pick.py region one/PHerc0490A.zip ./libdistance.so selected.tifxyz --point "$X" "$Y" "$Z"
python incline_mark.py masks models/band-2.npz ./libmarch.so new.tifxyz --scroll PHerc0490A --point "$X" "$Y" "$Z"
```

For all comparison tables, prepare the survey for all scans. The last three commands need the seven matching `PHerc*-windings.tar.xz` files in `first`. The checksums are pinned in [ray_check.py](ray_check.py). The original eighth scan, PHerc0175A, is excluded because it supplied the fit.

```sh
python survey.py trace all masks survey --library ./libradial.so --fetch
python incline_transfer.py strips masks models survey transfer ./libmarch.so ./libproject.so
python incline_union.py strips masks models survey transfer union ./libmarch.so ./libproject.so --scroll PHerc0306B PHerc0483A PHerc0483B
python incline_mark.py masks models/band-2.npz ./libmarch.so marks.csv --test strips survey ./libdistance.so
python ray_check.py strips first first.csv --first-pass --scroll PHerc0175B PHerc0306B PHerc0483A PHerc0483B PHerc0490A PHerc0846A PHerc0846B
python incline_peer.py strips masks models survey first.csv spaced ./libmarch.so ./libproject.so
python incline_peer.py strips masks models survey first.csv dense ./libmarch.so ./libproject.so --stride 32
```
