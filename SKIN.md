# Follow the inner face

[Regional counts](results/skin.csv) · [Shifted origin](results/skin-alternate.csv) · [One choice per mark](results/march-anchor.csv) · [Data credits](NOTICE.md#local-surface-tracing)

Two different problems arise at a thick papyrus ridge. The middle can sit several voxels away from the writing face. A trace can also pass just outside the depth tolerance at a point the reader has marked.

## Run locally

Start from a [survey mask cache](SURVEY.md). The first trace below takes the XY midpoint of the level-zero scan in native voxels. The second takes one XYZ point and writes up to two TIFXYZ grids, best choice first in `choices.json`. Read the status field before using a grid. Use new output paths.

```sh
python -m pip install -r requirements.txt
g++ -O3 -std=c++17 -fPIC -shared march.cpp march_score.cpp march_skin.cpp -o libmarch.so
MARCH_LIB=./libmarch.so SKIN_LIB=./libmarch.so python -m unittest test_march test_skin
python march_local.py PHerc0483B masks area.zip --library ./libmarch.so --inner-center 4171.5 4171.5
python march_local.py PHerc0483B masks local --library ./libmarch.so --near 3930 6273 4198 --anchor
```

## Trace without marks

Launch the [local tracer](MARCH.md) on both axes. At each start we count foreground samples along the depth axis within two mask steps of the ridge, across the central five by five grid sites. At 38 or more foreground samples we try the face towards the middle of the scan. PHerc0483B served as a development case.

Within each chart, find the innermost foreground sample between −0.75 and 1.5 mask steps from the estimated depth. Propose one more step inward, or keep the current depth when there is no sample. Smooth the proposed displacements with a Gaussian of width one grid cell, ignoring holes. Limit each displacement to eight native voxels. Leave empty sites empty. This models a local face position. It can pick the wrong side at folds or near the core.

Of 452,162 accepted launches in the stacks tested, 126,966 met the thickness threshold. Both passes return the same number of charts. The regional evaluation skips stacks whose footprint cannot intersect a test ray. It uses the [same normal-line test](MARCH.md#how-much-of-the-paper-is-present) as the ridge tracer, with 336 points per strip.

| Region | Strips | First-pass any | Inward any | First-pass one | Inward one | With earlier grids, one | One mark, automatic |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc0175A | 196 | 79.41 | 93.79 | 77.86 | 77.39 | 79.35 | 74.36 |
| PHerc0175B | 24 | 79.33 | 93.71 | 75.04 | 74.52 | 75.43 | 72.25 |
| PHerc0306B | 128 | 79.48 | 95.20 | 77.66 | 78.96 | 80.57 | 76.41 |
| PHerc0483A | 13 | 80.31 | 97.21 | 77.45 | 77.45 | 80.33 | 74.54 |
| PHerc0483B | 7 | 77.72 | 94.73 | 76.40 | 75.13 | 76.53 | 69.56 |
| PHerc0490A | 4 | 73.07 | 97.02 | 66.67 | 64.96 | 67.19 | 60.57 |
| PHerc0846A | 167 | 38.81 | 92.45 | 36.52 | 72.29 | 74.19 | 67.98 |
| PHerc0846B | 189 | 39.54 | 90.41 | 38.43 | 68.81 | 70.92 | 64.08 |
| Mean across scans, % | | 68.46 | 94.31 | 65.75 | 73.69 | 75.57 | 69.97 |
| Hits out of 244,608 | 728 | 146,082 | 227,333 | 141,699 | 181,218 | 185,873 | 172,202 |

**Any** counts a point if at least one chart covers it. **One** keeps the best individual grid per strip after scoring. The next-to-last column includes the [earlier three-view grids](STAGGER.md) in that selection. Only the last column gives the program a mark and asks for its first choice. [First-pass Sheets v1.0.0](https://github.com/ArcheyChen/herculaneum-first-pass-sheets/releases/tag/v1.0.0) supplies winding grids. Short, overlapping patches have more opportunities to cover a point, and a hit here says nothing about following the sheet for an entire turn.

The any-grid count rises from 221,605 to 227,333. For one grid, the result is mixed. Relative to the original ridge tracer, 26 strips gain hits and 74 lose them, for a net loss of 93 despite the higher mean across scans. Retaining the ridge grids as well as the earlier and inward grids gives 186,484 hits (`all_sets` in the [strip table](results/skin-strips.csv)).

The combined lead over First-pass in the next-to-last column is three points on PHerc0483B and seven on PHerc0490A. [Shifting the launch lattice](results/skin-alternate-strips.csv) by starting at index 18 instead of 8 and moving the mask origin by four voxels gives 94.40% for any inward chart and 75.11% for one inward or earlier grid. The latter trails First-pass on PHerc0483B by 62 points and leads on PHerc0490A by two. Both runs reuse the same eight regions.

## Give the program one mark

With `--anchor`, start from the [focused search](MARCH.md#recenter-the-search-on-the-mark). Rank all crossings within eight depth voxels. Beyond five voxels the winning trace must pass the support check. Otherwise rerank crossings within five. Up to four voxels, apply 40% of the residual at the mark and taper it with a Gaussian of width six cells. Between four and five voxels raise the fraction linearly to 100% and the width to twelve. Limit the shift to five voxels, round to quarter voxels and flag every initial error over four for review.

The test gives the program one point at row 24, column 56. All 336 scoring sites are elsewhere. The first returned chart improves over the [focused search](results/march-focus.csv) on 367 strips, ties on 151 and loses on 210. Hits rise from 168,384 to 172,202, or from 68.24% to 69.97% with equal weight per scan. PHerc0490A loses four hits. The program returns 512 supported grids and 205 for review, leaving 11 strips empty, down from 18. The last strip of PHerc0483B changes from empty to 156 hits at its exact mark. It stays under review with a [rounded mark](results/march-rounded.csv), with 144 hits. Rounding every mark to the nearest voxel keeps 172,214 hits overall (69.76% across scans). The median absolute change is one hit, the maximum is 124. We used these regions in development, including the comparison of correction widths.

## Repeat both measurements

Use the ATLAS strips and `first.csv` from [the comparison with First-pass](STAGGER.md). The script reads [the earlier per-strip counts](results/march-strips.csv) in sorted strip order for each region.

```sh
python skin_summary.py strips masks first.csv inward --library ./libmarch.so
python skin_summary.py strips masks first.csv shifted --library ./libmarch.so --alternate
python march_pick.py strips masks picks.csv --library ./libmarch.so --anchor
python march_pick.py strips masks rounded.csv --library ./libmarch.so --anchor --rounded
```
