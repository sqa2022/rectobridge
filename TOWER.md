# Trace across two height cuts

[Click test](results/tower-click.csv) · [815 strips](results/tower-full.csv) · [Boundary cases](results/tower-full-spans.csv) · [PHerc0800](DIRECTIONS.md) · [Data credits](NOTICE.md#full-width-bands)

A reader who clicks near the bottom of a winding often wants the part on the other side of the height cut. Here we trace PHerc0175A from Z 5376 up to 9984 in a single pass over height. The two old boundaries are at 6912 and 8448.

## From a mark to a sheet

At each of 815 intact ATLAS-15k strips we give the search one XYZ location, row 24 and column 56 in the original grid. It returns the closest patch within eight native voxels by point-to-triangle distance. We then check 336 **other** sites. A hit requires an intersection along the ATLAS normal within three native voxels and agreement of the two surface normals to 15°, allowing a sign flip. Missing patches score zero.

| Search across | Found | Hits / 273,840 | Coverage |
|---|---:|---:|---:|
| [winding-scan v1](https://github.com/damsolanke/winding-scan/releases/tag/v1) | 395 | 81,055 | 29.60% |
| RectoBridge | 783 | 150,904 | 55.11% |

The [per-strip scores](results/tower-click.csv) favour RectoBridge on 586, tie on 41 and favour winding-scan on 188. The search gets an exact mark on the paper. A misplaced click may land on the next winding.

## How much crosses the cuts?

Seventy strips have samples on both sides of a boundary. Of these, 56 have at least twelve sites on each side at least eight voxels from the cut. For each output grid, take the lower of the two hit rates. Count the strip if **the same grid** reaches 50% on both sides. In the final set, 10 of 20 pass at the first cut and 26 of 36 at the second. [Twenty misses and all passes](results/tower-full-spans.csv)

The table varies the available surfaces. “Any” allows a different grid at each point. “One” selects the best single grid for each strip **after scoring**, an upper bound on the click test. The two right columns count passing strips at the stated distance. All columns require 15° agreement.

| Input grids | Any, 3 voxels | One, 3 voxels | Across, 3 | Across, 6 |
|---|---:|---:|---:|---:|
| [Released windings](results/tower-winding.csv) | 33.01% | 31.08% | 0 | 0 |
| [Three separate traces](results/tower-independent.csv) | 49.35% | 45.98% | 0 | 0 |
| [Six radial sectors](results/tower-radial.csv) | 47.61% | 44.57% | 26 | 33 |
| [Twelve sectors, double resolution](results/tower-dense.csv) | 45.54% | 42.27% | 24 | 31 |
| [Six and a central box](results/tower-core.csv) | 56.27% | 51.29% | 28 | 33 |
| [Six and four Cartesian tiles](results/tower-tiles.csv) | 68.29% | 60.44% | 36 | 42 |
| [Six, centre and tiles](results/tower-full.csv) | 68.73% | 61.00% | 36 | 42 |

The separate reconstructions end at the very cuts tested. Their zeros reflect that design. The new run also covers a wider range of radii than W020–110. It produces 4,688 radial, 1,712 central and 10,686 tile grids against 273 winding grids. The Cartesian traces cross the radial view and include overlapping alternatives. We count each site once and do not add their areas. The main gain comes from following folds along X and Y. Individual patches remain much shorter than whole windings. The layout and thresholds were developed on this scan.

## How the joins work

We estimate one centre from six mask projections. Compress each sector in memory and trace its entire height before moving to the next. A branch lets two short sheets share a long rim when they meet different rows. Start with the [one-to-one rim test](BANDS.md). A further branch needs 32 adjacent supported pairs, twice the usual threshold. Place the pieces in order of decreasing support on an unrolled grid. Reject overlaps, touching pieces in the same sector and unmeasured new contacts across a cut. Keep a join only if a single face component retains at least 99% of each input's vertices and at least the sum of their areas.

* [Six sectors](results/tower-sectors.csv) give 5,818 input charts and 4,688 outputs. The largest grows from 6.11 to 14.94 cm². Sixty-one span all 576 rows. Seventy-two joined charts have more input links than distinct angular cuts.
* Hide the identity across seven interior cuts in each sector and reverse the candidate order. There were nine false pairs before tightening the additional-branch rule. It now recovers 17,790 of 19,758 with no wrong pair. At [double resolution](results/tower-dense-sectors.csv) it recovers 36,133 of 37,248 with no wrong pair. This checks existing patch identities.
* [At the real cuts](results/tower-probes.csv) we probe complete face centres with both polar indices odd. Tracking uses vertices and edge midpoints. A line passes if more probes hit M7 foreground at the centre than at either radial offset of twelve voxels. At 1,043 of 1,049 angular cuts and 2,579 of 2,639 height cuts the centre wins. A line can include multiple branches. These checks reuse the source masks and cannot establish layer identity.

The example exporter requires both height cuts, one angular cut per added piece and a pass on every line. It reads the three TIFF planes back and checks each coordinate. The five largest qualifying exports here contain 1,883,062 vertices.

## Reproduce

Use the [band setup](BANDS.md#repeat-on-cpu), including the four release ZIPs, the M7 cache, the old linked bands and the ATLAS strips. Use clean output paths. This example runs on CPU.

```sh
g++ -O3 -std=c++17 -shared -fPIC radial_distance.cpp -o libdistance.so
python tower.py masks stack.zip --library ./libradial.so
python tower_join.py stack.zip joined.zip joins.csv --branch
python tower_check.py joined.zip masks probes.csv --export examples --limit 5
python tower_core.py joined.zip masks core.zip --library ./libradial.so
python cross_band.py masks tiles --library ./libradial.so --scroll PHerc0175A
python tower_score.py strips scores --winding-scan release --independent bands --tower joined.zip --core core.zip --tiles tiles
python tower_pick.py joined.zip core.zip tiles clicks.csv --library ./libdistance.so --strips strips --release release
RADIAL_DISTANCE=./libdistance.so python -m unittest test_tower test_directions test_bands
```

To export a patch, replace `clicks.csv` by a fresh directory ending in `.tifxyz` and replace the last two input options with `--point X Y Z` in level-zero coordinates. For the intermediate scores omit one or both Cartesian inputs on the scoring command. To trace the denser grid, add `--angles 3072 --sectors 12` on the first command and use separate output names for the stack, joins and scores.
