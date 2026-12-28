# Trace a full-width band

[Four bands](results/band-score.csv) · [786 strips](results/band-strips.csv) · [15° check](results/band-strict.csv) · [Joined sheets](results/band-joins.csv) · [Seam probes](results/band-probes.csv)

A reader can start from an M7 prediction with no marked points, trace both halves of a scroll and take a connected patch into Volume Cartographer. The tracer estimates the centre separately for each height band. It keeps fragments at breaks where the two edges do not establish a continuation.

## Comparison with winding-scan

We measured [four releases](https://github.com/damsolanke/winding-scan/releases/tag/v1) on the same scans as our reconstruction. These bands have dense ATLAS references. The evaluation uses every intact strip wholly inside the stated height range with an eight-voxel margin. The band choice favours annotated heights, and 735 of 786 strips come from PHerc0175A.

For each strip we cast 336 lines in the directions of the ATLAS normals. Count a hit if a triangle intersects within three native voxels and the absolute cosine between the normals is at least 0.85. Use the same [cell and edge filters](ray_check.py) for both methods. Each point counts once even when multiple grids overlap. The last two columns restrict the comparison to one grid per strip, selected after scoring.

| Scan | Z interval, upper end excluded | Strips | winding-scan | RectoBridge | winding-scan one | RectoBridge one |
|---|---|---:|---:|---:|---:|---:|
| PHerc0175A | 5376–6912 | 232 | 31.64 | 55.96 | 30.50 | 52.89 |
| PHerc0175A | 6912–8448 | 276 | 32.26 | 52.43 | 30.88 | 50.22 |
| PHerc0175A | 8448–9984 | 227 | 50.17 | 65.44 | 48.47 | 60.53 |
| PHerc0800 | 5376–6912 | 51 | 24.44 | 37.17 | 22.24 | 35.14 |
| All points, % | | 786 | 36.74 | 56.24 | 35.29 | 53.01 |
| Hits out of 264,096 | | | 97,030 | 148,524 | 93,189 | 139,995 |

The two programs cover different parts of the cross-section. The release has 91 winding grids per band, W020–110. RectoBridge looks throughout the section and keeps 7,463 patches across four bands. More patches give more chances for an intersection. A short patch also avoids the challenge of keeping the same sheet through an entire revolution. These figures measure local coverage in these four bands. They say little about text quality or performance on the other nine released bands.

Three checks help interpret the comparison.

* At the individual strip level the radial traces gain hits on 506 strips, tie on 79 and lose on 201. With the single-grid rule those counts are 523, 77 and 186.
* On 97,535 points where **both** methods intersect a triangle within six voxels, 81.06% of winding-scan intersections and 85.81% of RectoBridge intersections are within three. The nearest radial intersection is closer on 55,437 points. This subset depends on both outputs.
* Requiring the triangle and ATLAS normals to agree to **15°** gives 32.44% versus 48.79% over all points and 31.02% versus 46.10% for one grid. Both methods meet the six-voxel limit at 79,659 points. On these, the three-voxel scores are 81.93% and 87.19%. These normals come from the reference strips. The [winding-scan project](https://github.com/damsolanke/winding-scan) also reports a different measurement using Lasagna normals and mesh area. [Per-strip counts](results/band-strict-strips.csv)

## Building the surfaces

The input is two adjacent slabs of 192 mask planes at four native voxels per sample. For each slab take the union of foreground pixels on every sixteenth plane. Use the centroid of both projections together, rounding to the nearest mask pixel. Then trace 1,536 angles in two half turns. Grid rows are eight native voxels apart vertically. The radial limit is 5,504 voxels. We keep components of at least 0.12 cm². A [coarse run](results/band-coarse.csv) with 768 angles and one open seam covers 47.02% of the same points within three voxels.

For both cuts use [rim agreement](ASSEMBLY.md#joining-the-ends-of-a-winding) and one-to-one assignments. Open cycles at their weakest link. Keep a path only if the assembled face component spans all its pieces and retains at least the sum of their areas. The two sectors contribute their original radii. Unsupported samples at the cut can be dropped. Each source patch belongs to exactly one output group.

| Scan and first Z | Inputs | Links | Output patches | Area, cm² | Largest before | Largest after | Widest angular span, turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc0175A 5376 | 2,067 | 176 | 1,891 | 1,073.36 | 4.58 | 7.35 | 1.56 |
| PHerc0175A 6912 | 1,931 | 183 | 1,748 | 1,102.14 | 6.38 | 6.95 | 1.30 |
| PHerc0175A 8448 | 2,342 | 195 | 2,147 | 1,100.99 | 3.88 | 5.78 | 1.59 |
| PHerc0800 5376 | 1,711 | 34 | 1,677 | 646.55 | 3.74 | 4.53 | 0.50 |

Area sums complete triangles. Holes can occur within an angular span. PHerc0800 has no connected patch spanning a full turn. The three PHerc0175A bands use independent axes and end at their own height boundaries.

**Hidden cuts.** We hide the connections at 14 interior angles in each band and reverse the order of candidates across each cut. Of 10,641 matching patch identities, the algorithm selects 9,520. All selected pairs share the original ID. This tests recovery of connectivity in the existing reconstruction.

**Real cuts.** Each sector trace omits the angular midpoint across its open edge. Probe there on rows incident to a joined face, using bilinear interpolation of M7. Of 31,184 rows, 27,261 hit foreground at the seam, 4,187 twelve voxels inward and 4,522 twelve voxels outward. At the cut before column 768 of sheet-0001 in the last PHerc0175A band the outward control scores 16 of 18 against 15 at the midpoint. The score tables retain this join. The export skips a sheet if any seam fails to beat both controls. These probes use the same mask family as tracing and cannot certify winding identity.

## Repeat on CPU

Use the [pinned ATLAS extraction](REPRODUCE.md#source-grids) for `strips`. Download the three PHerc0175A and one PHerc0800 archives ending in `_windings.zip` from [winding-scan v1](https://github.com/damsolanke/winding-scan/releases/tag/v1) to `release`. Keep their original names. The scorer checks all four digests and reads the files in place. The release is only used for evaluation. See [data credits](NOTICE.md#full-width-bands).

```sh
python -m pip install -r requirements.txt
g++ -O3 -std=c++17 -fPIC -shared radial.cpp -o libradial.so
python bands.py masks bands --library ./libradial.so --fetch --fine
python band_join.py bands joins.csv
python band_probe.py bands masks probes.csv --export examples
python band_score.py strips release bands scores --linked
python band_score.py strips release bands strict --linked --strict
python bands.py masks bands --library ./libradial.so
python band_score.py strips release bands coarse
python -m unittest test_bands
```

Append `--band PHerc0800_z5376-6912` to each tracing, joining, probe and scoring command for a single band. Use fresh output names. The [644 mask blocks](results/band-blocks.csv) total 411,673,507 compressed bytes and share the [survey](SURVEY.md) cache. The export writes the largest qualifying joined patch per band by default. Use `--limit 3` for up to three. The TIFXYZ scale describes the eight-voxel vertical step. Horizontal spacing varies with radius. Each `source.json` lists input patch IDs and per-cut measurements.
