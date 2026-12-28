# How often does the surface run along the paper?

[First sample](results/directions.csv) · [Disjoint repeat](results/directions-shift.csv) · [51 reference strips](results/directions-strips.csv) · [Credits](NOTICE.md#full-width-bands)

We compare the [released PHerc0800 windings](https://github.com/damsolanke/winding-scan/releases/tag/v1) with radial tracing and two orthogonal Cartesian passes from Z 5376 to 6912. Four tiles cover Y 0–9216 and X 768–9984. Each Cartesian run keeps components of at least 0.01 cm², giving 11,376 patches against 91 released windings. The largest extended patch measures 2.88 cm². Use the release when a full turn matters more than local detail.

## Two samples of Lasagna normals

Following [the upstream direction test](https://github.com/damsolanke/winding-scan/blob/cc63686b961103602ee3e9a151a2f9941cef1b41/mesh/check_direction.py), use centred differences along both grid axes and weight each vertex by the cross product magnitude divided by four. Require all four neighbours. Count the area within 15° of the public Lasagna normal, ignoring the sign. Percentages use only area with a measured normal. The area columns report the sampled area within tolerance in cm². They give neither a full-volume estimate nor a count of unique physical sheets.

| Method | First % | First cm² | Repeat % | Repeat cm² |
|---|---:|---:|---:|---:|
| winding-scan W020–110 | 74.87 | 13.18 | 75.89 | 12.58 |
| Radial | 92.02 | 8.38 | 92.66 | 9.22 |
| Cartesian | 87.09 | 13.33 | 88.60 | 14.15 |
| Cartesian with rim growth | 83.76 | 13.97 | 85.71 | 14.78 |

Divide each height plane of blocks into ten by ten tiles of eight by eight blocks, padding to 80 by 80. Draw one 128-voxel cube per tile at all twelve block heights, using NumPy seed 87213. For the repeat, shift both offsets by four modulo eight within each tile. The two samples have no blocks in common. Of the 1,200 draws in each, 387 and 399 respectively have an interior point from at least one method. Five winding vertices below Z 5376 fall outside the comparison. The tables include block hashes, sample counts and sums in square native voxels. Multiply by 0.000864² for cm².

The first sample informed development. With the old 0.05 cm² threshold, growth increased aligned area from 11.74 to 12.29 cm² there. Keeping short fragments increased it further. We then repeated the measurement on the shifted sample. The two samples share a scan and a model for the normals.

## Completing the rim

Reserve the original vertices on an eight-voxel lattice. Grow larger sheets first, using up to three steps of [local plane extension](stagger.py). Drop additions that would occupy a reserved site. Keep the connected face component containing all original vertices at their exact coordinates. This adds area along the edges where the direction check is less reliable. We report each reconstruction separately.

We also cast [normal rays](BANDS.md) on the 51 intact ATLAS strips in this band, measuring coverage at three voxels and 15°. The last column allows only one grid for the whole strip, chosen after scoring. Extended grids score higher than the release on 41 strips and lower on ten under either test.

| Method | Hits / 17,136 | Any grid | Single grid |
|---|---:|---:|---:|
| winding-scan | 3,327 | 19.42% | 17.99% |
| Radial | 5,595 | 32.65% | 30.78% |
| Cartesian | 8,521 | 49.73% | 45.94% |
| Extended | 8,690 | 50.71% | 46.73% |

## Repeat

Start with the [band inputs and linked grids](BANDS.md#repeat-on-cpu). Download the public normal blocks once with `--fetch`. Later runs use the cache. The competing reconstruction and Lasagna normals only enter the measurement.

```sh
R=bands/PHerc0800_z5376-6912-linked.zip
python cross_band.py masks tiles800 --library ./libradial.so --scroll PHerc0800 --minimum 0.01
python rim_fill.py masks tiles800 extended
python directions.py release "$R" normals a.csv --tiles tiles800 --extended extended --fetch
python directions.py release "$R" normals b.csv --tiles tiles800 --extended extended --fetch --shift
python band_cases.py strips release "$R" tiles800 extended strips800.csv
```

To export a tile, use `python -c "from slab import export; export('extended/PHerc0800_z5376-6912_0_768.zip','sample',limit=1)"`.
