# Two long surfaces from a mask

[Strips](results/helix-strips.csv) · [Before revisiting the mask](results/helix-initial.csv) · [Reference coverage](results/helix-alignment.csv) · [Planar maps](results/helix-flat.csv) · [Source credits](NOTICE.md#radial-tracing)

The longest strip in PHerc0139 spans 26.01 turns. The largest by area spans 22.94 turns. Both come from the same M7 predictions. Neither needs a starting point on the sheet or the t2 registrations. The survey uses a fixed scroll centre and covers native Z from 1344 to 8640 exclusive.

| Input and reconstruction | Largest connected area | Vertices in it |
| --- | ---: | ---: |
| [Earlier angular joins](results/roll-strips.csv) | 156.57 cm² | 2,369,222 |
| [Earlier extension with a second sweep](results/reach.csv), smooth | 162.37 cm² | 2,461,027 |
| Turn assignment and order checks on the native survey | 436.98 cm² | 3,917,994 |
| After mask checks and completion | **830.37 cm²** | 6,892,378 |

The larger area comes mostly from connecting existing pieces. Only 103,702 vertices in the largest strip come from revisiting the mask. The second strip has 622.50 cm² and 8,088,190 vertices. We count two triangles per complete cell. Holes contribute no area. These figures measure connected geometry. A sheet switch could connect two large surfaces, so we also test the junctions, narrow necks and turn labels below.

## How much paper can two outputs cover?

We choose by area before looking at the references. Each of 4,189,499 vertices in W023–059 counts once, by its distance to the closest output triangle.

| Automatic outputs in descending area | Within 3 voxels | Within 6 voxels |
| --- | ---: | ---: |
| Earlier angular joins, first two | 5.10% | 6.10% |
| Earlier angular joins, all 65 | 47.59% | 59.09% |
| Helix, largest only | 33.66% | 42.13% |
| Helix, first two | **61.85%** | **77.01%** |
| Helix, all 192 | 62.90% | 78.63% |

The two-strip comparison improves on every one of the 37 registrations. Keeping all 596 original charts separately reaches [64.72% at three voxels](HEIGHT.md). The mixed full-height sweep reaches 66.73% with 9,526 charts. This method trades some total coverage for continuity. The same registrations have been inspected during development and are incomplete. A near hit can come from a neighbouring layer.

## From charts to turns

1. Split each of the [596 native charts](results/radial-scan.zip) into 24 × 24 tiles. Sample every fourth row and column in scan coordinates. Along each ray, consecutive radii 7 to under 100 voxels apart vote for outward order. Retain a pair with at least three votes. Charge four units per vote for each missing turn step and one per extra step for gaps under 28 voxels. Larger gaps may conceal several turns.
2. Each intact within-chart boundary edge votes for equal turn numbers with weight three. Across the angular cut the [profile matcher](roll.py) votes for a step of one. Solve the [weighted integer problem](helix_graph.py) through its minimum-cost circulation dual. Verify that primal and dual costs agree. Only the most populated connected group supplies turns.
3. At a contested grid cell prefer the larger chart. Along each ray keep only vertices shared by **all** longest subsequences with at least five voxels of radial spacing. Remove steps above 18 voxels. At chart changes the limits are 12 for a step and four for changes in slope.
4. At holes, require two neighbours, two predictions and agreement with every available axial second difference. Use a foreground radius within 3.1 voxels of the mean prediction and preserve the radial order. Alternate checkerboard colours for up to eight passes. Vote on the same float32 coordinates written to TIFF. For each cross-chart edge and each edge touching a new vertex, require foreground at the half-step within one radial voxel of the rounded prediction. Remove both endpoints on failure.
5. Extract edge-connected components of complete quads. Keep at least 512 vertices and 0.3 cm². [Source checks](results/helix-sources.csv) recover 16,906,730 chart addresses and verify 243,674 additional samples directly in the Cartesian mask. The two exported strips match the archive at float32 precision. A replay from the sampled mask reproduced the radii and labels of all 192 strips.

## Where the strips are fragile

[Width tests](results/helix-widths.csv) · [Every face centre on both large strips](results/helix-faces.csv) · [Edge controls](results/helix-edges.csv)

Remove every face bordering a hole or the exterior in one of four directions, then measure the largest connected remainder. Repeating this tests how much of the result depends on narrow corridors.

| Original | One erosion | Two | Three |
| ---: | ---: | ---: | ---: |
| 830.37 cm² | 757.18 | 383.34 | 304.06 |
| 622.50 cm² | 305.41 | 287.64 | 267.31 |

The centre of a quad falls halfway in both height and angle. Those rays were omitted from tracing and completion. Where the centre and two radial controls at ±12 voxels are available, the M7 centre is positive on 27485/27685 faces spanning original charts, 263972/272083 faces containing new points, and 13814886/14086565 interior faces. The added faces have 52727 inward and 49710 outward hits. These are checks against the same prediction family. The edge midpoints themselves participated in filtering.

On 242,970 edges touching new points whose two ends lie within three voxels of t2, 229,206 share a nearest reference and 1,831 change reference by more than one. On 19,787 original cross-chart edges with both ends in range the counts are 18,722 and 114. Interior controls sample every 128th edge.

A reference winding can overlap two consecutive turns because its cut differs from ours. We fit a **single** shared offset to all near hits after reconstruction. 279,037 of 2,591,151 hits fall outside that two-turn window. Excluding reference points within three voxels of any other reference leaves 144,406 outside among 2,024,184 hits (7.13%). W045 and W046 remain especially uncertain at 37.6% and 39.1% outside after exclusion. The diagnostic compares labels, so it cannot certify or rule out a physical switch.

## Flat coordinates

[Flattening](helix_flat.py) estimates the two triangle metrics of each complete cell. On an eight-cell lattice it alternates local rotations with a Poisson solve for a planar map. The minimum eigenvalue of the symmetric Jacobian is positive at every control-cell corner. Within each bilinear cell the symmetric part is affine, so the interpolant is strongly monotone over the rectangle. Empty cells help interpolate the map but never create paper.

We read the saved maps back and measure the worst relative length error over directions on every original triangle. The comparison lays the same indices on a square grid with pitch 12 native voxels. That simple layout ignores the change in physical pitch with radius. Both saved maps preserve orientation throughout.

| Strip | Triangles | Square median | Fitted median | Fitted 95th percentile | Within 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 13,285,972 | 16.47% | 4.30% | 16.02% | 85.92% |
| 1 | 15,634,122 | 64.36% | 5.59% | 29.04% | 72.84% |

These are geometric measurements. A flat coordinate map does not establish that fibres or ink can be followed across a join.

## Reproduce

Use Python 3.11+ with the repository requirements. The replay used OR-Tools 9.15.6755. Follow [the height instructions](HEIGHT.md) to populate the native M7 cache and the t2 mesh folder. Only the 7,263 original-resolution blocks are needed. Use a fresh output path.

```sh
g++ -std=c++17 -O3 -fPIC -shared helix.cpp -o libhelix.so
g++ -std=c++17 -O3 -fPIC -shared radial_distance.cpp -o libdistance.so
HELIX_LIB=./libhelix.so python -m unittest test_helix
python helix.py native ./libhelix.so out
python helix_flat.py out
python helix_check.py out native
python helix_faces.py out native out/faces.csv
python helix_cross.py out native windings/meshes ./libdistance.so out/edges.csv
python helix_score.py out/strips.zip windings/meshes ./libdistance.so out/alignment.csv
```

Open `helix-00.tifxyz` and `helix-01.tifxyz` as surface grids. Use `--export 0` to keep just the compact representation. Each source array in `source.npz` is keyed by zero-based strip ID. A positive entry is a one-based chart ID. For a valid vertex, zero denotes an added mask sample. Add the strip origin to the grid indices and take the column modulo 768 to recover the original ray.

For example, look up a valid position in the first strip. The planar coordinates have the same length unit as the scan. Apply the original mask when rendering.

```python
import numpy as np
from radial import sheets
from helix_flat import expand

_, _, strip = next(sheets("out/strips.zip", allow_strips=True))
y, x = np.unravel_index(strip.radius.argmax(), strip.radius.shape)
with np.load("out/uv-00.npz") as m:
    uv_mm = expand(m["uv"], int(m["step"]), y, x) * float(m["voxel_um"]) / 1000
print(uv_mm)
```
