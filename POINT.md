# Trace a sheet from one point

**[Download the tracer with eight examples](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/point-tracer.html)** (23.8 MB) · **[Use your own CT](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/point-local.html)** (506 kB) · [JavaScript solver](point_trace.js)

Save the HTML file and open it in a browser. Both versions work offline. Start with PHerc0125. In the XY view, follow the thin white line towards the bottom right. Switch between **Previous fit**, **Current fit** and **ATLAS reference**. The earlier trace cuts across the bend. Growing all four edges together keeps the line on the paper.

![Point tracer with three linked CT cuts, a surface viewer, a mesh export button and controls for the seed](results/point-reader.png)

## Working on a scan

1. Open a local NumPy array or pick an example. For NumPy use C-order uint8 in Z, Y, X order, with 65–512 samples per dimension. Set the block's XYZ origin in **Volume coordinates**. The initial origin is zero for NumPy input.
2. Slide through a cut. Click a fibre to start a new trace. A 41 × 41 fit covers roughly 80 voxels on a side. Give it about 60 voxels of space in each direction. Use a smaller grid near the edge.
3. For a rough click, try **Adjust seed**. It can move the start up to 2.5 voxels along the estimated normal. Leave it off for a known point. **Undo** recalls the previous seed and settings.
4. Click the surface texture to locate a feature in all three cuts. Move the fourth slider to inspect either face. Hide the trace to see the underlying CT. Check the outer rows and corners in particular.
5. **Export TIFXYZ** saves three float32 TIFFs, metadata and a record of the original and fitted seeds. Unpack the candidate folder into a scratch volume package for inspection. A fit must stay inside the block and its global Z coordinates must be positive.

The model expects isotropic CT at roughly 8.6–9.4 µm per voxel. A level-zero uint8 Zarr volume is enough to prepare a self-contained file for a colleague. The following command embeds one 129³ block and its world coordinates.

```sh
python point_pack.py my-patch.html --zarr scan.zarr --seed 3759 6052 9616
```

## Eight scrolls at the same scale

Each row shows the **first complete block** for one scroll in the test order. The white line intersects the fitted mesh with the XY plane through the seed. The texture comes from a central square of that mesh. An in-plane rotation or reflection aligns the texture axes for display. All panels use the same intensity scale. The browser shows the full texture in each grid's own coordinates.

![CT sections and surface textures on PHerc0125, 0175A, 0358 and 0483A](results/point-1.jpg)

On PHerc0846B the line takes a sharp turn on the right. The new result recovers more of the reference, but still switches layers. Scroll through this example before using a fit near a fold.

![CT sections and surface textures on PHerc0800, 0846B, 1203 and 1545](results/point-2.jpg)

## Measuring the result

We took the first ten eligible [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f) strips per test scroll in [SHA-256 order](REPRODUCE.md#source-grids). The [80 starts](results/point-cases.csv) reuse the eight-scroll growth study. Both models were trained on other scrolls. These are development comparisons on public data.

Each method receives the same CT and one position. Each reference vertex 8–40 voxels from the original seed votes once. We measure its 3D distance to the nearest sample on a half-step bilinear subdivision of the predicted 41 × 41 grid. Each request contributes equal weight to the means. This measures local coverage in one direction. A wrong branch can leave the measured region or run close to the correct one.

| Starting at the ATLAS seed | Mean distance in voxels | Within 2 | Beyond 5 |
|---|---:|---:|---:|
| Straight extension | 2.937 | 51.26% | 15.94% |
| Structure tensor | 2.079 | 70.11% | 8.06% |
| [Previous growth plus relaxation](point_compare.py) | 1.573 | 81.79% | 5.46% |
| **Grow and refit each ring** | **1.439** | **84.56%** | **3.97%** |
| Grow with seed adjustment | 1.644 | 79.46% | 4.83% |

For the second test we displaced the point by two voxels in both directions along its reference normal. These 160 simulated errors use the same scoring region as the 80 originals. With approximate starts, the correction helps on seven of the eight scrolls. With precise starts the fixed seed works better overall.

| Scroll | Exact, previous | Exact, new | ±2, previous | ±2, new | ±2, new with adjustment |
|---|---:|---:|---:|---:|---:|
| PHerc0125 | 68.50 | 72.57 | 57.73 | 59.25 | 65.09 |
| PHerc0175A | 90.51 | 93.54 | 73.67 | 72.63 | 78.17 |
| PHerc0358 | 93.25 | 91.11 | 81.47 | 83.69 | 77.79 |
| PHerc0483A | 78.76 | 78.97 | 62.08 | 68.29 | 74.45 |
| PHerc0800 | 91.10 | 89.82 | 72.52 | 67.93 | 72.31 |
| PHerc0846B | 75.07 | 86.61 | 60.37 | 62.88 | 64.53 |
| PHerc1203 | 82.71 | 85.48 | 68.62 | 76.89 | 77.29 |
| PHerc1545 | 74.42 | 78.38 | 61.07 | 60.83 | 67.87 |
| **Mean within two voxels (%)** | **81.79** | **84.56** | **67.19** | **69.05** | **72.19** |

Eleven cubes lack some outer context. All methods use zeros outside the [581 recorded blocks](results/point-blocks.csv). Restricting the calculation to the 69 complete cubes gives 82.41% → 84.74% for precise seeds and 68.17% → 73.34% for displaced seeds with adjustment. The median time for an exact start was 152 ms for the JavaScript solver under Node, excluding input and rendering.

[Per-request measurements](results/point-trials.csv) · [Adjusted seeds](results/point-snap.csv) · [Reference strips](results/point-grids.npz)

## How a ring grows

The [solver](point_trace.js) estimates the dominant gradient direction in a 43³ neighbourhood. Saturating large gradient weights limits the effect of very bright edges. It starts with nine controls and extrapolates one ring at a time. For each chord the [edge model](TRACING.md) reads CT from both ends, averaging over the two signs of the normal. A screened graph solve balances the predicted slopes and heights. A short spacing correction keeps the controls roughly eight voxels apart. After each pass the starting point is restored. Cubic subdivision produces the fine mesh.

The optional [seed model](point_train.py) predicts a signed distance from a 5 × 5 array of pooled intensity profiles. We drew 131,072 examples from 32 strips on 16 scrolls, perturbing both point and orientation. Selection used the smallest mean absolute error on 8,192 examples on PHerc0813 and PHerc1447 over 20 epochs. Epoch two reached 0.909 voxels. At inference we average eight rotations and two normal directions.

## Replay

Use Python 3.12, the repository requirements and Node.js 20 or later. The first evaluation downloads up to 1.14 GiB of uncompressed CT blocks plus metadata and verifies the SHA-256 digest of each block. The second run and the page builder use that cache. Use fresh output paths.

```sh
python -m pip install -r requirements.txt
python -m unittest test_point_trace
python point_compare.py chunks fixed.csv --fetch
python point_compare.py chunks adjusted.csv --snap
python point_pack.py gallery.html --cache chunks
python point_pack.py local.html
mkdir panels
python point_plate.py chunks panels
```

To retrain, build the [strips](REPRODUCE.md#source-grids) and install PyTorch. Run `python point_train.py strips chunks new-point.npz`. The [edge training procedure](TRACING.md) produces the other weights. [Data credits and licences](NOTICE.md#point-tracer).
