# How much of a winding can a sparse trace recover?

A tracer can see the right sheet on either side of a buckle and lose it in between. On PHerc0139, winding 56, the cubic interpolant crosses to another layer near z = 6794. The neighbouring layers form a repeating signal. Following the shift in that signal from one location to the next brings the surface back to the reference layer.

[Download four TIFXYZ fits and the corresponding inputs](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/PHerc0139-w056-w059.zip) · [Per-winding measurements](results/turns.csv) · [Code](winding.py)

## Inspect the fits

Download any winding in the first column and open the HTML file locally. Each file contains three matched CT views, a normal-error map and 21 XY sections. Click a texture to zoom all three columns together. Use the arrow keys to change z and **H** to see the CT without contours.

| Offline comparison | Controls | Hidden vertices | Checked area | Cubic 3D error | Phase 3D error | Local texture correlation |
|---|---:|---:|---:|---:|---:|---:|
| [W056](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/turns/0139_w056.html) | 2,251 | 135,735 | 50.45 cm² | 5.23 | 2.71 | .108 → .452 |
| [W057](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/turns/0139_w057.html) | 2,415 | 145,862 | 54.34 cm² | 5.43 | 2.68 | .414 → .759 |
| [W058](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/turns/0139_w058.html) | 2,363 | 142,585 | 53.24 cm² | 5.38 | 2.38 | .195 → .564 |
| [W059](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/turns/0139_w059.html) | 2,313 | 139,551 | 52.15 cm² | 5.69 | 2.66 | .215 → .532 |

![Four matched crops and overlaid CT sections](results/turns.png)

We used the Vesuvius Challenge team's four consecutive t2 registrations on the masked 9.362 µm scan, 20250728140407. The native grid interval is 20.50 voxels. Every eighth row and column yields controls roughly 1.54 mm apart. The control files contain **1.55% of the 601,067 valid reference positions**. We used one patch of W056 to choose the regularization and spacing, then kept the parameters fixed across the four windings. All four belong to one scroll.

The checked footprint is 210.18 of 220.62 cm² of existing reference geometry. It sums both triangles of each reference quad with four valid corners on both surfaces. The solver stops at the last supported control interval and leaves gaps where controls are missing. A further 33 predicted positions have no valid reference and are excluded from the error calculation. Reference-derived controls simulate accurate manual input. The time a tracer would need to place them remains an open question.

### Reading the measurements

* **3D error** is the mean Euclidean distance between corresponding grid vertices in voxels. Each hidden vertex has equal weight. The reduction is 52.0%.
* **Normal error** projects each difference onto the local reference normal. The mean fell from 5.10 to 2.16 voxels. The share within two voxels grew from **31.49% to 63.34%**. The share beyond six fell from **31.02% to 6.29%**. This last threshold highlights places to review. Layer spacing varies across the scan.
* **Texture correlation** measures agreement with the scan sampled along the reference surface. For each winding, we took the centre nearest the largest request in the benchmark below, breaking ties alphabetically. The same 49 × 49 vertex region on all three meshes gives a 9.21 mm square at 20 CT samples per cell. We subtract a Gaussian blur (σ = 12 pixels) before computing Pearson correlation. This column describes the four displayed crops only. Full-winding views use level 2 CT. Details and XY cuts use level 0.

### Following a layer

Both methods start with the same lattice and the same cubic surface. At each pin, the derivative comes from the valid neighbouring pins along its row or column. We use one-sided derivatives at ends of runs and average the two orders of interpolation.

At this pitch, a single edge is longer than a typical winding interval. Measuring just the end points can alias two different sheets. We split each edge into **four shorter steps**. At each station we sample three parallel profiles across the public m7 prediction and take a windowed Fourier coefficient at a 13-voxel period. The signed change in phase between consecutive stations gives a local height increment. Weak responses and abrupt changes carry less weight.

Two sparse linear solves reconcile those increments with the control positions. A curvature penalty suppresses kinks and a weak local term centres the surface on a response. The solver moves vertices along their normals and keeps the controls fixed. Damage, merged layers and large departures from the assumed period still cause drift. The error maps show where the recovered trace departs from the reference.

## Starting from an approved edge

The [RectoLocalScrollSolvers benchmark](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) asks a different question. Given only the approved part and the shape of a request, can a tracer fill a hole or extend the surface? We replayed all **80 requests** across 12 sites, including the 15.2 mm extensions. These public cases were used during development. The external columns below are the authors' published scores on the same requests.

| Request | Cases | Raw CT fit | Recto local | GrowPatch | Phase fit | GrowPatch + SurfNet |
|---|---:|---:|---:|---:|---:|---:|
| Fill | 28 | 71.63 | 86.47 | 84.24 | 89.25 | 92.18 |
| Extend | 28 | 71.02 | 71.30 | 81.82 | 81.21 | 82.70 |
| Context | 24 | 76.41 | 82.67 | 84.82 | 86.42 | 87.53 |
| All | 80 | 72.85 | 80.02 | 83.57 | **85.59** | 87.47 |

The phase solver reads the m7 prediction and the approved vertices. On a small enclosed hole (inradius ≤ 210 voxels), the whole rim supplies the starting surface. On larger or open requests, the solver advances a front from the approved cells. It compares profiles along the direction of travel, then reconciles phase changes across neighbouring edges. The CT-only model uses the same masks without m7. The upstream method codes are RF, G and GF4CmedK.

All 2,152,700 target positions enter their respective case scores. Requests can overlap. A case receives full credit within two voxels of the reference in the normal direction, tapering to zero at half the local winding interval. Lateral misses over three voxels also score zero. Mean zero-credit area fell from 17.00% for our raw CT fit to 7.86% for the phase fit. **21 of 80** phase fits have more than 10% zero-credit area, versus **9** for GrowPatch + SurfNet. Long free edges remain the hardest cases.

The phase fit beats GrowPatch on 45 of 80 requests and GrowPatch + SurfNet on 32. Resampling the 12 sites as groups gives mean differences of +2.02 points (95% interval −1.26 to +5.54) and −1.88 (−4.31 to +0.38), respectively. We resample sites 10,000 times, retain all cases in each sampled site and average across cases.

**Twelve corrections.** A separate assisted test selects the point farthest from approved or newly selected positions, repeated 12 times using only the masks. The reference supplies those 12 coordinates. A thin-plate displacement field moves the surface toward the edits, followed by another phase solve. We exclude the same 12 positions from both scores. Mean credit rises from 85.60 to 87.66 (+2.06 points, 95% interval +0.88 to +3.59). Corrections improve 56 requests. The count exceeding 10% zero-credit area stays at 21.

[Every case](results/benchmark.csv) · [Scoring code](review_score.py) · [Earlier seven examples](TRACING.md#external-examples)

The CPU evaluator uses the original 32-triangle closest-point test, coverage rule and credit function. A KD-tree finds the nearest centred float32 node. The original uses dense float32 products, which can break near ties differently. We ran both on the 80 raw CT fits. Case credit, coverage and zero-credit rates agreed on all 80 to the published four decimals.

## Replay the four windings

Use Python 3.11 or later. The [offline viewer](#inspect-the-fits) and the mesh archive work without a scan download. To fit the first winding from the archive, extract the ZIP into the working directory and run the following. The first fit reads m7 chunks from the Vesuvius public bucket and caches them locally.

```sh
python -m pip install -r requirements.txt
python winding.py PHerc0139_w056-pins.tifxyz my-w056.tifxyz
python check_phase.py
```

To generate the controls from the upstream traces, use a separate workspace for generated outputs. The scoring step is the only stage after extraction that reads the reference grids.

```sh
python -m pip install torch pyyaml
git clone https://github.com/nestorvfx/RectoLocalScrollSolvers.git comparison
git -C comparison checkout 54435f432b755469c4214105037507f667dd18f9
python windings.py comparison windings --download-only
python turn_test.py extract turns
python turn_test.py fit turns
python turn_test.py score turns
```

The following commands rebuild the CT panels, downloadable comparisons and TIFXYZ archive. They read several GB of scan data. The four volume regions, XY coordinates and contrast windows are shared across methods.

```sh
python turn_render.py turns panels
python turn_book.py turns panels rebuilt
```

To replay the 80 requests, use the pinned upstream checkout above. Use fresh output directories when changing a solver. The first command checks case names, origins, counts and the two supplied arrays against the upstream examples.

```sh
python windings.py comparison windings
python head_to_head.py predict comparison eighty --cache chunks --windings windings
python phase_test.py comparison phase --raw eighty --windings windings --table benchmark.csv
python head_to_head.py score comparison eighty --windings windings
```

For a single PHerc0139 request, pass the approved and target masks. If you have additional annotations, use a CSV with columns `row,col,x,y,z` as in the [pin workflow](TRACING.md).

```sh
python ripple.py sheet.tifxyz known.png area.png fit.tifxyz
python ripple.py fit.tifxyz known.png area.png edited.tifxyz --pins fixes.csv
```

[Licenses and credits](NOTICE.md) · [Return to RectoBridge](README.md)
