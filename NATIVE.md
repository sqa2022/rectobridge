# Rebuild a winding from a sparse trace

On PHerc0139 a control point every eighth row and column leaves a gap of about 1.54 mm between controls. In the gap, a cubic surface can cross several sheets. The model follows the rise of the papyrus along each grid edge and solves for one surface through all the controls. It also suggests where to check the fit next.

**[Download the controls, fits and W059 offline input](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/native-grid.zip)** · [Open the CT comparison offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/native-xy.html) · [Per-winding results](results/native-grid.csv)

## Try W059 offline

Use Python 3.11 or 3.12 in the repository root. With the dependencies installed, the archive supplies everything this example reads from the scan. The model weights are in [native_grid.npz](native_grid.npz).

```sh
python -m pip install -r requirements.txt "torch>=2.6,<3"
python -m zipfile -e results/native-grid.zip example-grid
python native_grid.py example-grid/PHerc0139-w059-controls.tifxyz recovered.tifxyz --probes example-grid/w059-probes.npz --review locations.csv --budget 25
```

Open the output in VC3D with PHerc0139 scan 20250728140407. Each row of `locations.csv` gives the grid index, the estimated height, the current XYZ position and the unit normal used for the fit. Check the first few locations in the CT. To move a vertex to the closest point along its normal to a click at `p`, set its new height to `height + dot(p - xyz, n)`. Save just the corrected rows as `changes.csv` with columns `row,col,height`. Use zero-based indices. The height is relative to the cubic surface, in original voxels.

```sh
python native_grid.py example-grid/PHerc0139-w059-controls.tifxyz checked.tifxyz --probes example-grid/w059-probes.npz --edits changes.csv --review next.csv --budget 25
```

Corrections and original controls stay fixed while the solver refits the rest. Include earlier corrections in subsequent edit files. The next list skips the neighbourhood of each edited point. To fit a different control grid on this scan, omit `--probes` to sample m7. The tool expects the native t2 registration pitch of about 20.5 voxels before subsampling, then a control spacing of eight native intervals. Missing controls use −1 coordinates. Keep a new output directory for each fit.

## Check the geometry

We sampled the registered meshes on PHerc0139, built the rest of each surface from the sparse grid and m7, and compared it with the withheld vertices. W047–055 supplied the training examples. We used W056 for development. The 21 test windings are W023–040 and W057–059. Some were used to evaluate earlier methods in this repository.

The test meshes contain **35,109 controls and 2,103,572 scored vertices**. Fully supported quads cover **785.39 cm²** of the 826.78 cm² of existing registrations. The score omits controls, 117 unverified vertices and areas outside the supported grid. Area measures how much registered surface we could check. The meshes reconstruct existing traces.

| Fit | Mean 3D distance | Within 2 along normal | Over 6 along normal |
|---|---:|---:|---:|
| Cubic interpolation | 5.708 | 29.92% | 32.59% |
| [Phase fit](WINDINGS.md) | 2.571 | 65.05% | 5.60% |
| Learned rises | 2.335 | 71.09% | 4.58% |

With the same controls, the learned fit improved all three measurements over the phase fit on each of the 21 test windings.

Distances are in original voxels, 9.362 µm each. The last two columns use the absolute projection of the position error onto the normal of the reference mesh. The percentages pool all scored vertices. Neighbours on a sheet are correlated.

![Paired error maps for every winding in the archive](results/native-grid.png)

## Where would another click help?

The review queue smooths the predicted height uncertainty with a Gaussian of radius parameter σ = 1.65 cells and suppresses a five-cell square radius around each choice. For each winding we gave both policies one query per four initial controls, rounded down. The comparison policy applies the same smoothing and suppression to a seeded random field.

We simulated a click by projecting the reference point onto the draft normal and rounding the height to the nearest voxel. The solver received 8,769 usable corrections from the queue and 8,768 from the random policy. All three rows score exactly the same **2,086,082** vertices after removing every location requested by either policy.

| Fit | Mean 3D distance | Within 2 along normal | Over 6 along normal |
|---|---:|---:|---:|
| Before edits | 2.322 | 71.25% | 4.49% |
| Random locations | 2.275 | 72.19% | 4.19% |
| Review queue | 2.203 | 72.74% | 3.35% |

Compared with random locations, the queue reduced large errors on **all 21 windings** and improved the within-two rate on 19. W035 and W038 were the exceptions for the tighter threshold. This experiment measures the effect of accurate corrections. A timed tracing session would also measure how hard those points are to identify.

## Look at the same fibers

[Download the viewer](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/native-xy.html), open it locally and step through the cuts with the arrow keys. Press **H** to compare the underlying CT without the contours. All three columns use the same contrast window. Each location has 21 XY cuts spaced two voxels apart.

![Phase baseline, learned fit and reference in the original four CT windows](results/native-xy.png)

We kept the windows of the [earlier phase comparison](WINDINGS.md). Local texture correlation with the registered trace rose from .452 to .489 on W056, .759 to .796 on W057, .564 to .605 on W058 and .532 to .627 on W059. These correlations concern four fixed 9.21 mm squares. The 3D errors printed on the plate cover each full supported winding.

## Reproduce the study

The full run reads the [registered meshes](layers.py) and [m7 surface mask](ripple.py) from the Vesuvius Challenge archive. Keep the cache between runs. Only the last command needs raw CT. The compact W059 example above is the simplest check on a laptop.

```sh
python train_grid.py native-work retrained.npz
python grid_study.py native-work native-report.csv --export grids --phase turns
python grid_pack.py grids native-work figures
python grid_plates.py turns grids ct-panels native-report.csv figures
```

The study uses the shipped weights by default. Pass `--weights retrained.npz` to test the freshly trained model. The phase option runs the earlier solver and reuses saved fits when present. With that option omitted, the study runs just the cubic, learned and correction comparisons.

[The sampler](native_grid.py) counts m7 hits on five parallel rays at each of 57 depths from −28 to +28 voxels. Each vertex sees its own profile and those at its four edge midpoints, together with the support mask, control mask and four local bending measurements. The mask threshold is 0.2. The [training loss](train_grid.py) fits a signed height, rises one and two cells along each grid axis and a noise scale for each target. The loss has Student-t tails. Training uses nine winding grids and 2,750 AdamW steps on CPU.

At inference we average eight views with axis swaps, half turns and depth reversal. The sparse solve weights edge differences by their predicted precision and uses a weak absolute height term to limit drift. It eliminates every accepted height from the unknowns. Raw CT, full reference normals and full mesh errors enter the visualization and evaluation steps only.

[Data sources, changes and license](NOTICE.md) · [Model and solver tests](test_native_grid.py)
