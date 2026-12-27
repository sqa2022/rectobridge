# Tracing a sheet

## Nine sparse reconstructions

Download an HTML file below and open it locally. Each file is about 4 MB and works offline. Press **1**, **2** or **3** for the spline, CT fit or reference, and **H** to switch the overlays off. Move through the XY cuts with the arrow keys. Each view uses the same 136 × 136 voxel cut as the other two methods, including the same centre. Dots show vertices within one voxel of that z plane.

| PHerc0800 patch | Spline error | CT error | CT error > 5 voxels |
|---|---:|---:|---:|
| [PHerc0800-x03634-y05888-z09522](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x03634-y05888-z09522.html) | 1.86 | 1.13 | 1.22% |
| [PHerc0800-x03646-y05876-z09515](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x03646-y05876-z09515.html) | 2.55 | 1.70 | 4.95% |
| [PHerc0800-x04320-y04338-z11823](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x04320-y04338-z11823.html) | 2.52 | 1.50 | 0.98% |
| [PHerc0800-x04330-y05963-z09498](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x04330-y05963-z09498.html) | 1.98 | 1.03 | 2.03% |
| [PHerc0800-x04375-y06689-z09514](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x04375-y06689-z09514.html) | 3.85 | 2.49 | 13.93% |
| [PHerc0800-x04386-y03563-z12588](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x04386-y03563-z12588.html) | 2.17 | 1.21 | 2.28% |
| [PHerc0800-x04389-y05110-z11817](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x04389-y05110-z11817.html) | 2.44 | 1.62 | 4.07% |
| [PHerc0800-x04412-y05107-z11818](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x04412-y05107-z11818.html) | 1.98 | 1.21 | 3.20% |
| [PHerc0800-x05971-y05847-z11810](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x05971-y05847-z11810.html) | 1.74 | 0.92 | 0.87% |
| **Mean** | **2.34** | **1.42** | **3.72%** |

Each row uses the largest inscribed square's centre on a PHerc0800 surface in the [repair gallery](GALLERY.md). Nine surfaces accommodate a 193 × 193 interior. At 8.64 µm per voxel and a nominal two-voxel step, each square spans about 3.32 mm. Neighbouring patches can overlap.

We kept every 32nd vertex along both axes, starting at the corner. This supplies 49 exact positions per grid. A bicubic spline through them initializes the surface. The CT model estimates slope and displacement along each chord of a coarser lattice. Two sparse linear solves propagate corrections between anchors. Cubic interpolation then transfers the corrections to the dense grid. All 49 pins stay fixed. [Results](results/sparse.csv) count only the **334,800 other positions**. These pins are sampled from finished meshes, so the experiment measures reconstruction from accurate inputs. A human may place pins differently.

### Make a correction

Try the first example below. The repository includes the [49-point inputs](results/pins.csv). The scan reader caches the blocks it needs and excludes the reserved upper third of competition scans.

```sh
python pin_demo.py original
```

Open `original/review.html`. Pick a row on the surface and click a layer in the bottom section. That cut follows the current CT fit at normal offsets from −18 to +18 voxels. Save the pins and place the downloaded CSV next to the script.

```sh
python pin_demo.py edited --pins PHerc0800-x03634-y05888-z09522-pins.csv
```

The result is `edited/corrected.tifxyz`. For another example pass the same `--id` in both calls. The viewer's mesh export always saves the selected fit. The saved correction file drives a separate solve. The reference view is available only in the nine prebuilt pages.

## Use a local scan

Use a registered uint8 Zarr array in z, y, x order, or an OME-Zarr group with that array at level 0. Coordinates are in x, y, z order at level 0. Choose fresh output folders. The sample seed below is for the PHerc0800 scan identified in [the data credits](NOTICE.md).

```sh
python tracer.py point scan.zarr patch.tifxyz --seed 3759 6052 9616 --radius 20
python tracer.py edge scan.zarr strip.tifxyz longer.tifxyz --steps 64
python tracer.py patch scan.zarr sheet.tifxyz grown.tifxyz --known known.png --area area.png
python anchors.py scan.zarr pins.tifxyz filled.tifxyz drape --stride 32
python anchors.py scan.zarr grown.tifxyz revised.tifxyz correct known.png area.png pins.csv
```

- **Point.** Choose an xyz on the intended sheet. A local structure tensor supplies the initial plane. The tracer grows the four sides in turn, then solves for a smooth correction to the slopes. Radius is in grid steps, divisible by four. Radius 20 gives 41 × 41 vertices at two-voxel spacing. Check the side and orientation before combining it with a larger mesh.
- **Edge.** Start from a native two-voxel mesh with a complete right edge, at least six columns deep. Every source coordinate is retained. The new columns sample CT in the local moving frame. Long extensions can leave the intended sheet.
- **Patch.** Give one PNG pixel per vertex. Nonzero means selected. The known and requested masks must be disjoint. Each request needs a connected boundary wide enough to estimate both tangents. Only known points and new trace cells are exported. Other cells remain blank. The code accepts isotropic pitches between two and six voxels. The comparison below uses 5.07.
- **Drape.** Supply a rectangular grid of at least 4 × 4 xyz pins. Stride is the number of output grid steps between neighbouring pins. Use a multiple of four. Output steps have a nominal length of two voxels.
- **Correct.** Use a complete proposal over the same two masks and a CSV headed `row,col,x,y,z`. Rows and columns are zero-based. The solver bends the existing trace to meet the new constraints and re-estimates the surrounding surface while locking all supplied positions.

## Eight-scroll test

The edge network has 37,763 parameters. Each input is a 12 × 19 CT section averaged across five lateral positions. The network estimates signed normal offsets at three places along the propagation direction. Running it with the normal reversed removes dependence on the sign convention. All inference uses NumPy and SciPy.

We sampled **524,288** perturbed profiles from 32 CT windows on 16 training scrolls. Model selection used 32,768 profiles on PHerc0813 and PHerc1447. The last-offset validation MAE was 0.916 voxels at epoch 10. No training or selection profiles came from either external comparison scroll or any of the eight test scrolls. We used some larger PHerc0800 patches during development. The eight-scroll experiment measures transfer across scrolls held out of network fitting.

| Input and metric | Straight | Tensor | Network | Network + joint fit |
|---|---:|---:|---:|---:|
| Single xyz, mean point-to-surface distance | 2.939 | 2.080 | 1.737 | **1.575** |
| Single xyz, within 2 voxels | 51.25% | 70.10% | 79.36% | **81.75%** |
| Eight columns, mean corresponding-vertex distance | 10.103 | 4.843 | **3.426** | — |
| Eight columns, within 2 voxels | 21.22% | 38.23% | **47.30%** | — |

Each row averages 80 windows equally, ten per test scroll in the [original split](REPRODUCE.md). For point growth we query 97,396 reference positions 8–40 voxels from the seed against the recovered surface sampled on a one-voxel grid. The point distance is one-way. It cannot penalize extra area. The joint fit improves on the tensor in 65 of 80 windows and on all eight scroll means.

Edge growth uses only columns 16–23. We score the following 64 columns at corresponding grid positions, 245,760 comparisons total. The tensor fits local image motion by least squares. The network improves 60 windows and seven scroll means. In 21.09% of positions the network still misses by more than five voxels. See [per-window results](results/growth.csv).

## External examples

We used the seven public examples in [RectoLocalScrollSolvers](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) to develop the masked tracer. The cases include **two** examples from its 80-case PHerc0139 benchmark and five PHerc0211 tasks. The first two PHerc0211 tasks contain the same target with different approved regions. These examples are a development comparison. They do not estimate performance on all 80 cases.

The tracer receives the supplied sheet, known mask, area and CT. It has no access to the evaluation arrays. We write each prediction to disk and load it again in a separate scoring process. The scorer checks that every approved coordinate is unchanged. It then uses the authors' closest-triangle routine and scoring function. A covered point gets full credit within two voxels and zero at half the local winding spacing. Uncovered points also get zero.

![Matched CT, scores and spatial breakdown of errors for seven published examples.](results/trace.png)

The mean was **86.28**. The best published method chosen separately for each example averaged 83.26. We compare with the maximum of all published methods per row, including fine-tuned variants. [Scores and baseline columns](results/examples.csv) come from the pinned checkout's score files and our own runs. The upper rim of the 3.8 mm extension provides enough context to recover much of its surface, but the lower left contains a large missed area. Adding a side boundary raises coverage from 78.15% to 93.72%.

### What would twelve more observations buy?

Starting from the same proposals, we repeatedly select the cell farthest in grid coordinates from all known points and earlier selections. We reveal the reference xyz at those twelve mask-selected sites, then exclude them from **both** scores. With these simulated corrections the seven-example mean rises from 86.30 to 92.15. The share receiving zero credit falls from 8.05% to 2.28%. In the hardest extension it falls from 28.76% to 10.09%. [Paired results](results/simulate.csv)

## Reproduce

Use Python 3.12. The first two checks use the release files and synthetic test scans.

```sh
python -m pip install -r requirements.txt
python trace_check.py
python -m unittest discover
```

For the training and eight-scroll experiments, follow the [pinned ATLAS download and strip extraction](REPRODUCE.md#source-grids). PyTorch is needed for training and external scoring. The recorded training run used PyTorch 2.8 on CPU with seed 711. To score another model, use the new weights as `edge.npz` in a separate checkout.

```sh
python -m pip install torch pyyaml
python edge_data.py strips chunks profiles
python learn_edge.py profiles trained.npz
python growth_test.py strips chunks growth.csv
python pin_test.py sparse atlas/data lattice-work chunks
python pin_review.py lattice-work lattice-pages --cache chunks
python lattice_plate.py plate.png
```

For the external cases, use a new output folder per model. The first step that reads each scan downloads registered CT chunks. `windings.py` reconstructs the published 80-case subset by replaying both upstream random sequences, checking all names, origins and cell counts and comparing coordinates, normals and masks on both distributed examples.

```sh
git clone https://github.com/nestorvfx/RectoLocalScrollSolvers.git comparison
git -C comparison checkout 54435f432b755469c4214105037507f667dd18f9
python head_to_head.py predict comparison seven --cache chunks
python head_to_head.py score comparison seven
python trace_plates.py comparison seven chunks trace.png
python pin_test.py simulate comparison seven chunks
python windings.py comparison windings
python head_to_head.py predict comparison eighty --cache chunks --windings windings
python head_to_head.py score comparison eighty --windings windings
```

[Data and license details](NOTICE.md) · [Band repair and gallery](README.md)
