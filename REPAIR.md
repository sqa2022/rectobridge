# Surface repair

Where the mesh already surrounds a gap, use its intact banks to infer missing coordinates, then check the candidate against the registered CT.

**[Try a PHerc0800 repair offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/scans/PHerc0800-x03511-y06775-z11793.html)** · [All 37 surfaces](GALLERY.md) · [Reproduce the experiments](REPRODUCE.md)

| Original trace · 172,169 sampled pixels | All candidate fills · 219,466 sampled pixels |
|---|---|
| ![The original surface has a regular pattern of missing coordinates.](results/input-surface.png) | ![CT samples at the proposed coordinates reveal the fibre pattern.](results/candidate-surface.png) |

On this [PHerc0800 patch](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/scans/PHerc0800-x03168-y06355-z11806.html), the solver proposes 805 fills. Both panels use the same contrast and retain the original samples. Across [37 overlapping grids](results/footprint.csv), accepting all proposals would add 282,641 sample locations (+3.56%).

### Review a repair

Open the downloaded HTML in a recent browser. The first gap covers 1,029 vertices. Press **H** to see the fibres without any marks. Switch between the surface and the two neighbouring depths, then check the XY section. Press **I** to include the gap and **Export TIFXYZ** to save a new segment. This example needs no Python installation or scan download.

![One proposed repair on PHerc0800 with its XY cross-section and the original and proposed vertices.](results/workshop.png)

## Recovery of a hidden 64-column strip

On **80 held-out CT windows from eight scrolls**, mean 3D vertex error fell from **2.54 to 1.76 voxels** relative to the best of four interpolation controls. The fraction of errors above five voxels fell from **14.36% to 7.14%**. The CT fit improved 70 of the 80 windows and reduced mean error on every test scroll.

Sampling the scan at the recovered coordinates also gives a closer match to the texture on the hidden trace. Mean absolute error on the 0–255 intensity scale fell from **19.95 to 13.69**. Average within-window correlation rose from **0.448 to 0.631**. [Per-window texture scores](results/texture.csv) · [Geometry scores](results/ct.csv)

![Native XY slices and surface samples for the same region under each fit, alongside the withheld trace.](results/xy.png)

The first eight rows use the fifth-ranked change in 3D error out of ten per scroll. The last row shows the largest regression. The XY slice at the centre of the withheld patch is identical across each triplet. Each dot lies within one voxel of that plane. The last three columns share the same contrast scale within each row. [See the same cases in sections along the local normals](results/ct.png).

## Run the PHerc0125 example

Python 3.12, CPU only. The bundled example contains the coordinates of one PHerc0125 strip. No scan download is needed for the geometric fit or for checking the scores.

```sh
python -m pip install -r requirements.txt
python demo.py demo
python check.py
python -m unittest -v
```

For the same example with CT, run `python demo.py ct-demo --ct`. It reads the required public chunks and writes an offline viewer to `ct-demo/review.html`. Step through the 48 rows with the arrow keys. Toggle the traces to see whether the fit follows a visible layer. Both demos write TIFXYZ segments, including a masked input and a separate segment for each fit. Use a new output path each time.

In this PHerc0125 example, mean vertex error is 1.91 voxels with geometry alone, 2.06 with CT and 3.31 with straight interpolation.

## Repair a band

```sh
python repair.py demo/masked repaired --rect 24 0 64 48
python repair.py my-surface retraced --rect 24 0 64 48 --volume scan.zarr --review section.html --replace
```

- The rectangle is `column row width height` in **grid nodes**, zero-based. The first command leaves every node outside that rectangle untouched. The second deliberately retraces the selection, including existing nodes.
- Use `--along y` for a vertical trace. Leave eight complete nodes on each end along the tracing direction. The geometric kernels cover gaps of 32, 64 or 96 nodes. The CT fit takes 64 nodes, about 1.1–1.2 mm at the resolutions tested.
- Input is a [TIFXYZ surface](https://github.com/ScrollPrize/villa/blob/main/lasagna/tifxyz_format.md) at two voxels per grid step, with scale [0.5, 0.5]. The local CT is a registered uint8 Zarr array in z, y, x order or an OME-Zarr group with level 0. Output is a new geometry-only segment. Masks are folded into coordinates and bounding boxes recomputed. Recompute any derived channels on the new mesh.

## Repair irregular holes

```sh
python holes.py my-surface proposed
python holes.py segments proposed-segments --batch
```

This second solver finds enclosed missing regions in a whole mesh. It leaves the outside contour open. The default limit is 2,048 nodes per component. It skips candidates with invalid coordinates, incident edge lengths outside 0.8–3.2 voxels or opposing triangle normals within an affected complete quad.

## Render a reviewed surface

```sh
python unroll.py my-reviewed-surface scan.zarr layers --radius 16
```

This samples a registered level-0 scan along the mesh normals. It writes 33 aligned 8-bit TIFFs, a coverage mask, a contrast-adjusted preview and the signed offsets in `layers.json`. The centre plane is `16.tif`. Check direction against the source mesh before using the stack for ink detection. The direction follows column tangent × row tangent and can change when the axes are swapped.

### Review 43 PHerc0800 surfaces

Of the 43 eligible PHerc0800 grids with enclosed holes, 37 passed the geometric filters for at least one repair. The solver proposed **47,809 vertices in 7,490 of 7,642 components**. Review the [coordinates](results/edits.csv) against the CT before merging them into the source mesh. [Component counts](results/candidates.json)

For a direct TIFXYZ export, pick one of the [37 scan views](GALLERY.md). For a geometry-only overview of all 43 grids, including the six where no repair passed the filters, use the following workflow.

1. Download and open the [self-contained review page](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/review.html). It works offline. Toggle individual proposals on the mesh or select a whole patch.
2. Blue marks the [7,932 vertices](results/support.csv) within two voxels of a published node on another patch. Use the CT to check which layer the nearby node belongs to.
3. Export the selection. With the [pinned ATLAS shards](REPRODUCE.md) in `atlas/data`, run the command below. Only selected components are inserted into fresh TIFXYZ segments.

```sh
python workbench.py atlas/data results reviewed --selection rectobridge-selection.json
```

## Fitting the surface

The geometry model learns a correction to a straight line from the seven visible offsets on each side at four transverse smoothing scales. The same weights act on X, Y and Z. Exchanging the banks reverses the correction.

The CT path starts from a cubic strip. It samples 48 voxels along each local normal, compares the profiles with templates estimated on both banks and sums over paths pinned to those banks. A tridiagonal solve then integrates the observed CT motion along the sheet. The solver keeps the learned in-plane coordinates and corrects the normal displacement.

The hole solver estimates the covariance of deviations from local affine maps in 985,160 training neighbourhoods. It symmetrises the model over rotations and reflections and solves for the unknown coordinates jointly.

## Vertex error in voxels

We trained on 17 ATLAS scrolls, selected the fit on three and evaluated on eight. Each error is the distance from a predicted vertex to its withheld ATLAS coordinate. For irregular gaps, we applied real hole outlines to complete grids so the missing coordinates were known.

| Gap | Test windows | Straight | Cubic | Smoothed cubic | Natural spline | Geometry | Geometry + CT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 nodes | 5,537 | 1.568 | 1.256 | 1.198 | 1.321 | **1.031** | — |
| 64 nodes | 5,537 | 3.344 | 2.709 | 2.591 | 2.957 | **2.293** | — |
| 96 nodes | 5,537 | 5.413 | 4.151 | 3.972 | 4.636 | **3.527** | — |
| 64 nodes, CT subset | 80 | 3.360 | 2.655 | 2.538 | 2.790 | 2.200 | **1.764** |

Lower is better. The first three rows reuse the same 5,537 patches. The CT subset contains ten windows per test scroll. Removing the final CT motion solve gives 1.889 voxels. [Geometry scores](results/geometry.csv) · [CT scores and ablations](results/ct.csv)

For irregular holes, 16 real PHerc0800 outlines were replayed on 5,537 complete test grids. Mean error was 0.582 voxels for harmonic interpolation, 0.297 for regularised biharmonic interpolation and 0.293 for the learned solver. [Mask replay scores](results/replay.csv)
