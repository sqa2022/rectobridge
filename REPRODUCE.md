# Reproducing the measurements

Use Python 3.12 and install `requirements.txt`. From a clean checkout, `python check.py` reads the per-patch CSV files, checks membership and reports every method without a network connection. To retrain, allow about 15 GB for inputs and intermediate files. Run these commands from the repository root.

## Source grids

Use the Hugging Face CLI (`python -m pip install huggingface_hub`) to download the 18 Parquet shards at the pinned revision. Use fresh folders for a new revision.

```sh
hf download Qualzz20/ATLAS-15k --repo-type dataset --revision fabd0c5496d5584a5f4c5783ee60d471198e182f --include "data/*.parquet" --local-dir atlas
python atlas.py atlas/data strips
python fit.py strips reproduction --widths 64 32 96
python prior.py strips reproduction/bending.npy
```

Of 14,678 ATLAS surfaces, 1,810 have the 3D Ink eligibility flag set to false. Another 25 do not support a complete 48 by 112 window along the selected axis. The last bit of SHA-256 of the patch ID chooses whether to transpose. The extraction uses the complete window nearest the centre in index space, with row-major tie breaking. Neither CT contrast nor a repair score enters that choice.

The split is in [atlas.py](atlas.py). No scroll appears in two groups. The 4,478 training windows provide 214,944 profiles per tested width. The 2,828 development windows determine ridge strength by mean 3D error. The 5,537 test windows have 48 rows each. The 64-node evaluation therefore masks 17,009,664 vertices. The three widths share their centres. The training run writes the full window index to `reproduction/index.json`.

For each width, the two banks each contain eight visible nodes. The cubic uses endpoint slopes measured across seven steps. The smoothed control smooths the cubic correction across rows with a Gaussian of standard deviation six. The natural spline uses all 16 bank samples. No estimator receives coordinates inside the gap. Scoring uses mean Euclidean distance in level-0 voxels. The threshold columns are fractions. A patch p95 is a percentile within a patch, not a pooled percentile.

## Matched CT experiment

```sh
python prepare.py --count 10 --scroll PHerc0125 PHerc0175A PHerc0358 PHerc0483A PHerc0800 PHerc0846B PHerc1203 PHerc1545
python ct_test.py ribbons reproduction/ct.csv --weights reproduction/bridge.npz
python plates.py ribbons reproduction/ct.csv reproduction/ct.png
python texture.py ribbons reproduction/texture.csv
python xy.py ribbons reproduction/ct.csv reproduction/xy.png
```

This fetches only the Zarr chunks needed for the sampled windows. For the 13 competition volumes, the reader discards any chunk crossing into the upper reserved third. The dataset flag covers surface points. The crop check also covers surrounding CT. The checked-in evaluation uses the first ten patch IDs ranked by SHA-256 on each test scroll. All 80 had eligible CT bounds. Keep the scan cache local.

The solver takes 8 + 64 + 8 grid columns. It samples a curvilinear corridor at offsets −24 to +23 voxels from the cubic. Trilinear CT samples are cached in float16. Cross-correlation uses a 13-voxel template with transverse smoothing. The path model uses a 0.5-voxel transition scale. It combines both directions before four flow updates. The validation split and development examples informed the profile parameters. To replay the 12 validation cases, run the following.

```sh
python prepare.py --count 4 --scroll PHerc0139 PHerc0813 PHerc1447
python ct_test.py ribbons reproduction/validation.csv --count 4 --validation
```

The eight scroll means below give the comparison in [ct.csv](results/ct.csv). The `mean_normal` column projects error onto local reference normals. The `reversed` column counts estimated normals whose dot product with the reference normal is non-positive. It is a fraction of vertices, not a sheet identity test. Inspect a proposal before accepting it. Local gradients can be ambiguous, especially where sheets touch.

| Scroll | Smoothed cubic | CT fit |
|---|---:|---:|
| PHerc0125 | 2.35 | 1.82 |
| PHerc0175A | 2.99 | 1.80 |
| PHerc0358 | 1.85 | 1.23 |
| PHerc0483A | 3.00 | 2.25 |
| PHerc0800 | 2.15 | 1.47 |
| PHerc0846B | 2.56 | 1.77 |
| PHerc1203 | 2.93 | 1.70 |
| PHerc1545 | 2.47 | 2.08 |

### CT at the predicted coordinates

The texture check reuses the same 80 masked inputs and the published weights. It samples the original level-0 volume by trilinear interpolation at each method's 3D coordinates and at the withheld coordinates, independently of the 2D plots. At each of the 3,072 positions per window, the target is the intensity sampled on the withheld trace. We report mean absolute error on the raw 0–255 scale and Pearson correlation within each window. Each window receives equal weight. All seven methods use the same points. No contrast transform enters either score.

| Fit | 3D error | Intensity MAE | Correlation |
|---|---:|---:|---:|
| Smoothed cubic | 2.538 | 19.95 | 0.448 |
| Geometry | 2.200 | 19.71 | 0.480 |
| Profile matching | 1.889 | 13.09 | 0.636 |
| Profile matching and motion | 1.764 | 13.69 | 0.631 |

The motion step gives the smallest distance to the reference geometry. The profile-only fit preserves slightly more of the reference intensity. Against smoothed cubic, the full fit has lower intensity error in 70 windows and higher correlation in 71. This measures rendering fidelity on the same scan used to estimate the surface. Reading ink would require a separate test with ink labels.

For the XY comparison the slice goes through the nearest integer z at reference row 24 and column 32, zero-based. Each panel spans 112 × 112 voxels. A single XY slice does not establish sheet identity throughout a patch.

## Native gaps and shape replay

```sh
python corpus.py atlas/data strips reproduction
python support.py atlas/data reproduction/edits.csv reproduction/support.csv
python workbench.py atlas/data reproduction reproduction/review.html
python field.py atlas/data reproduction reproduction/scans
```

The corpus pass targets PHerc0800, where we found the enclosed missing regions. It uses the bundled bending weights. To verify a refit, compare `reproduction/bending.npy` with `bending.npy` using `numpy.testing.assert_allclose`. The edit file records **only** candidate inserts in the original ATLAS row/column order, with xyz in full-resolution scan voxels. Four-connected missing components touching the outside remain open.

The last command builds the [offline CT views](GALLERY.md). Add `--patch PHerc0800-x03511-y06775-z11793` for just the example. Allow about 2.4 GB for the additional CT cache for all 37 views. Only accepted geometric proposals receive sections. Each uses the nearest proposed vertex to its centroid in grid coordinates. The 96 × 96 cut is centred on the rounded xyz of that vertex. Each cut uses its own 1st and 99th intensity percentiles. The three rendered layers share a contrast range. The WebP previews serve visual review only. Float32 coordinates are packed losslessly. Export unpacks the coordinates, resets unselected candidates to the missing sentinel, recomputes the bounds and writes three single-strip TIFFs plus metadata. The exported ZIP also contains the selected component IDs and MIT terms.

Run `python footprint.py atlas/data reproduction reproduction` for the sample counts and the two views on the front page. Each grid edge contributes a midpoint if both ends are valid. Cell centres require four valid corners, and each sampled point needs a defined local normal. The counts describe available pixels per grid and include overlaps. The example was selected for its conspicuous grid of missing samples. It gains 27.47% compared with 3.56% pooled over all 37 grids. There is no ground truth inside these gaps.

Run `python -m unittest -v` for the offline checks. The ZIP round-trip test runs the browser writer under Node.js 20+ and reads the TIFFs back with the Python mesh reader. Other tests need only Python and the listed packages.

For shape replay the 16 largest masks fitting a 44 by 108 box after rotating their longer axis horizontally are centred on the complete windows. Sorted test windows are assigned round-robin. The original shapes come from a test scroll. Only their binary outlines are transferred. The same unknown nodes are hidden from every method. The harmonic control uses the four-neighbour graph. The biharmonic control penalises squared discrete Laplacian with a 0.001 edge regulariser, also used in the learned model. Replay scores evaluate the estimates before geometric filtering, so rejection cannot improve the mean.

The solver uses a native-scale precision matrix estimated from affine residuals. Wider stencils were less accurate in early hole tests. The final stencil was chosen after checking six additional development masks. Treat the shape experiment as exploratory. The support search looks at the nearest published node in any other eligible PHerc0800 patch out to five voxels. A missing row in the support table means no match was found in that radius.

## Reference environment

Windows, Python 3.12, NumPy 2.5.3, SciPy 1.18.1, PyArrow 27.0.0, tifffile 2026.12.12, Zarr 3.4.2, urllib3 2.8.0, Pillow 13.0.0. Different numerical libraries can change the last digits. For exact comparison of a review export, pair the selection with the edit file used to generate that page.
