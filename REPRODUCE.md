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

## Native gaps and shape replay

```sh
python corpus.py atlas/data strips reproduction
python support.py atlas/data reproduction/edits.csv reproduction/support.csv
python workbench.py atlas/data reproduction reproduction/review.html
```

The corpus pass targets PHerc0800, where we found the enclosed missing regions. It uses the bundled bending weights. To verify a refit, compare `reproduction/bending.npy` with `bending.npy` using `numpy.testing.assert_allclose`. The edit file records **only** candidate inserts in the original ATLAS row/column order, with xyz in full-resolution scan voxels. Four-connected missing components touching the outside remain open.

For shape replay the 16 largest masks fitting a 44 by 108 box after rotating their longer axis horizontally are centred on the complete windows. Sorted test windows are assigned round-robin. The original shapes come from a test scroll. Only their binary outlines are transferred. The same unknown nodes are hidden from every method. The harmonic control uses the four-neighbour graph. The biharmonic control penalises squared discrete Laplacian with a 0.001 edge regulariser, also used in the learned model. Replay scores evaluate the estimates before geometric filtering, so rejection cannot improve the mean.

The solver uses a native-scale precision matrix estimated from affine residuals. Wider stencils were less accurate in early hole tests. The final stencil was chosen after checking six additional development masks. Treat the shape experiment as exploratory. The support search looks at the nearest published node in any other eligible PHerc0800 patch out to five voxels. A missing row in the support table means no match was found in that radius.

## Reference environment

Windows, Python 3.12, NumPy 2.5.3, SciPy 1.18.1, PyArrow 27.0.0, tifffile 2026.12.12, Zarr 3.4.2, urllib3 2.8.0, Pillow 13.0.0. Different numerical libraries can change the last digits. For exact comparison of a review export, pair the selection with the edit file used to generate that page.
