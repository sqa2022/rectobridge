# Finding the next sheet from a single traced winding

A tracer following a bright ridge can land on the wrong layer where two sheets touch. The small dip near the right of the first CT section below shows such a jump. RectoBridge uses the shape of the ridges **and their continuity across neighbouring rays** to choose where the next sheet lies. It exports the regions to inspect first as a new TIFXYZ segment.

**[Open the offline CT comparison](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/crossings.html)** · [Download the W058 example](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/next-sheet.zip) · [Review meshes](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/review-patches.zip) · [Training and test pairs](crossings/)

To work on a proposal with no reference overlay, [try the W059 patch editor](#follow-a-sheet-beyond-the-test-set).

![Two examples of crossing a winding. The top row shows recovery from a jump. In the lower row the target largely leaves the masked scan.](results/adjacent.png)

Open the downloaded HTML file and click either error map. The cursor selects a source vertex and the corresponding CT strip. Toggle **First ridge**, **Model** or **Reference** to inspect each path. The bottom example shows how unreliable a proposal can become when the target passes into the dark masked region. Here the tracer should stop. Each of the two 49 × 49 crops uses the same source coordinates as the [sparse winding experiment](WINDINGS.md#inspect-the-fits). The 98 sections use level-0 CT, resampled along the source normals.

## Run the example

Use Python 3.12 with NumPy, SciPy and PyTorch. We ran the CPU build of PyTorch 2.8.0. From the repository root, run the following after installing dependencies. All the example data is in the checkout.

```sh
python -m pip install -r requirements.txt torch
python -m zipfile -e results/next-sheet.zip example-w058
python adjacent.py example-w058/w058.tifxyz review-w059.tifxyz --profiles example-w058/w058-m7.npz --keep 0.25
```

The 3.2 MiB archive contains the W058 coordinates and counts from the m7 surface prediction. There are no W059 coordinates in it. The source grid fixes orientation and sampling locations. For another PHerc0139 t2 grid, omit `--profiles` to read m7 from the public archive or specify a new path to cache the counts. This uses the native grid interval of 20.50 voxels on scan 20250728140407 (9.362 µm).

The output directory has new x, y and z TIFF planes, metadata and a separate float `priority.tif` in source grid coordinates. Compare the proposed patches with the registered scan in VC3D. Preserve the original segment. A value of −1 marks a missing vertex. Larger priority values mark better places to inspect first. Priority ranks are relative to the winding.

**Orientation matters.** The positive direction is column tangent crossed with row tangent, as in the released registrations. Running on a flipped grid changes the side. The sampling pitch, sensor, direction and layer spacing are specific to these registrations.

## How much can a tracer keep?

The [mesh archive](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/review-patches.zip) contains two alternatives for each of the 19 test sources. Choose one per source. We rank vertices using the model alone, break edges longer than 41 voxels by removing their endpoints, then drop vertices that belong to no complete quad. All counts below refer to the resulting files.

| Export | Vertices | Source footprint | Within 2 voxels, all exported | Over 6 voxels, verified hits |
|---|---:|---:|---:|---:|
| Highest quarter | 460,016 | 141.67 cm² | 78.85% | 3.68% |
| Highest half (default) | 947,724 | 311.04 cm² | 72.78% | 5.53% |

The two exports overlap. Area sums source triangles from complete retained quads, out of 715.45 cm² of eligible source geometry. All these locations have existing source traces. The test measures transfer into another winding. [Per-file measurements](results/patches.csv)

## Whole-winding results

We fitted the model on nine transitions from W047 through W056. We developed the method on W056 → W057. The 19 test transitions run from W023 to W040 and W057 to W059. No test target entered training or model selection. All 31 windings are from PHerc0139. The test measures transfer within this scroll, conditional on the released m7 prediction. W057 is the development target and a test source. The 17 transitions from W023 through W040 share no registration with either training or development. On those alone the share within two voxels rises from 48.77% to 54.85%.

| Method | Within 2, all attempts ↑ | Within 2, hits ↑ | Over 6, hits ↓ | Capped mean error ↓ |
|---|---:|---:|---:|---:|
| Constant 13 voxels | 22.13% | 24.02% | 39.94% | 6.64 |
| First ridge | 49.39% | 53.61% | 21.82% | 4.68 |
| First ridge with 3 × 3 median | 46.89% | 50.90% | 21.27% | 4.65 |
| RectoBridge | **55.60%** | **60.36%** | **13.76%** | **3.80** |

RectoBridge has more hits within two voxels than all three baselines on every test transition. Against the first ridge it adds **121,065** such points. On rays with a reference hit, errors above six voxels fell from 391,669 to 246,992. This threshold highlights places to inspect for layer jumps. [All 304 rows including results before mesh cleanup](results/crossings.csv)

* For each source vertex at least two grid steps inside the mask we cast a 45-voxel normal segment. The first positive intersection with the independently registered target defines a hit. We found 1,795,303 hits among 1,948,873 attempts. Missing coverage, steep folds and large separations can all leave a ray without a hit. W034 → W035 has only 48.7% reference coverage.
* The first column counts **every attempt**, including unmatched rays, in the denominator. The next two columns use only rays with hits. The final column caps absolute distance error at 15 voxels, charging 15 for no hit. Point counts are pooled. Neighbouring positions share scan content.
* Our first-ridge baseline smooths the profile with σ = 0.92 voxels and finds the source ridge near zero. It takes the first distinct peak above 0.21 at least six samples past that ridge and four past the origin, falling back to 13. The median baseline fills absent neighbours from the nearest valid vertex before filtering. These are reproducible local baselines. The [80-case GrowPatch comparison](WINDINGS.md#starting-from-an-approved-edge) measures a separate task, extending an edge within the same layer.
* The confidence subsets in the CSV use the **same model-selected rays for every method**. At the top quarter, before mesh cleanup, the model scores 78.38% and the first ridge 74.52%. A large part of the gain over tracing the full winding comes from finding easier regions.

## CT texture and axial sections

![Matched level-0 texture and axial section on W030, W057 and W058, with the nearest ridge, model and projected registration side by side.](results/next-xy.png)

For each of W030, W057 and W058 we chose the complete 49 × 49 source window with the largest mean priority. The centres in source row and column are (96, 142), (107, 300) and (140, 310). Every ray in these windows hit a reference triangle. We projected each distance onto its source normal, sampled the CT at 20 pixels per edge and subtracted a Gaussian blur with σ = 12 pixels. Pearson correlation with the registered texture changed from .565 to .734, .772 to .855 and .853 to .814. The third crop favours the first ridge. The figure shows a central band of each texture and a shared XY section at the centre of the model proposal.

## What happens after a second step?

We started with only the 2,415 controls from the [W057 phase fit](WINDINGS.md). With the normals of that fit held fixed, we estimated W058 and moved the sampling window by the predicted distance rounded to the nearest voxel. We then used the same model again to reach W059. Both target surfaces stayed hidden until scoring. The second step ranks points by the product of the two local scores before spatial pooling.

| Target | Model within 2 | First ridge within 2 | Model within 2 on top quarter | Model over 6 among hits |
|---|---:|---:|---:|---:|
| W058 | 61.72% | 52.66% | 88.17% | 10.66% |
| W059 | 56.15% | 47.43% | 85.77% | 19.91% |

Each row covers the same 144,873 rays before cleanup. The second target uses a 90-voxel range. The rise in large errors makes inspection especially important after the first step. [All results](results/two-steps.csv)

```sh
python -m zipfile -e results/PHerc0139-w056-w059.zip four
python two_steps.py four/PHerc0139_w057-fit.tifxyz walk --profiles results/w057-two-steps.npz
```

Add `--score walk.csv` to fetch W058 and W059 for scoring after export. To start from the control lattice itself, first run [winding.py](WINDINGS.md#replay-the-four-windings) on the W057 pins, then pass the new fit and a fresh profile path to `two_steps.py`.

## Follow a sheet beyond the test set

**[Download the offline editor](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/trace-next.html)** · [Get the full candidate, source and m7 samples](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/from-w059.zip)

W059 is the last registered winding in this study. Starting there, the model proposes 34,161 vertices over 10.40 cm² of source footprint after retaining the highest quarter and cleaning the mesh. There is no reference score for this step. The area measures where a tracer can start checking the scan. It is excluded from the benchmark above.

![The editor opens on a low-priority gap in a promising patch. The gold line traces the source. The lower line follows the proposed neighbour.](results/editor.png)

1. Open the HTML file locally. It includes all 98 CT sections, with no server or installation. The initial 49 × 49 window has the highest mean model priority among complete windows. The cursor starts at source row 312, column 398, where the rank filter leaves a gap. Switch to **Column** to check this point from the other direction. Hide **Overlay** for an unobstructed view.
2. Use **Pin point** to keep a location or click the CT to move it along its normal. Drag along a ridge to trace several points. **Undo** reverses the whole stroke. Use **Omit point** where the two cuts disagree. The texture shows the original proposal and the mask tracks current edits.
3. **Export TIFXYZ** saves a ZIP with the cropped segment, selection record and credits. The initial filter keeps 2,122 points in this window after cleanup. The rank slider changes the filter inside the window. Manual changes take precedence, subject to the same 41-voxel edge limit and complete-quad check.
4. To put the edited patch back in the full candidate, save the exported ZIP as `edit.zip` and run the following from the checkout. This replaces the whole 49 × 49 window, including omissions, checks the geometry against W059 and cleans the seam. Output goes to a fresh directory.

```sh
python -m zipfile -e results/from-w059.zip example59
python merge_edit.py example59/w059.tifxyz example59/from-w059-candidate.tifxyz edit.zip updated.tifxyz
```

The first command below reproduces the full proposal offline. The second builds a new editor from the public PHerc0139 CT archive, fetching uncached chunks. Pass `--centre ROW COL` to choose a different complete window, using zero-based source coordinates. For another winding in [the manifest](layers.py), change `--source`, select a fresh profile path and pass the same winding number to `merge_edit.py --winding`.

```sh
python adjacent.py example59/w059.tifxyz fresh.tifxyz --profiles example59/w059-m7.npz --keep 0.25
python patch_editor.py trace.html --source 59 --profiles example59/w059-m7.npz --archive from-w059.zip
```

## Reuse the 29 training and evaluation pairs

[Download the arrays](crossings/) · [Source manifest](layers.py) · [Intersection code](crossings.py) · [CPU weights](step.npz) · [Training loop](train_step.py)

There are **3,236,907** sampled locations with **2,939,975** finite distances. Each NPZ has three arrays, ordered by the true entries of the row-major `mask`.

| Field | Meaning |
|---|---|
| `mask` | Boolean source grid identifying valid probes |
| `counts` | N × 65 bytes, the number of positive m7 samples on nine parallel rays at each offset from −19 through +45 |
| `depth` | N float32 distances in voxels. Positive infinity denotes no supported hit |

The source normal comes from smoothed tangents. Each probe averages a 3 × 3 stencil at four-voxel spacing in the tangent plane. Triangle and segment bounding balls prune impossible pairs before exact ray tests. The scorer excludes quads with missing corners, sides longer than two pitches or a long diagonal spanning a tear.

The 93,838-parameter network combines local profiles, neighbouring features and a half-resolution branch. It predicts one bin per voxel plus an unmatched class. We use the densest five-bin interval, refine the centre with a local weighted mean and pool a quarter of the ranking signal from nearby vertices. The unmatched training loss has weight 0.35 because some targets end earlier than their source. No target vertices or absolute positions enter the predictor.

Run the following in the checkout to check the saved archives, recompute the scores from the arrays and retrain from scratch. These operations work offline after dependency installation.

```sh
python check_layers.py
python layer_test.py my-scores.csv
python train_step.py my-step.npz
python layer_test.py retrained.csv --weights my-step.npz
python -m unittest discover
```

To reconstruct the examples from the public Vesuvius archive, the following steps download the source and target registrations, m7 chunks and CT crops. Budget several GB. Omit `--source 58` to regenerate all 29 pairs. Use fresh output folders when switching models.

```sh
python layers.py rebuilt --source 58
python layer_test.py one.csv --source 58 --data rebuilt
python layer_test.py review.csv --meshes review
python layer_slices.py cuts
python layer_book.py figures --cuts cuts --reviews review
python layer_texture.py cuts figures/next-xy.png
```

[Data credits and licenses](NOTICE.md) · [All RectoBridge workflows](README.md)
