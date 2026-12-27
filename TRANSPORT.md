# Following the paper through a fold

A surface can be smooth, strongly supported by the scan and still be one sheet off. At a fold, a more useful question than “which ridge is closest?” is “how much does the **same** ridge rise between here and there?” RectoBridge learns those differences from traced papyrus. One sparse solve reconciles them across the patch and holds every accepted point fixed.

[Download the CT comparison](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/transport.html) and open it locally. Switch between the centre of the request and the patch where the two predictions disagree most. The slider steps through nine axial cuts. Toggle the white reference line to check where either method changes layers.

![Largest gain, lower median gain and largest loss on one extension per site. Each texture sits over its corresponding XY slice.](results/transport.png)

The image shows three of twelve sites on PHerc0139. Each site contributes its largest one-sided request, with ties broken by case ID. We sort these twelve by the difference in fixed-grid score and show the top, lower middle and bottom. The close-ups locate the largest mean absolute difference along the normal of the two estimates’ midpoint surface in a 15 × 15 neighbourhood away from the boundary. The scan has blank regions, so we require nonzero CT at 95% or more of the samples on each estimate. Choosing the crop uses neither the score nor the reference. The XY window is then centred on the corresponding reference vertex. Brightness is scaled jointly across the three texture samples. Each score covers the **entire** request. The viewer also includes all twelve centre crops.

On W059 L2, RectoBridge stays near the reference in the illustrated cut. Switch to the centre crop to see a point where both estimates switch layers. On W058 L0, the RectoBridge line follows the reference more closely in the illustrated cut but its full-request score is lower. Large parts of this last request lie in the masked region.

## Run the example

Use Python 3.11 or 3.12 on a CPU. The archive contains two masked TIFXYZ meshes on W059 and the necessary m7 blocks. After installing dependencies, both traces run offline. Open the resulting `short.tifxyz` and `long.tifxyz` folders in VC3D against PHerc0139 scan 20250728140407.

```sh
python -m pip install -r requirements.txt "torch>=2.6,<3"
python -m zipfile -e results/extension.zip example
python recenter_demo.py example predicted --transport
```

For a different request on this scan, use a fine grid near 5.1 voxels per cell. Give the solver only the approved points in the first mask and mark a connected region to trace in the second. Nonzero pixels select vertices. The solver reads the public m7 surface mask as needed. The default stops at the requested boundary. Add `--extra` to continue a short distance along open edges.

```sh
python transport.py sheet.tifxyz known.png area.png result.tifxyz --cache m7
```

## Test on eight additional windings

We used 48 disjoint sites on W024, 026, 028, 030, 032, 034, 036 and 038. Both models exclude those windings from training and validation. Each site is separate from the earlier transfer test and has three masks on the same crop. The [site list](results/paired-sites.csv), [generator](paired_cases.py) and fitted model are in [8276f82](https://github.com/sqa2022/rectobridge/tree/8276f82). Each mask hides a 112 × 112 square of the same cubic interpolation of the registered mesh. Inputs outside the visible strip, two strips or frame are set to −1. We rotate layouts through all four directions.

| Fixed boundary | Requests | Previous model | Papyrus Front | RectoBridge |
|---|---:|---:|---:|---:|
| One open side | 48 | 76.18 | 75.66 | **79.05** |
| Two opposite strips | 48 | 82.83 | 82.77 | **84.55** |
| Enclosed gap | 48 | 87.37 | 88.71 | 88.72 |
| All | 144 | 82.12 | 82.38 | **84.11** |

[Case scores and vertex counts](results/transport-paired.csv) · [Papyrus Front training split](https://github.com/phantom755/papyrus-front/blob/f726091decaf2c4d399ce1e45798fc1288355a28/DATA.md)

RectoBridge gained **1.72 points** over Papyrus Front with a fixed boundary, scoring higher on 91 of 144 requests and seven of eight winding means. The 95% paired bootstrap interval is +0.57 to +2.94. On all 1,806,336 masked positions, including repeated positions under different masks, the fraction covered within two voxels rose from 64.46% to 65.91%. W038 went the other way, 79.78 to 79.13. Enclosed gaps were effectively tied.

A mesh can earn credit past its last column by extending the surface. We also ran each method with its own margin policy. RectoBridge scored **84.55** against **83.35**, winning 85 requests and five winding means. The interval for the gain is −0.08 to +2.51. Mean zero-credit share fell from 7.63% to 6.59%. The CSV records the cost in added vertices. The previous model scored 82.12 without a margin.

## Public benchmark

We used the public cases for development. Both solvers read the same m7 tiles in separate runs. Our rerun of [Papyrus Front](https://github.com/phantom755/papyrus-front/tree/f726091decaf2c4d399ce1e45798fc1288355a28) reproduced all 80 of its [published scores](https://github.com/phantom755/papyrus-front/blob/f726091decaf2c4d399ce1e45798fc1288355a28/results/cases.csv) to two decimals with its margin enabled.

| 80 requests on W056–059 | Mean credit | Zero credit | Within 2 voxels | Requests with >10% zero credit |
|---|---:|---:|---:|---:|
| Previous model | 87.60 | 4.50% | 67.99% | 10 |
| Papyrus Front, fixed | 88.74 | 4.80% | 73.13% | 6 |
| RectoBridge, fixed | 90.19 | 3.49% | 71.83% | 8 |
| Papyrus Front, margin | 89.41 | 4.04% | **73.28%** | 6 |
| RectoBridge, margin | **90.59** | **3.05%** | 72.18% | **2** |

[All 80 comparisons](results/transport-public.csv) · [GrowPatch, SurfNet and phase baselines](WINDINGS.md)

With margins enabled, RectoBridge gave higher credit on 50 of 80 cases. It made fewer large errors while Papyrus Front placed more vertices within two voxels. The gain in mean credit is +1.18 points with a site bootstrap interval of −0.38 to +3.33. With fixed boundaries the gain is +1.45 [−0.27, +3.83]. Both studies use existing registrations of a single scroll.

### Scoring

The [CPU evaluator](review_score.py) uses the forward hidden-cell calculation in [RectoLocalScrollSolvers](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9). A KD-tree finds the closest candidate vertex. The upstream code tests its 32 nearby triangles. Tangential miss above three voxels gets zero. Normal errors through two voxels earn full credit, tapering linearly to zero at half the layer spacing. The public set uses each case’s spacing. The paired set uses 13 voxels. Zero credit includes uncovered positions. It is an error measure, not a count of identified sheet changes.

Scores, coverage and zero-credit rates are means over requests. The within-two rate pools target cells. We draw 10,000 paired bootstrap replicates, resampling whole windings in the additional study and whole sites on the public benchmark. Related masks stay together. There are only eight windings and twelve public sites.

## What the network predicts

1. [Trace from the boundary](ripple.py) using the phase of the m7 ridges and [repair strained edges](recenter.py).
2. Read 23 normal samples, two masks and three curvature features per vertex. A 98,218-parameter network predicts a signed height, the rise over one and five cells along each axis, and a noise scale for each prediction. The [training loss](train_transport.py) uses a Student t distribution with two degrees of freedom. Jittering the draft reindexes the profiles and shifts the targets together.
3. [Combine four orientations](transport.py) and raise the uncertainty where their predictions disagree. Fit heights to these measurements by weighted least squares. A long edge contributes only when its full path is inside the chart. The known points have zero displacement. A diagonal preconditioner keeps the conjugate gradient solve small.
4. Optionally continue beyond open sides by up to 7% of the linear request size, tapering near known points. This second pass preserves the interior exactly.

## Reproduce the comparison

The first two commands need only the release and its Python dependencies. Regenerating predictions also downloads mesh files and missing mask blocks. The public benchmark generates 80 requests. The additional study fetches eight registered meshes. Reuse the caches across runs.

```sh
python transport_eval.py paired results/transport-paired.csv --report-only
python transport_eval.py public results/transport-public.csv --report-only

git clone https://github.com/nestorvfx/RectoLocalScrollSolvers.git comparison
git -C comparison checkout 54435f432b755469c4214105037507f667dd18f9
python windings.py comparison windings
python transport_eval.py paired additional.csv
python transport_eval.py public public.csv
```

To run both methods, put Papyrus Front on the module path in the same shell. This requires rustc. The [adapter](front_control.py) supplies decoded tiles through its in-memory field interface. This keeps both methods on the same volume and avoids a second Zarr installation. On Windows PowerShell use `$env:PYTHONPATH=(Resolve-Path front-control).Path` in place of the export line.

```sh
git clone https://github.com/phantom755/papyrus-front.git front-control
git -C front-control checkout f726091decaf2c4d399ce1e45798fc1288355a28
python -m pip install "safetensors>=0.5,<1" requests
export PYTHONPATH="$PWD/front-control"
python -m papyrus_front.build --native --test
python transport_eval.py paired paired-both.csv --front
python transport_eval.py public public-both.csv --front
python transport_views.py figures
```

To retrain, prepare ten phase drafts on each of W047–055, then train the slope model on these 90 drafts. A second CPU run on the same files with PyTorch 2.8.0 reproduced all 68 saved arrays exactly.

```sh
python train_recenter.py training previous.npz
python train_transport.py training new.npz
python -m unittest test_transport
```

See [data sources and credits](NOTICE.md). The figures use the Vesuvius Challenge scan, registrations and surface predictions under CC BY-NC 4.0.
