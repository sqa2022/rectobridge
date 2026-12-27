# Eight leaves in one fold

[**Download the offline reader**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/leaves.html) · [**Eight TIFXYZ segments and ink maps**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/leaves-vc3d.zip) · [**Paired measurements**](results/leaf-rays.zip)

Open the HTML file locally and press **Show a crossing**. At Z 6996, T049 runs 16 voxels inside T048. Change **Trace** from Original to Joint fit. The two curves swap places. The outer one now sits 12 voxels beyond its neighbour. [VOLUTA v1.1](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac) puts the gap at 14.7. Toggle **Lines** to see the fibres underneath. Click either ink map to locate a stroke in the scan.

![Registered T049 fibres, ink and the CT section where T048 and T049 cross](results/leaves-crossing.jpg)

## How often do the surfaces change places?

The eight original charts come from [one unseeded M7 run](RADIAL.md). The charts trace the sheets separately. In this window the two worst neighbours change order at 1,909 of 21,684 positions where both exist. One further inversion occurs between T049 and T050. Fitting the whole stack together leaves **zero inversions**, including in the filled areas. The smallest fitted radial gap is 5.01 voxels. A stack can stay in order and still follow the wrong sheet, so we also checked each surface against the marked faces of VOLUTA.

| Turn | Chart | Reference rays | Original within 3 | Fit within 3 | Ink on original | Ink on fit | Combined |
|---|---:|---:|---:|---:|---:|---:|---:|
| T043 | 453 | 45,649 | 84.04% | 89.32% | .701 | .702 | .705 |
| T044 | 436 | 45,925 | 79.98% | 84.93% | .757 | .755 | .761 |
| T045 | 65 | 46,768 | 98.57% | 99.01% | .741 | .672 | .726 |
| T046 | 37 | 46,784 | 98.77% | 99.49% | .756 | .754 | .764 |
| T047 | 38 | 45,229 | 89.66% | 97.27% | .622 | .614 | .638 |
| T048 | 378 | 41,771 | 61.78% | 79.41% | .364 | .364 | .413 |
| T049 | 18 | 41,116 | 28.41% | 61.18% | .560 | .644 | .655 |
| T050 | 317 | 36,113 | 59.12% | 60.27% | .707 | .726 | .740 |
| **All** | | **349,355** | **76.37%** | **84.93%** | **.651** | **.654** | **.675** |

**Geometry.** The denominator is the set of rays that hit one unambiguous, mark-1 reference surface for that turn. A missing prediction counts as a miss. At a radial tolerance of three voxels, 266,793 hits become 296,711. Of 36,996 reference positions originally without support, 18,218 come back within that tolerance. At six voxels the overall rate moves from 83.92% to 93.68%. The 5.53 cm² in the archive includes all eight proposed surfaces. This is a development window on PHerc0139. We chose an area with CT coverage across neighbouring charts, assigned the turn order by geometry and inspected reference agreement while developing the fit. The solver reads the charts, M7 and CT alone.

**Ink.** The last three columns measure Pearson correlation against the corresponding Studio map on the same pixels in each row, averaged equally across turns. There are 323,277 paired positions. The improvement is concentrated on T048–050. The combined read loses .015 on T045. For T050, including the newly exposed region drops the combined score from .740 to .614. Check these regions against the CT before extending a trace.

**Turn identity.** Which of the eight published ink maps does each read resemble most? Using only positions supported by both reads and all eight reference maps, the original and the joint fit each match all eight turns. The smallest winning margin for the joint fit is .215 on T048. This checks identity over the window as a whole. It cannot rule out a local jump.

[Geometry counts](results/leaf-geometry.csv) · [Signed gaps](results/leaf-order.csv) · [Every ink pairing](results/leaf-matrix.csv) · [Common-pixel scores](results/leaf-scores.csv) · [Combined and expanded scores](results/leaf-blend.csv)

![Original Reader V5 result, combined read and Studio reference for all eight turns](results/leaves.jpg)

## From CT to a stack

1. Cut rows 463–543 and columns 107–172 out of the [archived charts](results/radial-scan.zip). The centre is XY (3050, 3500). One row advances 12 voxels in Z and one column advances 1/768 of a turn from positive Y towards positive X.
2. Fill missing nodes provisionally from their nearest neighbours. Fit all eight surfaces with robust penalties on displacement, slope, curvature and changes in the distance between neighbours. A one-sided penalty pushes apart any pair closer than six voxels. The grid is then subdivided threefold in both directions.
3. Along each ray, sample radii 1240–1739. Match strips of CT on adjacent rays with a displacement of up to six voxels and refine each minimum by quadratic interpolation. Alternate between measuring local slopes and integrating them with a cosine-transform Poisson solve. M7 and a CT edge term pull the fit towards the paper. The ordering penalty is soft. The exporter checks the result for remaining inversions.
4. Sample 21 layers at unit offsets along inward normals. Render a 960 by 910 slab per turn with the same physical smoothing for the normals before and after refinement. Keep points with at least 20 nonzero samples. Run [Reader V5](https://github.com/DomRusso2/reader-v5/tree/6b9b3d21120c688786dc6e27746963b84d508aae) once per slab, 384-pixel tiles with a quarter overlap. A separate orientation check on a pilot crop favoured this direction.
5. Where both surfaces agree to one voxel, the original contributes 75% of the combined ink value. That weight falls linearly to zero at four voxels. Missing original coverage leaves the fitted read alone. Turn off **Combine reads** to inspect the fit on its own.
6. For scoring, smooth the predictions with a 1.5-pixel Gaussian, take every fourth sample and erode the valid masks by four grid steps. Intersect each ray with both triangles of every candidate VOLUTA quad. Ignore multiple distinct hits. Sample Studio at four pixels per mesh node. Both the CT section and the mesh coordinates refer to the original 20250728140407 scan. Studio used a later reconstruction, 20261223220525, linked through VOLUTA's mesh coordinates.

These comparisons concern two unrollings of the same scroll. Both ink models have seen PHerc0139 material in training. Ink scores measure agreement between model outputs. A dark mark can also be a crack or a fibre. The [VOLUTA release notes](https://github.com/AndreasHad04/pherc139-unrolled#files) describe small areas of overlap at torn edges.

## Use the files

Unpack `leaves-vc3d.zip` in a scratch directory. The `segments` folders contain level-zero XYZ maps for a copy of the PHerc0139 volume package. The rows advance by four voxels. Column spacing depends on radius. Use the XYZ coordinates for physical measurements. Each `ink` folder contains the raw 16-bit joint prediction, the observed mask, original support on the mesh grid and two contrast-adjusted views. The views alone are mirrored left to right. See `source.json` for the grid transform.

To recheck the released numbers from the small arrays, install the repository requirements and run `python -m unittest test_leaves`. The [ray archive](results/leaf-rays.zip) contains one NumPy file per turn. The 241 × 196 arrays describe the full node grid, while the 240 × 228 maps are the ink scoring samples. The strict mask in the identity test is the intersection over all eight Studio maps and both reads.

## Reproduce from the volume

Run from the repository root in a clean Python environment. The manifest covers 492 files (681 MiB) including the published reference materials. The model adds about 123 MiB. The geometry fit and evaluation run on CPU.

```sh
python -m pip install -r requirements.txt
python leaf_fetch.py inputs --fetch
python leaf_fetch.py inputs
python leaf_bind.py inputs/cache inputs/m7 radii.npy
```

Install Reader V5 separately. The weights have SHA-256 `f0b95b10be83ffdfc92005646b268266768b5b466205a4969b3ea9554d8ef826`. Run the two passes in fresh output directories.

```sh
python -m pip install "git+https://github.com/DomRusso2/reader-v5.git@6b9b3d21120c688786dc6e27746963b84d508aae"
curl -fL https://huggingface.co/domenicor046/reader-v5/resolve/187f7bd61d9597a01e5e46740da8bcdc55d49b6c/reader-v5.pt -o reader-v5.pt
python leaves.py inputs/cache reader-v5.pt original
python leaves.py inputs/cache reader-v5.pt revised --fit radii.npy
python leaf_measure.py inputs/turns inputs/ink original revised radii.npy report
python leaf_book.py inputs/cache original revised report
python leaf_section.py inputs/cache original revised report
```

To read another chart, use `leaves.py --charts 37 --box 463 107 80 65` after the three positional arguments. The box is the starting row and column, then the number of row and column intervals. Provide the corresponding CT blocks. The joint solver's CLI and eight-way comparison reproduce this specific window. The underlying [solver](leaf_bind.py) accepts an ordered stack of aligned radii and paired CT and M7 profiles.

[Data credits and changes](NOTICE.md#eight-leaves) · [CC BY-NC 4.0 data](https://creativecommons.org/licenses/by-nc/4.0/) · [MIT software](LICENSE)
