# RectoBridge

RectoBridge traces papyrus in CT scans, joins fragments of the same winding and fills holes in damaged meshes. The tools run on a CPU. You can inspect the fit against the scan and export a TIFXYZ surface for Volume Cartographer.

| Starting point | Where to begin |
| --- | --- |
| A mesh with missing coordinates | [Repair a band or an irregular hole](#repair-an-existing-trace) |
| One traced winding | [Find the next sheet](#find-the-next-sheet) |
| Separate maps of a roll | [Join the maps and check the seams](#join-a-roll) |
| A scan or an M7 prediction | [Trace and flatten a surface](#unwrap-a-scan) |

[Offline examples and downloads](EXAMPLES.md) · [Run the repair demo](#try-it-on-a-laptop) · [Data sources](NOTICE.md)

## Repair an existing trace

RectoBridge follows the fibres on both sides of a gap and estimates the missing coordinates from the shape of the mesh and the local CT profiles.

| Original trace · 172,169 sampled pixels | All candidate fills · 219,466 sampled pixels |
|---|---|
| ![The original surface has a regular pattern of missing coordinates.](results/input-surface.png) | ![CT samples at the proposed coordinates reveal the fibre pattern.](results/candidate-surface.png) |

Black gaps mark missing coordinates. The right panel samples the same scan at the proposed coordinates, with contrast held fixed. [Inspect the 805 proposed fills on PHerc0800](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/scans/PHerc0800-x03168-y06355-z11806.html) in a browser.

We hid a 64-column strip in each of **80 CT windows from eight held-out scrolls**. The CT fit reduced mean vertex error from **2.54 to 1.76 voxels** against the best of four interpolation methods. Error fell in 70 of 80 windows and on average for every scroll.

[Compare the CT sections](results/ct.png) · [Review 37 surfaces](GALLERY.md) · [Repair methods and results](REPAIR.md) · [Reproduce the experiments](REPRODUCE.md)

<a name="repair-a-band"></a>
<a name="repair-irregular-holes"></a>
<a name="render-a-reviewed-surface"></a>
<a name="review-43-pherc0800-surfaces"></a>

[Repair a band](REPAIR.md#repair-a-band) · [Fill irregular holes](REPAIR.md#repair-irregular-holes) · [Review all 43 grids](REPAIR.md#review-43-pherc0800-surfaces) · [Render a surface](REPAIR.md#render-a-reviewed-surface)

## Find the next sheet

Starting with one winding, the model searches the M7 surface prediction for the next layer. It needs no seed on that layer. On PHerc0139 it located the next sheet within two voxels in **55.60%** of 1,948,873 attempts. Following the first ridge reached **49.39%**. The model improved on all 19 held-out pairs.

**[Edit a real candidate in your browser](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/trace-next.html)** · Download the HTML and open it locally. Follow a ridge in two directions, correct the proposed trace and export a TIFXYZ patch. The [W059 walkthrough](ADJACENT.md#follow-a-sheet-beyond-the-test-set) shows how to put the patch back into the full candidate.

## Join a roll

[Follow a fibre across a seam](STRIPS.md) takes separate winding grids from Sheetwalk or TurnLinks and writes an editable VC3D surface. On five scrolls, all 523 selected pairs followed the published winding order. [Choose a layer across a tear](CROSSINGS.md) uses the neighbouring sheets to rank possible continuations.

[RectoBridge Join](JOIN_STACK.md) matches edges of registered surfaces. Given 500 shuffled VOLUTA maps from five scans, it linked **354 maps into 36 strips**. All 318 links followed the published order. The longest strip connects 60 maps on PHercParis4.

[Inspect 274 seams in CT](JOIN_CT.md) to see how the sheet runs through a proposed join. For overlapping segments, [fit two patches](JOIN.md) or [assemble a group](ASSEMBLY.md).

## Unwrap a scan

[Explore 22 scans](PANELS.md) or [download the offline viewer](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/winding-index.html). Point to a spot on the flat page to find it in the roll. Each scan has an editable panel for VC3D.

[Following a winding through a gap](WINDING_FUSION.md) compares two surfaces at the same cut through a scan. Fitting one to the other raises the share of fibre samples within a quarter turn from 41.39% to 46.84% on PHerc1451 and from 50.13% to 56.12% on PHerc0332.

Start with an [M7 prediction](RIM.md#trace-directly-from-m7) to trace an ordered set of surfaces. The [largest connected strip on PHerc0139](HELIX.md) spans **22.94 turns** and covers **830.37 cm²**.

The [atlas](RIM.md#trace-directly-from-m7) contains 528 sections from 11 scans. The [scroll desk](SCROLL_DESK.md) links 1,362 registered VOLUTA maps to their underlying scans. [Build a reader for one scan](DESK_REPLAY.md#one-independent-scan) or [trace from a single click](POINT.md).

## Try it on a laptop

The bundled PHerc0125 example runs offline with Python 3.12 once the dependencies are installed.

```sh
python -m pip install -r requirements.txt
python demo.py demo
python check.py
python -m unittest -v
```

To compare the geometric fit with the CT fit, run `python demo.py ct-demo --ct`. This downloads the required scan chunks. Open `ct-demo/review.html` and use the arrow keys to step through the 48 rows.

## Credit and data terms

- [MIT](LICENSE) for the software. The original gap-repair grids, example coordinates and mesh review data derive from [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon (Qualzz20), MIT. See [credits](NOTICE.md).
- The PHerc0139 crossing dataset, step model, example, derived meshes and images follow [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Segment identifiers and credits are in [NOTICE.md](NOTICE.md).
- The CT comparisons, screenshot and CT views in the gallery are adapted from [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data) by Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al. (2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). These images use that same license. CT volumes remain at the original archive.
