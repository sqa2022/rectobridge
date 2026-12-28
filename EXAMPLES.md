# Examples and downloads

Download an HTML example and open it in a browser. The viewer links points on the flattened surface to their positions in the scan.

[Trace a patch](#trace-a-patch) · [Unwrap a scan](#unwrap-a-scan) · [Join maps](#join-maps) · [Check a winding](#check-a-winding) · [Repair a mesh](REPAIR.md)

## Trace a patch

[Download the offline tracer](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/point-tracer.html) · [Open your own CT](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/point-local.html) · [See all eight scrolls and replay the tests](POINT.md)

Open the downloaded HTML file and click a fibre. The tracer grows a surface, shows it in three linked cuts and exports a candidate TIFXYZ mesh. In the first example, switch between **Previous fit** and **Current fit** to follow the bend in the lower right. Click the surface texture to find the same feature in the CT.

![A single seed and the three cuts through the resulting patch on PHerc0125](results/point-reader.png)

[Matched CT cuts and textures](POINT.md#eight-scrolls-at-the-same-scale) · [Eight-scroll test](TRACING.md#eight-scroll-test)

### Local tracing

- [Local tracing](MARCH.md) · [Follow the inner face](SKIN.md) · [Eight scans](results/skin.csv) · [Point-guided choices](results/march-anchor.csv)
- [Trace paper at a bend](INCLINE.md) · [Run automatically](incline_blocks.py) · [Start from a point](incline.py) · [Extend through an overlap](INCLINE.md#grow-through-an-overlap) · [115 local comparisons](results/face-growth.csv)
- [Trace a block on 25 more scans](TRANSFER.md) · [Export patches](incline_region.py) · [Pick a surface](incline_pick.py) · [Trace from one click](incline_mark.py) · [Comparison with First-pass Sheets](TRANSFER.md#seven-scans-in-common-with-first-pass-sheets)
- [Run the tracer](SURVEY.md) · [Five reference windows](results/box-trials.csv) · [26 regional results](results/survey-results.csv) · [28 end-to-end CT runs](results/direct-results.csv) · [Public benchmarks](SURVEY.md#a-comparison-with-two-public-tracers)
- [Three-view tracing](STAGGER.md) · [Eight scan comparisons](results/normal-rays.csv) · [Recovering hidden tiles](results/tile-next.csv) · [Choosing a continuation](FIBRES.md) · [Results by scan](STAGGER.md#the-same-728-strips-in-eight-volumes)
- [Find the writing face](FACE.md) · [Review the 140 cubes locally](face_book.py) · [Measure the changes](results/face-reach.csv)

### Trace from a grid of control points

[Open the offline sheet viewer](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x04412-y05107-z11818.html) · [Nine reconstructions](TRACING.md#nine-sparse-reconstructions) · [Run the tracer](TRACING.md) · [Seven published examples](TRACING.md#external-examples)

The viewer has three views of the same patch. Press **1** for a bicubic fit through 49 pins, **2** for the CT fit and **3** for the withheld trace. The arrows move through 36 registered XY sections. Click a fibre and mark a correction on the normal cut, or export a mesh.

![Matched surface texture and XY slices on the median and highest-error PHerc0800 patches.](results/lattice.png)

To fit the first example, install Python 3.12 and run these commands. The fit reads the required public CT chunks.

```sh
python -m pip install -r requirements.txt
python pin_demo.py first-sheet
python trace_check.py
```

Open `first-sheet/review.html` to inspect the surface.

## Unwrap a scan

- [Open the scroll desk](SCROLL_DESK.md) · [Build one scan](DESK_REPLAY.md#one-independent-scan) · [Registered surfaces](results/desk-layers.csv) · [Folds](results/desk-defects.csv) · [CT profiles](results/desk-fields.csv)
- [Trace and flatten two long strips](HELIX.md) · [Build the surfaces](helix.py) · [Flat coordinates](helix_flat.py) · [Check each winding](results/helix-alignment.csv) · [Erosion tests and turn disagreements](HELIX.md#where-the-strips-are-fragile)
- [Preserve 500 turns and extend their margins](RIM.md) · [Rebuild](RIM_REPLAY.md) · [Fibre tests](results/rim-paired.csv) · [Face checks](results/rim-faces.csv) · [11-scan atlas](results/atlas-scans.csv) · [Choosing a surface](RIM.md#choose-a-surface)
- [Unwrap a scan and follow the fibres](UNWRAPPING.md) · [Reproduce the reading room](UNROLL_REPLAY.md) · [Three scans](results/unroll-scans.csv) · [Hand-traced fibres](results/unroll-fibres.csv) · [Compare both geometries and inspect the five crossings](UNWRAPPING.md#five-crossings)
- [Full-height reconstruction](HEIGHT.md) · [37 windings](results/height-refined.csv) · [25 cuts](results/height-refined-seams.csv) · [65 long strips](results/reach.csv) · [Inspect changes of winding](HEIGHT.md#which-of-the-961-edges-need-attention-first)
- [Trace a full-width band](BANDS.md) · [Coverage by band](results/band-score.csv) · [Check 588 seams](results/band-probes.csv)
- [Cross a height boundary](TOWER.md) · [Select a continuous patch](tower_pick.py) · [Check the paper direction](DIRECTIONS.md)

### Trace from a mask

[Download 41 TIFXYZ patches](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/radial-vc3d.zip) · [Inspect the fibres and XY cuts offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/radial.html) · [Benchmark, all meshes and reproduction](RADIAL.md)

![Fibres and registered CT sections across three PHerc0139 windows](results/radial.jpg)

[AllSheets](https://github.com/JorisViaudQuantAI/allsheets/tree/c2194d303a7714ddd40ed2f695f99903c23b1347/benchmark) · [PHerc0139 comparisons](RADIAL.md#two-boxes-with-a-published-comparison)

## Join maps

- [Join a roll and inspect each bridge](JOIN_STACK.md) · [Assembly](join_roll.py) · [Missing-map tests](results/join-drop.csv) · [Placement on 279 pairs](results/join-intervals.csv)
- [Follow 274 seams in CT](JOIN_CT.md) · [Review tools](JOIN_CT.md#replay) · [Paired controls](results/join-ct-order.csv) · [Screened meshes](results/join-ct-screen.csv)
- [Join two windings](FLANKS.md) · [Make a crossing](join_window.py) · [279 eligible pairs](results/flanks.csv) · [837 windows](results/joined-windows.csv)
- [Assemble a stack of winding maps](CHAIN.md) · [Run the join](chain_run.py) · [Inspect the seams](chain_view.py) · [Missing-turn tests](results/chain-skip.csv)
- [Offline inspector](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/assembly.html) · [A 156.57 cm² candidate in TIFXYZ](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/roll-example.zip) · [Reproduce the joins](ASSEMBLY.md) · [3D checks](ASSEMBLY.md#what-survives-in-3d)

### Overlapping patches

[Download four pairs and their joined meshes](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/seam-examples.zip) · [Compare the seams on four scrolls](JOIN.md) · [Replay 434 pairs](JOIN.md#replay)

Choose the segment whose coordinates you want to keep. The [staggered fit](JOIN.md#align-the-actual-edge) extends **295 of 434 pairs** with global agreement and offers another **109** for local review. At 52,197 withheld positions near the seams, mean error falls from 0.247 to 0.174 cells. [Download the contact data](results/seam-contacts.npz).

### Tears and competing continuations

- [Rank the candidates](CONTINUATIONS.md) · [Panel results](results/selective.csv) · [Review provisional links](results/cut-review.csv)
- [Choose a continuation at several breaks](BATCH.md) · [All 17 panels](results/batch.csv) · [Broken-track tests](results/track-switches.csv)
- [Open the offline branch desk](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/fork.html) · [Compare 178 places or try your own](FORK.md)

## Check a winding

### Find the next sheet

[Try the model offline](ADJACENT.md#run-the-example) · [Download the interactive CT comparison](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/crossings.html) · [Get the training and test data](crossings/) · [Download 19 pairs of review meshes](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/review-patches.zip)

**[Edit a real candidate in your browser](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/trace-next.html)** · Download the HTML and open it locally. Follow a ridge in two directions, correct the proposed trace and export a TIFXYZ patch. The [W059 walkthrough](ADJACENT.md#follow-a-sheet-beyond-the-test-set) shows how to put the patch back into the full candidate.

![Textures and registered XY cuts on three pairs. Each model proposal sits between the first-ridge baseline and the reference.](results/next-xy.png)

[Step accuracy and the two-step walk](ADJACENT.md)

### Locate missing layers

Between W046 and W047 in PHerc0139, the scans show places with room for one intervening sheet, places with two and places where the registered sheets meet. We let the count change across the surface and searched all 36 consecutive pairs from W023 to W059.

[Download 29 candidate surfaces](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/gaps.zip) · [Inspect the grid and CT offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/gaps.html) · [Methods and reproduction](GAPS.md)

![Matched CT sections and surface textures at one- and two-layer locations](results/gap-views.png)

### Fit the intermediate sheets

Give the model two overlapping windings. It estimates how many sheets lie between them, places the surfaces in order and exports patches for review. [Try the W046–047 candidate offline](INFILL.md#run-the-example) or [inspect 208 axial cuts](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/infill.html).

![Three methods and the registered mesh on four target layers](results/infill.png)

[Layer counts and placement by target](INFILL.md)

### Resolve a crossing

[Open the stack offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/leaves.html) · [Get the eight meshes and ink maps](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/leaves-vc3d.zip) · [All eight comparisons and reproduction](LEAVES.md)

Choose **Show a crossing** in the downloaded reader. At this fold in PHerc0139, the two original surfaces switch places. Follow the white line from left to right. Fitting the eight sheets together puts it back outside the black line.

![A reversed pair in PHerc0139 and the same axial cut after joint fitting, alongside VOLUTA](results/leaves-crossing.jpg)

[Map comparisons on eight turns](LEAVES.md#how-often-do-the-surfaces-change-places)

### Repair a slip

[Inspect three locations offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/stitch.html) · [Download the TIFXYZ surfaces](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/stitch-vc3d.zip) · [Repair a different slip](STITCH.md)

Look at the dark gap in the lower left image. The gold trace leaves the paper. Anchoring both ends of the trace keeps the error in place. Allowing the upper edge to move one ridge over follows the paper around the bend.

![The same W047 texture window and CT plane before and after repair, compared with VOLUTA](results/stitch-start.jpg)

[W044–W049 seam report](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-8041655375) · [Full table, raw CT check and overlap](STITCH.md#six-windows)

### Trace through a fold

The [slope model](TRANSPORT.md) predicts how far a ridge rises between pairs of points. A single solve fits those differences while keeping every approved point fixed. Give it a traced edge or the rim of a gap.

[Trace two examples offline](TRANSPORT.md#run-the-example) · [Compare twelve sites in native CT](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/transport.html) · [144 additional requests](results/transport-paired.csv) · [80 public requests](results/transport-public.csv) · [Paired comparisons](TRANSPORT.md)

### Fit sparse controls

- [Try W059 offline](NATIVE.md#try-w059-offline) · [22 pairs of control grids and fits](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/native-grid.zip) · [Inspect 84 XY cuts](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/native-xy.html) · [Compare the fits](NATIVE.md)
- [Download four fitted windings and their controls](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/PHerc0139-w056-w059.zip) · [Inspect the CT](WINDINGS.md) · [Reproduce the results](WINDINGS.md#replay-the-four-windings)
- [Try two W059 extensions offline](WINDINGS.md#two-requests-at-one-site) · [Download the inputs](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/extension.zip) · [Compare all 80 public cases](results/recenter-requests.csv) · [Check 54 more requests](results/recenter-transfer.csv) · [Evaluation and training](WINDINGS.md#refining-a-phase-trace)

![Four paired reconstructions, each with native CT texture and an axial cut through the same region.](results/turns.png)

In W056, the orange line follows a neighbouring sheet. The phase fit in cyan recovers the traced layer. [Compare 21 consecutive XY cuts for each winding](WINDINGS.md#inspect-the-fits).

![Two W059 extensions and paired score changes across 18 windings](results/extensions.png)
