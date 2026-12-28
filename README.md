# RectoBridge

**[Follow 274 seams in CT](JOIN_CT.md)** · [Review tools](JOIN_CT.md#replay) · [Paired controls](results/join-ct-order.csv) · [Screened meshes](results/join-ct-screen.csv)

The CT review samples 12,657 bridges on four scans. It flags 901 of 944 distance-only pairs inconsistent with map order and 52 of 297 consecutive pairs. The optional screened export keeps 268 seams. Open the local reader to compare landings, follow the long sections and inspect individual crossings.

**[Join a roll and inspect each bridge](JOIN_STACK.md)** · [Assembly](join_roll.py) · [Missing-map tests](results/join-drop.csv) · [Placement on 279 pairs](results/join-intervals.csv)

Join reconnects 354 registered VOLUTA maps into 36 strips across five scans. Each bridge connects original vertices with traceable addresses. On the separate Winding Join interval test the median of pair medians falls from 0.07033 to 0.06352 mm.

**[Open the scroll desk](SCROLL_DESK.md)** · [Build one scan](DESK_REPLAY.md#one-independent-scan) · [Registered surfaces](results/desk-layers.csv) · [Folds](results/desk-defects.csv) · [CT profiles](results/desk-fields.csv)

Follow a point from one of 1,362 registered ink maps into its scan, inspect adjacent layers and export the coordinates. On PHerc0139, local mask fitting with spatial smoothing increases three-voxel coverage on all 37 reference windings. The independent M7 path now repairs narrow interruptions across 11 scans and provides 55 native CT fields with Reader V5 predictions.

**[Preserve 500 turns and extend their margins](RIM.md)** · [Rebuild](RIM_REPLAY.md) · [Fibre tests](results/rim-paired.csv) · [Face checks](results/rim-faces.csv) · [11-scan atlas](results/atlas-scans.csv)

RectoBridge now offers two refinements of five VOLUTA releases. **Anchored** preserves 360,738,916 original triangles and adds 21,633 hits within three voxels on PHerc0139. **Rim** improves quarter-winding consistency from 48.34% to 50.79% on PHerc0139 and from 41.39% to 45.13% on 85 held-out PHerc1451 fibres. [Which one should I use?](RIM.md#choose-a-surface)

The [independent scan path](RIM.md#trace-directly-from-m7) builds ordered panels from M7 on 11 scans. Explore 528 sections offline, recover chart coordinates, inspect 21 CT depths at a fixed field per scan and export a section or a point cloud.

**[Unwrap a scan and follow the fibres](UNWRAPPING.md)** · [Reproduce the reading room](UNROLL_REPLAY.md) · [Three scans](results/unroll-scans.csv) · [Hand-traced fibres](results/unroll-fibres.csv)

The automatic tracer starts from M7 and exports ordered surfaces on PHerc0139, PHerc0175A and PHerc0175B. The reading room pairs eight flattened views with 24 native XY sections. On PHerc0139 a separate refinement of all 118 VOLUTA turns keeps 48.72% of sampled fibre length within a quarter turn, up from 48.34% in a matched run. The share within 42 µm falls from 59.04% to 58.87%. [Compare both geometries and inspect the five crossings](UNWRAPPING.md#five-crossings).

**[Trace and flatten two long strips](HELIX.md)** · [Build the surfaces](helix.py) · [Flat coordinates](helix_flat.py) · [Check each winding](results/helix-alignment.csv)

Starting from M7 surface predictions in PHerc0139, the largest connected strip spans 22.94 turns and 830.37 cm². The two largest together cover 61.85% of 4,189,499 registered samples within three voxels. The reference maps enter only at evaluation. [Erosion tests and turn disagreements](HELIX.md#where-the-strips-are-fragile) show where the reconstruction needs checking.

**[Assemble a stack of winding maps](CHAIN.md)** · [Run the join](chain_run.py) · [Inspect the seams](chain_view.py) · [Missing-turn tests](results/chain-skip.csv)

Starting with 37 existing PHerc0139 registrations in shuffled order, RectoBridge connects 35 into four TIFXYZ strips. The largest spans 12 maps and 570.72 cm². Every one of the 3,690,990 output vertices can be traced back to its original TIFF address. The local viewer follows 7,863 crossings across 31 seams.

**[Trace a block on 25 more scans](TRANSFER.md)** · [Export patches](incline_region.py) · [Pick a surface](incline_pick.py) · [Trace from one click](incline_mark.py)

The automatic tracer covered 73.39% of 197,568 reference points across 25 dense blocks within three voxels and 15°, up from 59.16% for the earlier survey sheets. In a separate comparison with First-pass Sheets on seven shared scans, the denser local and long sheets together reached 91.37% versus 68.37% under the original survey tolerance. [See the two tests](TRANSFER.md#seven-scans-in-common-with-first-pass-sheets) for the angles and single-grid scores.

**[Join two windings](FLANKS.md)** · [Make a crossing](join_window.py) · [279 eligible pairs](results/flanks.csv) · [837 windows](results/joined-windows.csv)

Export a connected TIFXYZ patch with a map to the two original paper surfaces. On three Sheetwalk scrolls, 779 of 837 requested windows pass the geometry and source checks, compared with 750 in Winding Join's quadratic release. In a separate hidden-strip test, median placement error falls from 0.09971 to 0.07033 mm.

**[Trace paper at a bend](INCLINE.md)** · [Run automatically](incline_blocks.py) · [Start from a point](incline.py) · [Extend through an overlap](INCLINE.md#grow-through-an-overlap) · [115 local comparisons](results/face-growth.csv)

Trace in a plane that turns with the sheet, then extend the patch where neighbouring surfaces agree. In five dense blocks on two scrolls, automatic traces reach 84.06% of reference points within three voxels and 15°. Requiring one grid per strip gives 73.59%, compared with 45.33% for winding-scan v1. These are local patches and the single grid is chosen after scoring. With one marked point and a single returned sheet, coverage on all 815 PHerc0175A strips rises from 55.11% to 74.34%.

**[Choose a continuation at several breaks](BATCH.md)** · [All 17 panels](results/batch.csv) · [Broken-track tests](results/track-switches.csv)

If several cuts on one side of a fragment share target surfaces, the clearest measurements can resolve a close choice elsewhere. Across the 792 trials with a recorded FiberJoin decision, this ranks 707 continuations correctly, up from 593 using a single cut. Of 295 recommendations, 199 also pass the stricter check for a possible sheet switch. The replays use FiberJoin's measurements and stable identities across cuts.

**[Cross a height boundary](TOWER.md)** · [Select a continuous patch](tower_pick.py) · [Check the paper direction](DIRECTIONS.md)

Give the search one point in PHerc0175A and export the closest connected surface. On 815 strips the selected chart covers 55.11% of the other points within three voxels and 15°, compared with 29.60% for winding-scan. One chart can cover both sides of a former height cut on 36 of 56 test strips. The [PHerc0800 comparison](DIRECTIONS.md) measures the trade between local coverage and fragmentation.

**[Trace a full-width band](BANDS.md)** · [Coverage by band](results/band-score.csv) · [Check 588 seams](results/band-probes.csv)

Trace both halves of the roll from M7, join the cut edges and export a connected patch. Across four bands in PHerc0175A and PHerc0800 the joined patches cover 56.24% of 264,096 reference points within three voxels. The same test on winding-scan v1 gives 36.74%. The release follows whole turns. Our reconstructions are more fragmented, especially on PHerc0800.

**[Find the writing face](FACE.md)** · [Review the 140 cubes locally](face_book.py) · [Measure the changes](results/face-reach.csv)

In a missing band of PHerc1667, shifting the CT ridge towards the writing face puts 6,190 of 8,061 registered ink and blank points within three voxels of a traced sheet, up from 3,613. The same four-view detector improves from 55.22% to 62.49% local ink concordance.

RectoBridge traces papyrus in CT, keeps neighbouring sheets apart and reads the resulting surfaces. The tools run on a CPU and export TIFXYZ for Volume Cartographer.

[Trace a patch](POINT.md) · [Join two patches](JOIN.md) · [Read eight turns](LEAVES.md) · [Repair a slip](STITCH.md) · [Trace without seeds](RADIAL.md) · [Choose a branch](FORK.md) · [Find a missing sheet](GAPS.md)

## Choose a continuation at a tear

[**Rank the candidates**](CONTINUATIONS.md) · [Panel results](results/selective.csv) · [Review provisional links](results/cut-review.csv)

Rerank a FiberJoin candidate list or check a report for cuts where two sheets touch. Across 792 trials the [selective rule](CONTINUATIONS.md) ranks 593 correct continuations first, compared with 553 recorded decisions. It recommends 243 matches, 242 correct. With every correct candidate removed, calls fall from six to three.

## Inspect the paper around a point

[**Local tracing**](MARCH.md) · [Follow the inner face](SKIN.md) · [Eight scans](results/skin.csv) · [Point-guided choices](results/march-anchor.csv)

Trace overlapping patches automatically or enter one XYZ location and export a continuous grid. Following the inward edge of broad peaks increases regional coverage within three voxels from 91.75% to 94.31% across eight scans. Each point can hit a different patch. When the program must return one grid per mark, moving the search to the mark and adjusting nearby depths raises coverage from 55.27% to 69.97%, counting missing choices as zero. Both comparisons weight scans equally.

## Trace PHerc0139 from top to bottom

[**Full-height reconstruction**](HEIGHT.md) · [37 windings](results/height-refined.csv) · [25 cuts](results/height-refined-seams.csv) · [65 long strips](results/reach.csv) · [Inspect changes of winding](HEIGHT.md#which-of-the-961-edges-need-attention-first)

Scan the height of PHerc0139 in 28 overlapping windows and follow a surface across their boundaries. The mixed-resolution run recovers 66.73% of the registered vertices within three voxels, up from 64.72% in the original region. Extending the older long strips from this run preserves all 11,983,513 original samples. The largest connected strip grows from 156.57 to 162.37 cm² with the bend check enabled.

## Follow a surface across sampling grids

[**Three-view tracing**](STAGGER.md) · [Eight scan comparisons](results/normal-rays.csv) · [Recovering hidden tiles](results/tile-next.csv) · [Choosing a continuation](FIBRES.md)

Trace a region from three origins and join overlapping pieces without moving the measured vertices. Across 728 annotated strips, the joined grids cover 82.16% of sampled positions within three voxels. One grid per strip covers 72.91%. The [breakdown by scan](STAGGER.md#the-same-728-strips-in-eight-volumes) shows where a whole winding still gives a longer continuous reading.

## Trace a box and read the best-supported surface

[**Run the tracer**](SURVEY.md) · [Five reference windows](results/box-trials.csv) · [26 regional results](results/survey-results.csv) · [28 end-to-end CT runs](results/direct-results.csv)

Start from an M7 region or from a local CT volume. Both routes export connected TIFXYZ charts without a manual seed. With Reader V5 installed, the CT route also renders a 21-layer stack and a map of ink scores. Build the offline viewer to match a score to the scan coordinates and inspect nearby slices.

On the five public AllSheets windows, the new tracer recovers **74.08%** of the reference within three voxels on average. AllSheets reports 65.36%. Both the gain on PHerc0500P2 and the weaker all-mesh result on PHerc0814 are visible in the [breakdown](SURVEY.md#a-comparison-with-two-public-tracers).

## Follow a seam across turns or overlapping patches

[**Offline inspector**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/assembly.html) · [**A 156.57 cm² candidate in TIFXYZ**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/roll-example.zip) · [Reproduce the joins](ASSEMBLY.md)

Trace the cut where one winding meets the next. The longest of 65 connected strips joins ten charts from the PHerc0139 sweep. The inspector also shows 47 groups of overlapping ATLAS patches. Select a source to see which vertices it contributed. All 47 assembled grids exceed the size of their largest input. [Checks and limitations](ASSEMBLY.md#what-survives-in-3d).

## Start with one point

**[Download the offline tracer](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/point-tracer.html)** · **[Open your own CT](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/point-local.html)** · [See all eight scrolls and replay the tests](POINT.md)

Open the downloaded HTML file and click a fibre. The tracer grows a surface, shows it in three linked cuts and exports a candidate TIFXYZ mesh. In the first example, switch between **Previous fit** and **Current fit** to follow the bend in the lower right. Click the surface texture to find the same feature in the CT.

![A single seed and the three cuts through the resulting patch on PHerc0125](results/point-reader.png)

Across 80 seeds on eight scrolls, **84.56%** of nearby ATLAS reference vertices fell within two voxels of the surface, up from **81.79%** with our earlier fitter. With starts displaced two voxels either way, the optional correction raised coverage from **69.05% to 72.19%**. [Matched CT cuts and textures](POINT.md#eight-scrolls-at-the-same-scale) show where it works and where the trace still jumps.

## Continue a patch across an overlap

**[Download four pairs and their joined meshes](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/seam-examples.zip)** · [Compare the seams on four scrolls](JOIN.md) · [Replay 434 pairs](JOIN.md#replay)

Choose the segment whose coordinates you want to keep. The [staggered fit](JOIN.md#align-the-actual-edge) extends **295 of 434 pairs** with global agreement and offers another **109** for local review. At 52,197 withheld positions near the seams, mean error falls from 0.247 to 0.174 cells. Try the [contact dataset](results/seam-contacts.npz) without downloading CT.

## Where two sheets trade places

**[Open the stack offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/leaves.html)** · **[Get the eight meshes and ink maps](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/leaves-vc3d.zip)** · [All eight comparisons and reproduction](LEAVES.md)

Choose **Show a crossing** in the downloaded reader. At this fold in PHerc0139, the two original surfaces switch places. Follow the white line from left to right. Fitting the eight sheets together puts it back outside the black line.

![A reversed pair in PHerc0139 and the same axial cut after joint fitting, alongside VOLUTA](results/leaves-crossing.jpg)

The fit corrected **1,910 ordering errors** in this window. The share of 349,355 reference positions within three radial voxels of VOLUTA went from **76.37% to 84.93%**. On T049, agreement with Studio's ink map rose from **.560 to .655** when we combined the two Reader V5 predictions. Seven of eight turns improved on the same pixels. T045 lost .015. [Inspect the maps](LEAVES.md#how-often-do-the-surfaces-change-places) or use the reader to check a stroke against the CT.

## Stay on the same sheet across a slip

Look at the dark gap in the lower left image. The gold trace leaves the paper. Anchoring both ends of the trace keeps the error in place. Allowing the upper edge to move one ridge over follows the paper around the bend.

**[Inspect three locations offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/stitch.html)** · **[Download the TIFXYZ surfaces](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/stitch-vc3d.zip)** · [Repair a different slip](STITCH.md)

![The same W047 texture window and CT plane before and after repair, compared with VOLUTA](results/stitch-start.jpg)

We followed the [seam reported on W044–W049](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-8041655375) with a fit to the M7 mask. On five distinct windows, **405,264 of 513,477 vertices (78.93%)** lie within three voxels of the corresponding VOLUTA turn, up from **44.84%** on the original surfaces and **51.61%** with both ends anchored. [Full table, raw CT check and overlap](STITCH.md#six-windows).

## Follow a sheet without a seed

**[Download 41 TIFXYZ patches](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/radial-vc3d.zip)** · **[Inspect the fibres and XY cuts offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/radial.html)** · [Benchmark, all meshes and reproduction](RADIAL.md)

Starting from the M7 mask of PHerc0139, we traced **596 connected pieces covering 1,778.92 cm²**. The 41 patches in the download span 49.79 cm². Every vertex lies more than eight voxels from 37 existing registrations and within three voxels of a high-quality VOLUTA face. Start with `RB0139-0007` at XYZ (4388, 4146, 7344).

On the two PHerc0139 boxes in [AllSheets](https://github.com/JorisViaudQuantAI/allsheets/tree/c2194d303a7714ddd40ed2f695f99903c23b1347/benchmark), the number of pieces the greedy scorer needed to cover 90% of the recovered area fell from **6 pieces to 3** and **7 to 2**. Three-voxel coverage rose from 80.4% to 81.8% and from 74.8% to 76.8%. [All six measures, references and protocol](RADIAL.md#two-boxes-with-a-published-comparison).

![Fibres and registered CT sections across three PHerc0139 windows](results/radial.jpg)

## When two unrollings disagree

**[Open the offline branch desk](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/fork.html)** · [Compare 178 places or try your own](FORK.md)

On the 100-place PHerc0139 fibre test, OneSheet left 38 decisions open. RectoBridge suggested **eight additional choices at the preset cutoff. All eight matched the traced fibre**. Move the slider through the CT, compare the paths from either side and export your reading in full-resolution XYZ. The other 78 places show why it matters to start on the right fibre.

## Where did the next sheet go?

Between W046 and W047 in PHerc0139, the scans show places with room for one intervening sheet, places with two and places where the registered sheets meet. We let the count change across the surface and searched all 36 consecutive pairs from W023 to W059.

**[Download 29 candidate surfaces](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/gaps.zip)** · **[Inspect the grid and CT offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/gaps.html)** · [Methods and reproduction](GAPS.md)

The patches span **27.05 cm² in 25 intervals** after screening against all 37 registrations. On 322,272 rays with matched anchors in VOLUTA, the fraction matching both the layer count and every position within two voxels rose from **77.36% with a constant count to 84.62% locally**. These are comparisons between reconstructions. The viewer marks disagreements and links them to scan coordinates.

![Matched CT sections and surface textures at one- and two-layer locations](results/gap-views.png)

## Find sheets between two traces

Give the model two overlapping windings. It estimates how many sheets lie between them, places the surfaces in order and exports patches for review. [Try the W046–047 candidate offline](INFILL.md#run-the-example) or [inspect 208 axial cuts](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/infill.html).

On the 21 published PHerc0139 targets from Scroll Between, the share of errors larger than eight voxels fell from **11.75% to 9.48%**. Across 100 additional targets it fell from **9.93% to 9.20%**. Both fits received the same missing count. [Automatic counting, per-target results and the W026 failure](INFILL.md).

![Three methods and the registered mesh on four target layers](results/infill.png)

## Reconstruct a winding and choose where to check it

With one control every eighth row and column, the share of withheld points within two voxels of the trace along its normal rose from **65.05% to 71.09%** over the phase fit. We checked **785.39 cm²** on 21 PHerc0139 windings. Giving a simulated tracer a short list of uncertain locations reduced large errors on all 21 compared with the same budget of random locations.

**[Try W059 offline](NATIVE.md#try-w059-offline)** · [22 pairs of control grids and fits](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/native-grid.zip) · [Inspect 84 XY cuts](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/native-xy.html) · [Compare the fits](NATIVE.md)

## Follow a sheet through a fold

The [slope model](TRANSPORT.md) predicts how far a ridge rises between pairs of points. A single solve fits those differences while keeping every approved point fixed. Give it a traced edge or the rim of a gap.

**[Trace two examples offline](TRANSPORT.md#run-the-example)** · [Compare twelve sites in native CT](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/transport.html) · [144 new requests](results/transport-paired.csv) · [80 public requests](results/transport-public.csv)

On eight additional PHerc0139 windings, RectoBridge scored **84.11** against **82.38** for Papyrus Front with both methods limited to the requested cells. The biggest difference was on one-sided growth, **79.05 vs 75.66**. Enclosed gaps were tied. On the public benchmark, allowing each method its usual margin gave **90.59 vs 89.41**. [See the paired comparisons and where the methods fail](TRANSPORT.md).

## Find the next sheet

Give the model one traced winding. It samples the public m7 surface prediction and proposes patches on the next winding, **without any points on the target**. Open the patches in VC3D to inspect them before growing a larger surface.

**[Try the model offline](ADJACENT.md#run-the-example)** · [Download the interactive CT comparison](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/crossings.html) · [Get the training and test data](crossings/) · [Download 19 pairs of review meshes](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/review-patches.zip)

**[Edit a real candidate in your browser](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/trace-next.html)** · Download the HTML and open it locally. Follow a ridge in two directions, correct the proposed trace and export a TIFXYZ patch. The [W059 walkthrough](ADJACENT.md#follow-a-sheet-beyond-the-test-set) shows how to put the patch back into the full candidate.

On PHerc0139 the model found the next sheet within two voxels more often than following the first ridge on **all 19 held-out pairs**. Across 1,948,873 attempts, the share rose from **49.39% to 55.60%**. On verifiable rays, errors larger than six voxels fell from **21.82% to 13.76%**.

![Textures and registered XY cuts on three pairs. Each model proposal sits between the first-ridge baseline and the reference.](results/next-xy.png)

The conservative export retains **141.67 cm²** of source footprint. Of the 460,016 exported vertices, **78.85%** lie within two voxels of a reference hit. These are candidate meshes evaluated against existing traces. [Inspect the measurements, including a masked region and a two-step walk](ADJACENT.md).

## Earlier phase fit on four windings

**[Download four fitted windings and their controls](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/PHerc0139-w056-w059.zip)** · [Inspect the CT](WINDINGS.md) · [Reproduce the results](WINDINGS.md#replay-the-four-windings)

We sampled every eighth row and column of four PHerc0139 traces and hid the rest. Starting from those **9,342 points**, the solver follows the repeating layers in the public m7 surface prediction. The fitted grids cover **210.18 cm²** of previously traced papyrus. Across 563,733 withheld positions, mean 3D error fell from **5.43 to 2.61 voxels** relative to cubic interpolation through the same points.

![Four paired reconstructions, each with native CT texture and an axial cut through the same region.](results/turns.png)

In W056, the orange line follows a neighbouring sheet. The phase fit in cyan recovers the traced layer. [Compare 21 consecutive XY cuts for each winding](WINDINGS.md#inspect-the-fits).

## Earlier edge model

**[Try two W059 extensions offline](WINDINGS.md#two-requests-at-one-site)** · [Download the inputs](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/extension.zip) · [Compare all 80 public cases](results/recenter-requests.csv) · [Check 54 more requests](results/recenter-transfer.csv)

The tracer corrects abrupt changes in the grid, then a 32,209-parameter model moves each proposed point along its normal. The approved surface stays fixed. On 80 public PHerc0139 requests, average credit rose from **85.59 to 87.60**. GrowPatch with SurfNet scored **87.47** on the same requests. The refined tracer beat that combination on 19 of 28 open extensions and 11 of 28 enclosed gaps.

On 18 additional windings, the refined tracer improved 44 of 54 requests. The number of requests with more than 10% zero-credit area fell from **22 to 9**. [See the evaluation and training protocol](WINDINGS.md#refining-a-phase-trace).

![Two W059 extensions and paired score changes across 18 windings](results/extensions.png)

## Fit a grid of anchors on raw CT

For scans without a surface prediction, a 149 KiB model estimates the slope of the buried sheet directly from CT profiles.

**[Open the offline sheet viewer](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/lattice/PHerc0800-x04412-y05107-z11818.html)** · [Nine reconstructions](TRACING.md#nine-sparse-reconstructions) · [Run the tracer](TRACING.md) · [Seven published examples](TRACING.md#external-examples)

The viewer has three views of the same patch. Press **1** for a bicubic fit through 49 pins, **2** for the CT fit and **3** for the withheld trace. The arrows move through 36 registered XY sections. Click a fibre and mark a correction on the normal cut, or export a mesh.

![Matched surface texture and XY slices on the median and highest-error PHerc0800 patches.](results/lattice.png)

Across nine 193 × 193 patches on PHerc0800, the CT fit reduced mean error from **2.34 to 1.42 voxels**. Errors above five voxels fell from 11.24% to 3.72%. Each fit received the same 7 × 7 lattice sampled from a reference mesh. The remaining 37,200 positions per patch were withheld. The lower row shows a fold where the model still misses part of the bend.

## Grow without a second edge

On 80 windows from eight test scrolls, the tracer extended an eight-column strip by **64 columns**. Mean coordinate error fell from 4.84 to 3.43 voxels against a local structure-tensor tracker. With just **one xyz point**, the distance from nearby reference vertices to the estimated surface fell from 2.08 to 1.58 voxels. [Methods, limits and per-window results](TRACING.md#eight-scroll-test)

To refit the first sparse example from the bundled coordinates and public CT, run the following in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python pin_demo.py first-sheet
python trace_check.py
```

Open `first-sheet/review.html` to inspect the result. The first command that reads the scan needs internet access. The viewer and score checks work offline.

## Repair an existing trace

Where the mesh already surrounds a gap, use its intact banks to infer missing coordinates, then check the candidate against the registered CT.

**[Try a PHerc0800 repair offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/scans/PHerc0800-x03511-y06775-z11793.html)** · [All 37 surfaces](GALLERY.md) · [Reproduce the experiments](REPRODUCE.md)

| Original trace · 172,169 sampled pixels | All candidate fills · 219,466 sampled pixels |
|---|---|
| ![The original surface has a regular pattern of missing coordinates.](results/input-surface.png) | ![CT samples at the proposed coordinates reveal the fibre pattern.](results/candidate-surface.png) |

This [PHerc0800 patch](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/scans/PHerc0800-x03168-y06355-z11806.html) has 805 proposed fills. The black gaps come from the mesh mask. The added pixels sample the scan at predicted coordinates. Both panels use the same contrast, and the original samples are identical. Across [all 37 grids](results/footprint.csv), accepting every proposal would add 282,641 sample locations (+3.56%). Grids overlap and the new coordinates need review.

### Review a repair

Open the downloaded HTML in a recent browser. The first gap covers 1,029 vertices. Press **H** to see the fibres without any marks. Switch between the surface and the two neighbouring depths, then check the XY section. Press **I** to include the gap and **Export TIFXYZ** to save a new segment. This example needs no Python installation or scan download.

![One proposed repair on PHerc0800 with its XY cross-section and the original and proposed vertices.](results/workshop.png)

## How much of the hidden sheet comes back?

On **80 held-out CT windows from eight scrolls**, mean 3D vertex error fell from **2.54 to 1.76 voxels** relative to the best of four interpolation controls. The fraction of errors above five voxels fell from **14.36% to 7.14%**. The CT fit improved 70 of the 80 windows and reduced mean error on every test scroll.

Sampling the scan at the recovered coordinates also gives a closer match to the texture on the hidden trace. Mean absolute error on the 0–255 intensity scale fell from **19.95 to 13.69**. Average within-window correlation rose from **0.448 to 0.631**. [Per-window texture scores](results/texture.csv) · [Geometry scores](results/ct.csv)

![Native XY slices and surface samples for the same region under each fit, alongside the withheld trace.](results/xy.png)

The first eight rows use the fifth-ranked change in 3D error out of ten per scroll. The last row shows the largest regression. The XY slice at the centre of the withheld patch is identical across each triplet. Each dot lies within one voxel of that plane. The last three columns share the same contrast scale within each row. [See the same cases in sections along the local normals](results/ct.png).

## Try it on a laptop

Python 3.12, CPU only. The bundled example contains the coordinates of one PHerc0125 strip. No scan download is needed for the geometric fit or for checking the scores.

```sh
python -m pip install -r requirements.txt
python demo.py demo
python check.py
python -m unittest -v
```

For the same example with CT, run `python demo.py ct-demo --ct`. It reads the required public chunks and writes an offline viewer to `ct-demo/review.html`. Step through the 48 rows with the arrow keys. Toggle the traces to see whether the fit follows a visible layer. Both demos write TIFXYZ segments, including a masked input and a separate segment for each fit. Use a new output path each time.

The example is the first PHerc0125 patch in the sampling order. It is a useful reason to inspect the fit. Geometry alone scores 1.91 voxels there, the CT fit 2.06 and straight interpolation 3.31.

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

In the eligible ATLAS subset, 43 grids had enclosed gaps. The solver proposed **47,809 vertices in 7,490 of 7,642 components** across 37 grids. These edits are separate from the source. A blank can be intentional, and an interpolation can cross a sheet. The [coordinate proposals](results/edits.csv) and [component counts](results/candidates.json) are available for inspection.

For a direct TIFXYZ export, pick one of the [37 scan views](GALLERY.md). For a geometry-only overview of all 43 grids, including the six where no repair passed the filters, use the following workflow.

1. Download and open the [self-contained review page](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/review.html). It works offline. Toggle individual proposals on the mesh or select a whole patch.
2. Blue marks a vertex within two voxels of a published node on another patch. There are [7,932 such vertices](results/support.csv). This is a proximity check. A nearby node can belong to another layer.
3. Export the selection. With the [pinned ATLAS shards](REPRODUCE.md) in `atlas/data`, run the command below. Only selected components are inserted into fresh TIFXYZ segments.

```sh
python workbench.py atlas/data results reviewed --selection rectobridge-selection.json
```

## What changed in the fit

The geometry model learns a correction to a straight line from the seven visible offsets on each side at four transverse smoothing scales. The same weights act on X, Y and Z. Exchanging the banks reverses the correction.

The CT path starts from a cubic strip. It samples 48 voxels along each local normal, compares the profiles with templates estimated on both banks and sums over paths pinned to those banks. A tridiagonal solve then integrates the observed CT motion along the sheet. The solver keeps the learned in-plane coordinates and corrects the normal displacement.

The hole solver estimates the covariance of deviations from local affine maps in 985,160 training neighbourhoods. It symmetrises the model over rotations and reflections and solves for the unknown coordinates jointly.

## Evidence

All measurements compare corresponding vertices with withheld ATLAS coordinates. **17 scrolls** contributed training windows, **3** were used for development and **8** for testing. The experiments assess surface repair. They do not measure ink recognition or establish the true surface inside a native hole.

| Gap | Test windows | Straight | Cubic | Smoothed cubic | Natural spline | Geometry | Geometry + CT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 nodes | 5,537 | 1.568 | 1.256 | 1.198 | 1.321 | **1.031** | — |
| 64 nodes | 5,537 | 3.344 | 2.709 | 2.591 | 2.957 | **2.293** | — |
| 96 nodes | 5,537 | 5.413 | 4.151 | 3.972 | 4.636 | **3.527** | — |
| 64 nodes, CT subset | 80 | 3.360 | 2.655 | 2.538 | 2.790 | 2.200 | **1.764** |

Lower is better. The first three rows reuse the same 5,537 patches. The CT subset contains ten windows per test scroll. Removing the final CT motion solve gives 1.889 voxels. [Geometry scores](results/geometry.csv) · [CT scores and ablations](results/ct.csv)

For irregular holes, 16 real PHerc0800 outlines were replayed on 5,537 complete test grids. Mean error was 0.582 voxels for harmonic interpolation, 0.297 for regularised biharmonic interpolation and 0.293 for the learned solver. The small difference from biharmonic interpolation makes it a strong alternative. [Mask replay scores](results/replay.csv)

## Credit and data terms

- [MIT](LICENSE) for the software. The original gap-repair grids, example coordinates and mesh review data derive from [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) by Samir Lerognon (Qualzz20), MIT. See [credits](NOTICE.md).
- The PHerc0139 crossing dataset, step model, example, derived meshes and images follow [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Segment identifiers and credits are in [NOTICE.md](NOTICE.md).
- The CT comparisons, screenshot and CT views in the gallery are adapted from [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data) by Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al. (2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). These images use that same license. CT volumes remain at the original archive.
