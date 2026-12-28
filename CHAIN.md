# Join a stack of winding maps

The [interior check](JOIN_STACK.md#missing-maps-in-the-t2-stack) adds a geometry-only option for the 37 t2 maps. It stops four former jumps and sends two more registered neighbours to review. The original run below retains its registration check.

On PHerc0139 the [assembler](chain_run.py) puts **35 of 37** registered maps into four continuous TIFXYZ strips. The largest strip spans 12 maps and 570.72 cm². The longest by map count spans 13. The [local windows](FLANKS.md) answer a different question about a chosen passage on two windings. Here the input is a stack of t2 charts in one scan, and a join has to survive all the way to the final grid.

[Every strip](results/chain-strips.csv) · [All 36 boundaries](results/chain-seams.csv) · [Missing turns](results/chain-skip.csv) · [Edge probes](results/chain-probes.csv) · [Credits](NOTICE.md#winding-comparisons)

| Maps, outside to inside | Output height × width | Vertices | Triangle area (cm²) |
|---|---:|---:|---:|
| W059–048 | 394 × 4,944 | 1,557,501 | 570.72 |
| W045–042 | 297 × 1,488 | 396,779 | 145.95 |
| W041–036 | 419 × 2,043 | 549,479 | 202.07 |
| W035–023 | 386 × 3,647 | 1,187,231 | 435.59 |

The area sums two triangles per complete cell. These are joins of existing registrations. The 1,354.33 cm² total includes the source paper, with holes and possible repeated coverage. The [automatic sweep from a mask](HEIGHT.md) is a separate experiment.

## Inspect an edge

Open the generated `joins.html` locally. Select a strip, then a seam. Click the overview to jump to the nearest crossing, or use the magnified view to select one edge. The page shows both original TIFF addresses, native XYZ and whether each mask sample hit paper. **Next chart change** visits the 66 crossings whose endpoints have different nearest automatic charts within three voxels.

The map reads the labels saved with each TIFXYZ strip. In `source.npz`, `owner` is a one-based index into the source names in `source.json`. Zero marks a hole. `rc` is a zero-based row and column on the corresponding original TIFF. Use bilinear interpolation for fractional addresses. Of 3,690,990 points, 3,204,921 have integer addresses. After export we read all strips back and reconstructed every point separately at float32 precision. The maximum discrepancy was zero. This checks the provenance of each point. It cannot rule out a jump to the wrong layer.

## Ordering the inputs and testing for gaps

Read the t2 maps in their original TIFF orientation. Measure mean radius about (3050, 3500) in each occupied cell of 96 native voxels in height and 1/160 of a turn. For each pair take a majority vote over their shared cells. Rank maps by the number of other maps they lie outside. A cycle or a tie stops the run. The geometric order recovered the registered sequence on all 37 inputs, before consulting their names. The ranker uses no mask or ink.

At the overlap of neighbouring maps, compare each cell's radial gap with the median gap in that cell from up to four neighbouring pairs on either side. Exclude nearly coincident reference pairs. Require an overall median ratio of 0.5–1.5 and at least 60% of shared cells voting for the same radial order. For example, the local seam from W047 to W046 initially connected 51 rows. Its gap ratio of 2.05 led us to leave it open. Two more boundaries fail the vote, one has too few anchors and one has too few crossing rows.

For the [skip test](chain_skip.py), fix the inferred order and omit one or two middle maps from each proposed connection and from its spacing estimate. Measure the pair before checking names or composing a strip.

| Pairs by registered order | Tested | Pass local seam | Also pass geometric checks |
|---|---:|---:|---:|
| Consecutive | 36 | 32 | 31 |
| One map omitted | 35 | 23 | 4 |
| Two omitted | 34 | 4 | 0 |

Four jumps survive the geometry test, W046→044, W043→041, W042→040 and W036→034. The exporter also checks consecutive registration numbers and declines all such jumps. Consecutive numbers alone cannot establish physical continuity. We inspected the one-map failures while developing the spacing rule. These controls all reuse the same stack.

## Fitting a whole strip

1. Find at least 48 agreeing anchors on opposing edges with [Winding Join](https://github.com/phantom755/winding-join/tree/d208c7cd668093dc4c8eb13bebce879b6faca512). Use their median displacement for an integer translation. Scatter the residuals on the incoming lattice and smooth them with their observation counts. The correction tapers off between 0.7 and 7.2 mm from support. Two tangent corrections refine nearby contacts.
2. Use the [same shape and separation tests](FLANKS.md#export-results) at the seam. Keep the largest group of complete quads connected along edges. Check both ends of every change of owner after all cuts. A later join must leave the source positions of the previous join intact. Require at least 16 distinct rows with a horizontal crossing per seam.
3. Test all 7,863 crossing midpoints using the native M7 prediction. The centre hits 5,011 times. The same locations moved 12 voxels inward and outward give 1,346 and 1,376 hits. Among 5,503 edges with both endpoints within three voxels of an [automatic chart](RADIAL.md), 5,437 have the same nearest chart at both endpoints. These checks share the same scan and the automatic tracer uses M7. A change of chart may reflect fragmentation.

## Reproduce

Use the [Winding Join checkout and Python environment](FLANKS.md#join-one-pair). Keep the input maps, assembled geometry and generated viewer local. The first command fetches the original t2 maps. Run from the repository root with a fresh output directory.

```sh
python -c "from pathlib import Path; from layers import download; [download(Path('windings/meshes'), i) for i in range(23,60)]"
python chain_run.py joined windings/meshes/0139_w0*
python chain_skip.py windings/meshes skip.csv
python -m unittest test_turn_chain
```

The optional probe and viewer commands need the native M7 cache and distance library from the [height run](HEIGHT.md#reproduce). No CT is needed to assemble the strips.

```sh
python chain_probe.py joined native ./libdistance.so probes.csv
python chain_view.py joined native ./libdistance.so joined/joins.html
```
