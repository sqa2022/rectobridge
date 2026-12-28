# Follow a seam

[**Download the offline inspector**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/assembly.html) · [**The long strip in TIFXYZ**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/roll-example.zip) · [**Four sets of input patches and outputs**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/assembly-examples.zip)

Open the downloaded HTML and select **Across turns**. Follow 55 → 107 → 114 in the first strip. These three pieces meet along a cut through PHerc0139. The slider shows the radius on two rays to either side of the join. Switch to **Overlapping patches** and select group 34. Five patches contributed vertices even though three of their proposed links disagreed with the rest of the group. In group 38 only four of nine contributed.

For a gap inside a chart, [compare boundary filling with contact-guided repair](STAGGER.md#can-a-second-view-reconstruct-a-missing-tile). For a shortlist of possible continuations, [check the fibre and CT evidence](FIBRES.md).

## Joining the ends of a winding

A [radial reconstruction](RADIAL.md) cuts the roll from the centre outwards. Each time the papyrus crosses this cut, the reconstruction stops. Matching the ends lets a reader follow the same surface through successive turns. We started from 596 pieces, with a maximum area of 36.39 cm². The longest result has **2,369,222 vertices, 156.57 cm² and a span of 8.44 turns**. It contains holes. Its extent measures the distance around the roll, with the innermost and outermost pieces occupying partial turns.

The [82 assignments](results/roll-contacts.csv) produced [65 connected strips](results/roll-strips.csv) spanning 1,134.29 cm² in total. Most of that area was already in the inputs. We count complete faces in a single connected component and use the level-zero XYZ coordinates to measure area. The nominal grid scale in the TIFXYZ file specifies row pitch. Column pitch varies with radius.

**How the ends meet.** At each height both one-sided linear extrapolations must land within four voxels of the other endpoint. We bound the radial difference by 12 voxels. A pair needs 16 supported vertical edges and agreement on at least 75% of its shared rows. A maximum-weight assignment maximises the number of supported edges with at most one continuation on either side. We drop the weakest link of any cycle, cut unsupported contacts and keep edge-connected quad faces. The [implementation](roll.py) retains the original radii. It never fills the gap with an invented layer.

**Three checks.**

* At [seven other cuts](results/roll-control.csv) we hid the connections inside the original charts and reversed the order of the right-hand candidates. Of 1,143 chart identities represented on both sides, 1,069 were matched and every selected pair had the same source ID. This measures recovery of known chart connections.
* At the real cut, the radial tracer left the midpoint ray unused. Of 9,273 supported seam rows, 9,176 had cached M7 values for all three probes. The predicted midpoint hit foreground 9,150 times (99.72%). Moving 12 voxels inward or outward gave 2,337 and 2,334 hits respectively. These are neighbouring samples of the same segmentation model.
* Against [37 separate t2 registrations](layers.py), both endpoints were within three voxels of a reference at 5,316 rows. At 5,108 of these the nearest registered winding was the same. The [per-join table](results/roll-seams.csv) includes all rows. The [five largest strips](results/roll-whole.csv) have very different reference coverage. For the first, 42.67% of all vertices lie within three voxels of W023–059. The first three components have no such matches. Agreement grows to 84% on chart 55 and the dominant winding progresses from W023 through W026. Check the unconfirmed regions in the scan before using them as labels.

## Joining overlapping grids from the same scan

The [previous overlap study](JOIN.md) found 434 usable links. On six scrolls they form 47 groups of three to nine patches, containing 180 distinct inputs. The other 245 groups contain just one pair each. [Run the assembler](assemble.py) on unordered two-voxel TIFXYZ patches from a single scan. Each input needs a distinct folder name, with sides of 8–1024 samples. The tool checks available volume fields and accepts 2–128 folders. Keep different scans in separate runs.

```sh
python -m pip install -r requirements.txt
python assemble.py output first.tifxyz second.tifxyz third.tifxyz
python -m unittest test_assembly test_seam
```

For the example ZIP, extract it into `examples` and use

```sh
python -c "from pathlib import Path as P; from assemble import run; run(sorted(P('examples/14/inputs').glob('*.tifxyz')), P('regenerated'))"
```

The result for group 14 contains 180,056 vertices and 812 seam edges. Each output stores the grids, a source index in `source.tif` (one-based, zero means missing), and the ordered source list in `assembly.json`. The top-level report also lists unused sources. No CT is required.

### How much does a loop help?

We withheld approximately a quarter of the contacts towards one edge of every overlap. A hash of the two IDs fixes the side. The [benchmark](assembly_study.py) builds the spanning tree, chooses its root and fits transformations using visible contacts alone. It predicts 131,754 unseen contact displacements across 47 groups. Each group contributes one mean. All three rows measure the Euclidean discrepancy between the two ends of each match in the fixed reference grid.

| Registration | Error in cells ↓ | Within one cell | Over five cells ↓ |
|---|---:|---:|---:|
| Rigid tree with reflections | 2.922 | 39.23% | 16.16% |
| Elastic fit using tree links | 1.261 | 74.96% | 6.02% |
| Elastic fit using all consistent links | **0.750** | **82.01%** | **2.64%** |

The 24 groups with alternative paths account for 104,000 hidden points. Here the elastic error falls from 1.739 to 0.738 cells. An independently fitted [two-patch map](registration.py) scores 0.976 cells across all 47 groups in each target's own frame. Its units can stretch differently. [All measurements](results/assembly-scores.csv).

The [solver](assembly.py) estimates local rigid motions including reflections, grows a maximum-support tree, and rejects extra links that reverse handedness or miss by more than 12 cells at the median. Each accepted match contributes a difference between bilinear displacements. Three weighted least-squares fits with a bending penalty resolve the whole group while keeping one grid fixed. The relative weight of errors above 0.35 cells decreases inversely with distance.

### What survives in 3D?

[All 47 candidate outputs](results/assembly-audit.csv) are larger than their largest input, with a median gain of **62.76%** in vertex count. 42 contain at least three sources and 34 contain every input. They use 158 of 180 sources. We checked all 2,770,963 original reference vertices for exact equality. All 24,590 edges between sources were one to three voxels long. The 5,189,501 output vertices include resampled donor positions.

The first attempt uses 12-cell control spacing and the original [dense overlap check](JOIN.md). When it leaves sources out, the assembler tries the largest reference and then, if necessary, four-cell spacing. For the retries we also allow support local to a seam. At least half of all shared vertices and at least 300 must agree to two voxels. Where the full overlap fails the original 95th percentile check, every existing base vertex within the 5 × 5 neighbourhood of each new contact must have a matching donor sample within two voxels. We keep the largest passing candidate by vertex count. A smooth join and local consistency cannot establish sheet identity in every compressed region.

## Reproduce

Use new output paths. The first two commands use the packaged contacts and radial sweep. The remaining commands use the [eligible ATLAS shards](REPRODUCE.md#source-grids), the [M7 cache, registrations and distance library](RADIAL.md) where indicated. Replace the last library argument by the compiled path on your platform.

```sh
python assembly_study.py scores.csv
python roll.py results/radial-scan.zip strips-out --export 1
python assembly_study.py audit.csv --source atlas/data --export groups
python assembly_samples.py atlas/data groups examples.zip
python roll_check.py results/radial-scan.zip m7 windings/meshes ./radial_distance.so seams.csv
python roll_check.py results/radial-scan.zip m7 windings/meshes ./radial_distance.so whole.csv --whole
python assembly_view.py groups inspector.html --seams seams.csv
```

[Data, attribution and terms](NOTICE.md#multi-patch-and-radial-assemblies)
