# Follow a fibre across a seam

At a winding boundary the same strip of papyrus can appear on two maps, at different heights. RectoBridge finds the matching edges, keeps their overlaps available for tracing, and cuts a single editable surface for VC3D.

[Try PHerc0332](#try-pherc0332) · [Measurements](results/strips.csv) · [Reproduce](STRIP_TESTS.md) · [Tears and overlaps](CROSSINGS.md)

**PHerc0332, w050 to w051.** Follow the dark horizontal fibres across the middle. From left to right, the two cut edges separated by a white gutter, the joined surface, the XY slice through its centre, and the same slice with the two maps in orange and blue.

![Horizontal fibres continue across the seam on PHerc0332. The two traces meet on the same curved sheet in the XY slice.](results/strip-0332.png)

**PHerc1451, w056 to w057.** The sheet bends near the join. The XY view shows several close alternatives.

![A bundle of fibres crosses the join on PHerc1451. The orange and blue traces follow a bend between adjacent sheets.](results/strip-1451.png)

Each panel spans about 3.3 mm. For each scan we took the midpoint of the longest run with ten intact columns on each side. The white gutter marks the step between the two input vertices. [Scans, surfaces and image credits](NOTICE.md#joined-strips)

## Try PHerc0332

Use Python 3.11 or later with the [repository dependencies](requirements.txt). Download the [PHerc0332 winding archive](https://github.com/musicowololo-source/sheetwalk/releases/download/scrolls-1.1.0/PHerc0332-windings.tar.xz). Leave it compressed.

~~~sh
src=PHerc0332-windings.tar.xz
python passage.py PHerc0332 2.399 links "$src"
python strip_export.py PHerc0332 2.399 links pair "$src" --first w053 --last w054
python strip_review.py pair
~~~

Open scan `20251211183505` at level 2 in VC3D. Under **File → Stores → Import from Folder**, choose **tifxyz surfaces** and `pair/pair-1`. Use a fresh UUID namespace, bind to the active volume and set the import scale to 1. [Sheetwalk volume guide](https://github.com/musicowololo-source/sheetwalk#open-a-winding-in-vc3d)

The review table gives a point on each side in level-zero XYZ, together with both source addresses. Use `--all` for every crossing quad. To keep the two margins separate, reject the seam by its left map. To undo, open the original export or repeat the command without the rejection in a fresh directory.

~~~sh
python strip_export.py PHerc0332 2.399 links split "$src" --first w053 --last w054 --reject w053
python strip_export.py PHerc0332 2.399 links roll "$src"
python strip_review.py roll > seams.csv
~~~

The second command exports the longest path. Each segment has three float32 coordinate maps, a UUID and the source grid scale. The adjacent `layout.json` records the input digests, retained columns, row offsets and connected areas. The source archives stay intact.

## How much paper connects?

The matcher shuffles the maps and searches for faces with compatible positions and tangents. Two ends must select each other with at least twice the support of their next choice. We read the original winding numbers afterwards. Across **687 maps**, all **523 links** agreed with the published order. A second shuffle gave the same contact coordinates.

| Scroll | Source | Joined / consecutive pairs | Largest original piece, cm² | Largest connected piece, cm² | Total after overlap removal, cm² |
|---|---|---:|---:|---:|---:|
| 0139 | Sheetwalk | 101 / 128 | 165 | 11,712 | 12,857 |
| 0139 | TurnLinks | 109 / 129 | 139 | 9,441 | 12,747 |
| 0332 | Sheetwalk | 57 / 66 | 47 | 1,581 | 1,621 |
| 0332 | TurnLinks | 69 / 74 | 46 | 1,725 | 1,774 |
| 1451 | Sheetwalk | 74 / 90 | 108 | 4,125 | 4,553 |
| 0814 | Sheetwalk | 72 / 79 | 182 | 6,950 | 7,229 |
| MANB | Sheetwalk | 41 / 114 | 153 | 3,725 | 4,592 |

The table measures face components connected through local correspondences. A winding may contain several separate patches. PHercMANB has many short, partial windings. Its 41 joins make a chain of 42 maps.

## What survives the cut?

The editable grid uses a single column cut and an integer row offset per seam. It retains source vertices and leaves unsupported rows open. A winding with two disconnected patches can break a run even when both ends match. The largest connected component therefore matters more than the file width.

| VC3D export | Maps | Seams crossed by the largest component | Area of that component, cm² | Triangles read by VC3D |
|---|---:|---:|---:|---:|
| 0332 Sheetwalk, w053–w054 | 2 | 1 | 91.5 | 618,152 |
| 0332 Sheetwalk | 58 | 56 | 1,558.8 | 10,566,290 |
| 0332 TurnLinks | 70 | 61 | 1,723.1 | 9,001,550 |
| 1451 Sheetwalk | 75 | 50 | 3,643.6 | 29,454,832 |

The official [VC3D converter](https://github.com/ScrollPrize/villa/blob/583a11a/volume-cartographer/apps/src/vc_tifxyz2obj.cpp) read all four exports with hole filling off. Each complete quad produced two triangles. Across these grids the largest coordinate difference from a retained input vertex was 0.002 source voxels. Splitting and rejoining the two-map and 58-map strips reproduced the three coordinate files byte for byte.

## How far can a trace travel?

We followed **2,545 hand-drawn fibres** on five Sheetwalk scrolls. For each fibre we measured its longest continuous run within a given distance of the paper. At 84 µm the sum rose from **26.83 to 28.66 metres**. Supplying the true map order to Winding Join's correspondence matcher gave 28.65 metres.

We set aside PHerc0814 and PHercMANB before fixing the matcher and scorer. On these two scrolls, the automatic and known-order runs agreed to the nearest 0.001 mm at both distances. The gain over separate maps was concentrated in 26 of 564 fibres at 84 µm.

| Five-scroll sum | Separate | RectoBridge | Known order |
|---|---:|---:|---:|
| Longest runs, 42 µm | 9.164 m | 9.319 m | 9.320 m |
| Longest runs, 84 µm | 26.831 m | 28.660 m | 28.646 m |
| Unsupported transitions, 42 µm | 32,731 | 32,165 | 32,152 |
| Unsupported transitions, 84 µm | 61,419 | 60,439 | 60,454 |

A transition counts when two successive samples touch paper but no permitted path connects them. Holes, edge distortion and a change of layer can all break a path. [Per-scroll scores, missed samples and transitions per metre](results/strips.csv)

## Ink at a cut

At **93 seams** we compared the change in Stos ink probability across the seam with the change after shifting the pairing by two rows. Both measurements use the same endpoints. Smaller values mean closer agreement.

| Scan | Windows | Within the left map | Across the join | Two rows off | Within the right map |
|---|---:|---:|---:|---:|---:|
| [0332](results/strip-ink-0332.csv) | 56 | 0.054 | **0.061** | 0.080 | 0.048 |
| [1451](results/strip-ink-1451.csv) | 110 | 0.025 | **0.026** | 0.035 | 0.030 |

The aligned scores agree more closely on both scrolls. On PHerc0332 the seam still shows a larger change than either neighbouring step. [Detector, sampling and controls](STRIP_TESTS.md#ink-and-ct)
