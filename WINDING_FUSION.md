# Following a winding through a gap

Look just above the amber line on the left. A short black gap cuts through the horizontal fibres. The right side shows the same part of PHerc1451 after fitting a second trace to the scan. The fibres now run through the gap.

![PHerc1451, winding 48. The same field on the page and in the roll.](results/winding/PHerc1451-field.jpg)

The top row shows the flattened surface and the bottom row a single CT slice. The coloured points mark where the surface meets the slice. Each column uses the same contrast settings.

We start with a VOLUTA grid and find where Sheetwalk follows the same turn. The fit uses nearby agreements to carry the second grid into a gap and adjusts the added surface against the M7 prediction. In this [PHerc1451 window](results/winding/PHerc1451-field.json) the mapped fraction rises from 85.40% to 90.89%. On [PHerc0332](results/winding/PHerc0332-field.jpg) it rises from 85.18% to 91.67%. We chose the window on each middle turn with the largest gain among those already over 85% mapped.

## Follow a point through the scan

The primary map of PHerc0332 leaves a gap at slice 6063. The turquoise points below follow a second trace into that gap. The last panel shows the same points along the surface.

![PHerc0332 at level 2, slice 6063, from the CT to the surface](results/winding/PHerc0332.png)

From left to right, the CT section alone, the primary turn, the added patch, and a projection through seven samples normal to the patch. On PHerc1451 both maps reach the window. Amber marks the primary turn.

![PHerc1451 at level 2, slice 11585, with the two surfaces overlaid](results/winding/PHerc1451.png)

Download an HTML file and open it locally. Move the slider through 25 sections or point at the surface to read its scan coordinates. The matching TIFXYZ crops open in VC3D. Each contains 441 vertices and 800 triangles.

| Scan | Level-zero centre, XYZ | Section viewer | Surface |
| --- | --- | --- | --- |
| PHerc0332 | 3803.4, 7533.3, 24250.7 | [HTML](results/winding/PHerc0332.html) | [TIFXYZ](results/winding/PHerc0332.zip) |
| PHerc1451 | 9589.5, 9244.2, 46339.8 | [HTML](results/winding/PHerc1451.html) | [TIFXYZ](results/winding/PHerc1451.zip) |

## Can a reader follow the same fibre?

A hand-drawn fibre should stay on one winding as the paper turns. On the published PHerc1451 test, **18,219 of 38,898 samples** stay within a quarter turn of their fibre's median, up from 16,100 with VOLUTA. Of the 85 fibres, 73 improve, ten lose samples and two stay even.

| PHerc1451 · 85 fibres | Within ¼ turn | Within ½ turn | Within 42 µm | Bracketed |
| --- | ---: | ---: | ---: | ---: |
| Sheetwalk | 30.28% | 51.70% | 40.25% | 85.78% |
| TurnLinks best | 38.69% | 59.89% | 49.32% | 82.33% |
| VOLUTA | 41.39% | 59.45% | 51.76% | 78.89% |
| [Rim](RIM.md) | 45.13% | 62.23% | 55.05% | 82.95% |
| Local vote | 46.17% | 64.52% | 56.33% | 88.60% |
| **Fitted patches** | **46.84%** | **64.43%** | **56.63%** | **88.32%** |

The vote covers slightly more paper. The fit gains most at the tighter thresholds. The gain over VOLUTA at a quarter turn is **5.45 percentage points** (95% paired bootstrap interval 3.77–7.03). On the broader PHerc1451 sample it is 4.75 points (4.40–5.10) and on PHerc0332 it is 5.99 points (5.45–6.56).

| Other fibre sets | Samples | Within ¼ turn | Within ½ turn | Within 42 µm |
| --- | ---: | ---: | ---: | ---: |
| PHerc1451 · 757 fibres · VOLUTA | 515,876 | 45.30% | 62.97% | 53.87% |
| PHerc1451 · fitted patches | 515,876 | 50.05% | 67.17% | 58.25% |
| PHerc0332 · 303 fibres · VOLUTA | 234,912 | 50.13% | 68.33% | 57.72% |
| PHerc0332 · fitted patches | 234,912 | 56.12% | 73.16% | 63.08% |

We used both PHerc1451 sets during development. The 757-fibre sample overlaps the 85-fibre test. Both tables use the [spiral-fit-repair scorer](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair/tree/3842f827aa9f30bc022fc6a98f9697b3b5e254e0). Every sample counts, including those missing a surface on one side.

**Starting with guided surfaces.** TurnLinks used fibre annotations to number the AxWraps surfaces on PHerc0332. With those maps as the input, the quarter-turn score rises from 63.40% to 63.70% and the 42 µm score from 69.09% to 69.37%. Voting alone gives the same rounded scores here. The TurnLinks best editions also use annotations. The point reader below brings the two scores to 64.40% and 70.13% on the fitted AxWraps surface.

[All methods and thresholds](results/winding-fibres.csv) · [Paired comparisons](results/winding-paired.csv) · [Reproduce the measurements](WINDING_REPLAY.md)

## Where a trace changes layers

You can query the winding on either side of any XYZ point. The [point reader](winding_phase.py) pools distances to nearby tangent planes on each winding. It works one point at a time, without seeing the next position on the fibre.

We looked for a sudden change of at least three quarters of a turn between two stable groups of three consecutive samples. Each row uses the same positions for all methods. The counts flag places to inspect in the scan.

| Fibre set | Shared length | VOLUTA | Rim | Vote | Fitted | Fitted with point reader |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PHerc1451 · 85 | 1.96 m | 64 | 65 | 61 | 67 | 60 |
| PHerc1451 · 757 | 27.43 m | 750 | 750 | 738 | 779 | 712 |
| PHerc0332 · 303 | 12.53 m | 317 | 287 | 276 | 275 | 292 |

Pooling helps on PHerc1451. On PHerc0332 the individual fits have fewer abrupt changes. [Review locations in XYZ](results/winding-review.csv) · [Counts per metre](results/winding-changes.csv)

## From a scan to an editable panel

[Download a panel by scan](PANELS.md). Each file contains the largest panel traced from a full M7 prediction, the mapping from scan to page and a set of UV controls. Export the flattened grid for VC3D with Python and the [project dependencies](requirements.txt).

~~~sh
python winding_panel.py results/panels/PHerc0125.zip page
~~~

## Joining existing winding maps

The [route files](results/routes) cover 13 TurnLinks and eight Sheetwalk scrolls. They contain ordered lists and paired seam coordinates. Start with a route if you already have the corresponding winding grids.

We shuffled **2,147 maps** and linked their ends by geometry. All **1,845 accepted seams** connect neighbours in the published winding order. The result has 302 paths, counting isolated maps. The largest connected region grew on all 21 scrolls. On PHerc0125 it grew from 235 to 13,471 cm², with 14,925 cm² of mesh after subtracting seam overlap.

A second check follows hand traces across 345 seams on five Sheetwalk scrolls. At 84 µm, 943 trace–seam pairs span a join and extend the run on both sides. These crossings cover **246 seams**. At 42 µm, 277 pairs cover 141 seams. Moving the contact points halfway along the second edge gives zero crossings at both tolerances.

[Areas and path lengths](results/winding-paths.csv) · [Crossings per scan](results/winding-crossings.csv) · [Edit a strip](STRIPS.md) · [Inputs and licences](NOTICE.md#winding-details)
