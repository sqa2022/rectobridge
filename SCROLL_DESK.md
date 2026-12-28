# RectoBridge Unwrapping

[Rebuild the desk](DESK_REPLAY.md) · [Layer inventory](results/desk-layers.csv) · [Point distances](results/desk-smooth.csv) · [Alert audit](results/desk-defects.csv) · [Independent surfaces](results/desk-strips.csv) · [CT fields](results/desk-fields.csv)

The local reader follows a point from an ink map to a sheet in a scan. The **Registered ink** tab covers 500 primary turns and all 862 secondary pieces across the [five VOLUTA releases](NOTICE.md#turn-refinement-and-scan-atlas). Use **Find nearby layers** to compare the nearest grid nodes on the same and adjacent turns. **Export point** writes the native coordinates and support flags. A file on disk is sufficient to run the reader offline.

**Independent surfaces** opens 11 full scan extents from M7 predictions. A strip across the top shows the fraction of occupied positions as the angular coordinate advances. Click it to select a revolution. The right panel resolves a site to its global column, native XYZ and repair pass. **CT & Reader V5** displays five fields per scan. Scrub the depth slider to see the 21 input planes or switch to a score map.

## Where does the paper lie?

On PHerc0139 we tested four surfaces against 4,189,499 samples on the t2 registrations W023–059. Each comparison includes the same 209 original secondary pieces. The nearest distance is measured to a pair of triangles in every complete cell. Counts below give samples within the specified radius in native voxels.

| PHerc0139 | 1 | 2 | 3 | 6 | Windings improved at 3 |
|---|---:|---:|---:|---:|---:|
| VOLUTA | 1,576,615 | 2,649,981 | 3,287,349 | 3,986,241 | — |
| [Anchored](results/desk-overlap.csv) | 1,588,671 | 2,668,550 | 3,308,977 | 4,006,801 | 37 / 37 |
| [Contact](results/desk-contact.csv) | 1,649,494 | 2,725,607 | 3,337,380 | 4,004,577 | 36 / 37 |
| [Regularized](results/desk-smooth.csv) | 1,652,917 | 2,722,564 | 3,335,152 | 4,002,339 | 37 / 37 |

Contact samples the M7 mask at nine positions along each local normal. It requires a single bounded wall, checks the shift against adjacent sites and keeps a quarter of the original position. Regularization smooths the displacement with a separable three-tap filter and carries a quarter of the local Rim detail when both meshes agree within four voxels. The regularized model followed inspection of the Contact result. W050, the one decline under Contact, changes from 177 fewer hits to 70 more. This is a development comparison on one scroll.

At three voxels the regularized fit gains 128,643 hits and loses 80,840. The 47,803 net gain takes coverage from 78.47% to 79.61%. Among points retained by both surfaces, 117 change nearest turn by more than one. Distance alone cannot establish the winding. The [fibre comparison](results/desk-fibres.csv) uses the same 880 annotated fibres and 799,648 sampled positions across methods, with the original scorer and no secondary layers. [Rim and Anchored](RIM.md) are also evaluated on PHerc1451.

On these fibres the regularized surface keeps 49.01% of samples within a quarter turn of their fibre median, compared with 48.34% for VOLUTA. The paired gain is 0.68 percentage points (95% fibre bootstrap interval 0.50 to 0.85). Within 42 µm the gain is 1.45 points (1.28 to 1.62). At the stricter 17 µm threshold the share falls from 34.21% to 33.80%. Contact alone scores 48.32% on the quarter-turn test. For fibre tracing, Rim still gives the highest quarter-turn result of these variants at 50.79%.

The reader keeps the ink at its source registration. On PHerc0139 primary turns a click displays both fitted coordinates alongside the anchor. The displacement view shows the distance moved by Contact. Other volumes use Anchored. The JPEGs are the published VOLUTA predictions. The desk adds 8,311,390 coarse margin sites across all layers, with separate flags for both extension passes. Newly extrapolated positions carry no new ink evidence.

## Where should a reader check for a jump?

The fold locator ranks local changes in tangent and excess stretch at one and three grid steps. It never estimates a tangent across a missing site. Each turn gets exactly as many alerts as there are valid nodes carrying a source warning (mark 2, 3 or 4). For every surviving defect in each public `by_lot.csv`, we project the reported XYZ to the nearest valid node of the stated turn. The locator sees only geometry and the size of the warning budget.

| Scan | Retained defects | Source mark at node | Fold alert at node | Source within 3 × 3 | Fold alert within 3 × 3 |
|---|---:|---:|---:|---:|---:|
| PHerc0139 | 28 | 16 | 21 | 24 | 26 |
| PHerc1451 | 33 | 14 | 32 | 24 | 33 |
| PHerc0332 | 57 | 21 | 26 | 40 | 39 |
| PHerc0842 | 47 | 29 | 28 | 40 | 44 |
| Total | 165 | 80 | 107 | 128 | 142 |

The two methods agree at 98 sites. The locator gains 47 and misses 20 flagged by the source. A 3 × 3 neighbourhood expands the flagged area differently for each method. The authors' own annotation protocol calls 115 defects marked. It allows different localization and should be kept separate from the exact-node test. The 165 examples are positives from selected windows. They cannot estimate false positives or the global jump rate. Paris 4 publishes a different line-based review and is excluded here.

## What can be traced without starting meshes?

The independent path starts with M7 masks, without initial turns, ink or t2 registrations. Reassemble overlapping exports on an integer angular grid, reject inconsistent overlaps, and test proposed slit repairs against the original binary prediction. Each site needs at least two tangent or interpolation votes. Order must leave five native voxels to the nearest occupied neighbouring winding. Four grid colours give a deterministic sweep. Subsequent colours can see earlier accepted sites.

Across 11 scans (10 catalogue numbers), 381,348,271 sites grow to 394,297,499. The summed area of complete cells rises from 25,849.38 to 27,228.26 cm². Shared edges unite connected components across file boundaries. Touching at a corner does not. The component count falls from 66,244 to 61,028. These are mesh areas, potentially overlapping. A grid slot may hold multiple disconnected pieces. The largest PHerc0139 component grows from 353.72 to 372.30 cm² with the same 8.94-turn span. The earlier [dedicated reconstruction](HELIX.md) has a longer continuous component.

[Slit test](results/desk-cuts.csv) · Remove two adjacent columns in each block of 97 before repair, leaving the M7 volume available. Of 7,888,450 withheld sites, 7,013,159 return, 6,960,578 within three voxels (88.24% of all withheld). 4,414 return more than eight voxels away. This tests recovery of known geometry under an artificial interruption. The same test informed the two-sided rule.

On PHerc0139 the independent mesh reaches 2,408,652 t2 points within three voxels (57.49%), up from 2,383,651. Looking for any candidate in either the Anchored or the independent mesh reaches 3,505,774 (83.68%). A union offers more choices and leaves sheet selection open. Use the single-surface table above for the head-to-head comparison.

## What comes from native CT?

The [55 fields](results/desk-fields.csv) contain 10,789,604 complete normal profiles, each 21 samples deep. Every field is 448 × 448. Each scan starts at the original atlas pick. Four further locations maximize separation in native Z over the 100 largest linked charts with a local support threshold of 0.55. Field selection precedes intensity sampling. Two missing CT block requests stay masked. Reader V5 processes these fixed fields. The five complete ink editions in the first tab have a separate source.

On 1,517,309 checkerboard test pixels the number of central intensities below 70 falls from 135,192 to 63,382 after the [depth adjustment](RIM.md#trace-directly-from-m7). This measures alignment with bright material. Reader V5 sees the unadjusted profiles. No transcription accuracy is inferred from intensity.

**Replay check.** A second end-to-end run on PHerc0490B reproduced all 145 decoded archive entries and every array in the five CT fields exactly. See [inputs, build commands and credit](DESK_REPLAY.md).
