# A path through a disputed section

**[Download the offline branch desk](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/fork.html)** · [100 fibre starts](results/fork_hundred.csv) · [78 shared starts](results/fork_predictions.csv) · [78 corrected starts](results/fork_aligned.csv)

Two unrollings part company. Which of two marks, A or B, stays on the sheet through P? Start with PHerc0139, no. 39, on the 100-place list. OneSheet left this one open. Hide the traces, follow the sheet from P and choose a mark. Switch the traces back on and check the fibre key. The blue path from A returns to the same bright band as P. A dark gap separates it from B.

## A second reading on open cases

At 100 places in PHerc0139, OneSheet returned 54 correct choices, eight errors and 38 blanks. Of those 38, **eight cleared our 0.35 cutoff and all eight agreed with the hand-traced fibre**. Keeping the original answers and filling only those blanks gives 62 correct, eight errors and 30 left open. The same cutoff gives five matches in five suggestions on the 23 blanks of a separate 78-place list with corrected starts. The cutoff was chosen on those 78.

| Input to RectoBridge | Correct if forced | At 0.35 | On blanks at 0.35 | On blanks if forced |
|---|---:|---:|---:|---:|
| 100 on a fibre | 81/100 | 32/35 | 8/8 | 31/38 |
| 78 on a fibre | 58/78 | 28/30 | 5/5 | 19/23 |
| Same 78 at the common point | 39/78 | 14/19 | 1/2 | 15/27 |

All fractions are correct over answered in that column. Use the last column to choose where to look next. Automatically accepting the 38 forced calls adds seven mistakes. At 0.20 the tool offers 28 suggestions there with one error. This looser cutoff was inspected after scoring. For comparison, [Papyrus Ridge's scorecard](https://github.com/waleed2247/papyrus-ridge-tracer/blob/eec19582aa7bc64900b72db244485f4698736d39/continuation/contact139/branch_review/results.json) adds eight correct and one wrong to OneSheet on the 100.

**The common starting point is a poor guide to a particular fibre.** On the 78 shared starts we matched 22/28 within 20 µm, 10/21 across a visible gap and 7/29 elsewhere. With the corrected starts those counts are 22, 15 and 21. The outcomes at shared starts measure agreement with the reference fibre, which may lie on another sheet. In the viewer, use **Compare starts** to see both readings at one place.

## Comparing the same number of answers

| List | Published tool | Its calls | Our top k | Ours on its calls | Difference in accuracy, 95% interval |
|---|---|---:|---:|---:|---:|
| 100 fibre | OneSheet | 54/62 | 57/62 | 50/62 | −1.7 to +12.1 pp |
| 100 fibre | Papyrus Ridge | 35/37 | 33/37 | — | — |
| 78 corrected | OneSheet | 42/55 | 45/55 | 39/55 | −3.9 to +14.9 pp |
| 78 common | OneSheet | 28/51 | 32/51 | 24/51 | −8.2 to +24.6 pp |
| 78 common | Papyrus Ridge | 13/15 | 11/15 | 10/15 | −44.1 to +14.7 pp |

Each method picks its own cases in the first two score columns. OneSheet leads on the specific places it answered. Its three intervals for equal-sized selections all include zero. They use 10,000 paired bootstrap draws of connected groups of places sharing a fibre, keeping both selections fixed. We have 66 groups on the 78 and 100 groups on the hundred. The Ridge scorecard for the hundred provides totals. We use its individual outcomes only where they appear in the shared-start report.

The 100 contain four fibres also present among the 78. Removing them leaves **79/96** correct. The original 100 split evenly between A and B. RectoBridge got 42/50 A and 39/50 B. On the corrected 78 it got 27/44 A and 31/34 B. The split by scroll there is 40/57 on PHerc0139 and 18/21 on PHerc1451. On the common starts it is 30/57 and 9/21 respectively, with 22/44 A and 17/34 B.

## The three traces

[fork.py](fork.py) follows the direction of least intensity change at five settings of blur, spatial support and averaging across planes. Each pass starts five nearby streamlines at each mark and transports them with a second-order integrator. We compare the distance from the central P trace to the traces from A and B over the common span, putting half the weight on the ends. Where the seed bands spread out, a distance difference carries less weight. Large disagreements between the five passes lower confidence. No model fitting or rival answers enter the tracer.

The paths shown are pointwise medians. A trace outside the sampled region uses the nearest boundary slope. **Check a wider cutout** when the viewer flags this. It disables P export if P leaves the image over the shared span. Excluding any of the three displayed paths that cross the edge leaves 71/88 correct on the 100, including 7/7 additions at 0.35. The full counts above keep the edge cases.

## Run

Open the HTML in a browser without a server. Use the layer slider to inspect individual parallel cuts. **Export readings** writes the chosen endpoint XYZ or a question mark. **Export P trace** writes the proposed full-resolution centreline. Neither changes an input mesh.

With [requirements.txt](requirements.txt) installed, score the three frozen tables offline or rebuild the whole desk from CT. The fetch requests 334.3 MiB in 1,319 verified ranges. Keep the cache on a retry and pick an empty output directory.

```sh
python fork_score.py
python fork_bench.py ct-cache replay --fetch --viewer
python -m unittest test_fork
```

For a new dispute use a local level-2 ZYX array at 9.596 µm, either a Zarr array directory or a NumPy file. Supply P, A and B in level-zero XYZ. This command opens case 970 on the PHerc0139 scan 20260102150214.

```sh
python fork_view.py scan.zarr/2 example.html --xyz 17570.0 20755.5 17511.2 17770 20101 17472 17810 20108 17472
```

[Marks](results/fork_marks.csv) and [answers](results/fork_keys.csv) are separate. The benchmark reads answers only to build the annotated viewer. The published measurements use raw interpolated CT. The browser shows compressed, contrast-adjusted copies. [Data sources and terms](NOTICE.md#branch-desk).

## Measurement plan

Use the 78 [places](https://github.com/praysimanjuntak/onesheet/blob/85411606bed2d8204a42daeb0b2bf71276a49328/src/winding/plans/follow-his-places.md) selected for the public comparison on PHerc0139 and PHerc1451. The answers and aggregate reports are public. The predictor receives only the rectified CT and the three points per case. It gets the shared point P, with no access to the hand-traced fibre at the start or at the finish.

[Predictions](results/fork_predictions.csv) use native 2.399 µm scans at level 1, seven sections centred on P. A positive score means AndreasHad04 (A), negative means Abd Elilah (B). Compare with the traced side over **all 78** and the **top 51 and 15** by descending confidence, the same number of answers as the two other published tools. Break any confidence ties in file order. Report each tool's own answered subset and agreement on the same cases separately. Rank by confidence without using scroll or label. Also show the 28 near starts (≤20 µm), cases with a visible gap (>45 µm and darkest ratio below 0.75), and other cases using the public start audit. Repeated places on one fibre should travel together in resampling.

Method and predictions fixed here before computing our comparative scores. A public benchmark, with the limitations of its reference labels.

## Transfer check

Now give the same rule an actual point on a fibre. Use the plane through P and the two marks, with x from P toward their midpoint. Sample five adjacent sections at 9.596 µm, then interpolate their XY grid at 4.798 µm for the original [predictor](https://github.com/sqa2022/rectobridge/blob/3097a6a/fork.py). Having seen results on the 78 [corrected starts](https://github.com/praysimanjuntak/onesheet/blob/85411606bed2d8204a42daeb0b2bf71276a49328/src/winding/plans/follow-his-places/on_fibre.csv), set a review threshold of 0.35. It gives 28 correct among 30 answers there. The new input changes the start, image sampling and plane together.

Apply this unchanged to the [100 other disputes](https://github.com/praysimanjuntak/onesheet/blob/85411606bed2d8204a42daeb0b2bf71276a49328/src/winding/plans/follow-hundred.md) with a single fibre start each on PHerc0139. Score all 100, the 0.35 rule, and the top 62 and 37 for the two published answer counts. Report the same-subset comparisons as well. The reference results are public. These 100 were excluded at the place level from the 78. Check overlap by fibre separately.
