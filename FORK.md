# A path through a disputed section

## Measurement plan

Use the 78 [places](https://github.com/praysimanjuntak/onesheet/blob/85411606bed2d8204a42daeb0b2bf71276a49328/src/winding/plans/follow-his-places.md) selected for the public comparison on PHerc0139 and PHerc1451. The answers and aggregate reports are public. The predictor receives only the rectified CT and the three points per case. It gets the shared point P, with no access to the hand-traced fibre at the start or at the finish.

[Predictions](results/fork_predictions.csv) use native 2.399 µm scans at level 1, seven sections centred on P. A positive score means AndreasHad04 (A), negative means Abd Elilah (B). Compare with the traced side over **all 78** and the **top 51 and 15** by descending confidence, the same number of answers as the two other published tools. Break any confidence ties in file order. Report each tool's own answered subset and agreement on the same cases separately. Rank by confidence without using scroll or label. Also show the 28 near starts (≤20 µm), cases with a visible gap (>45 µm and darkest ratio below 0.75), and other cases using the public start audit. Repeated places on one fibre should travel together in resampling.

Method and predictions fixed here before computing our comparative scores. A public benchmark, with the limitations of its reference labels.

## Transfer check

Now give the same rule an actual point on a fibre. Use the plane through P and the two marks, with x from P toward their midpoint. Sample five adjacent sections at 9.596 µm, then interpolate their XY grid at 4.798 µm for the original [predictor](https://github.com/sqa2022/rectobridge/blob/3097a6a/fork.py). Having seen results on the 78 [corrected starts](https://github.com/praysimanjuntak/onesheet/blob/85411606bed2d8204a42daeb0b2bf71276a49328/src/winding/plans/follow-his-places/on_fibre.csv), set a review threshold of 0.35. It gives 28 correct among 30 answers there. The new input changes the start, image sampling and plane together.

Apply this unchanged to the [100 other disputes](https://github.com/praysimanjuntak/onesheet/blob/85411606bed2d8204a42daeb0b2bf71276a49328/src/winding/plans/follow-hundred.md) with a single fibre start each on PHerc0139. Score all 100, the 0.35 rule, and the top 62 and 37 for the two published answer counts. Report the same-subset comparisons as well. The reference results are public. These 100 were excluded at the place level from the 78. Check overlap by fibre separately.
