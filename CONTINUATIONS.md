# Selecting a continuation across a gap

With multiple observations of the same edge, try [voting across breaks](BATCH.md). The single-location rule below requires no correspondence between target identities at different sites.

## When a shorter candidate list should still work

Use `python tear.py result.json --selective` on a FiberJoin result containing CT extension distances. The first choice is for review. An empty match leaves the pieces separate. A unique winner must have strong fibre continuity and enough geometric support, or a close landing with a clear lead over the next candidate. Adding a distant sheet no longer changes the weight of every other distance.

| FiberJoin trials | Cases | First, recorded → selective | Recorded correct / called | Selective correct / called | Calls after removing all valid candidates, recorded → selective |
|---|---:|---:|---:|---:|---:|
| Original twelve panels | 588 | 395 → 429 | 153 / 155 | 164 / 164 | 5 → 2 |
| Four additional fit panels | 204 | 158 → 164 | 74 / 75 | 78 / 79 | 1 → 1 |
| Combined | 792 | 553 → 593 | 227 / 230 | 242 / 243 | 6 → 3 |

On the original panels, the first choice improves in ten panels and ties in two, including PHerc1667 at 5 mm. We selected the thresholds on those 588 cases. With that rule fixed, we checked the upstream fit panels, which reuse two scrolls but have different cut locations. The first choice there gains eleven cases and loses five. One high-confidence match on PHerc0139 at 5 mm is wrong. Candidate measurements come from [FiberJoin](https://github.com/rotem4997/fiberjoin/tree/cc6408bce26a665351f5901b6f67e05751db65be).

The early `real_tears.json` supplies a separate check. We scored 127 measured locations against the supplied trace distances (under 47 µm), omitting 32 with insufficient surface. The fixed, adaptive and selective rankings give 68, 64 and 65 correct first choices. Selective calls 11 matches, all correct, and makes one call when the true candidates are removed. The upstream file has no recorded combined decision for these rows. Its counts are left blank in [the full table](results/selective.csv).

The score is the positive part of fibre strength minus three times the natural log of distance divided by 180 µm, flooring distance at 20 µm. A match requires strength ≥4.5 and score ≥0, or strength ≥1, score ≥6 and a margin ≥3. A tie or a single remaining candidate never gives a match. Run `python selective_score.py ../fiberjoin/results scores.csv` to check all 17 panels.

## Earlier adaptive rule

[All twelve panels](results/continuations.csv) · [Piece decisions](results/cut-review.csv) · [Earlier fixed scale](FIBRES.md) · [Join two measured surfaces](JOIN.md)

A trace through a tear can end much closer to one candidate than to the others. In that case the distance deserves more weight. When several continuations lie equally close, the fibre measurement helps separate them.

[Run FiberJoin](https://github.com/rotem4997/fiberjoin/tree/cc6408bce26a665351f5901b6f67e05751db65be) to measure the candidates. RectoBridge reads just the fibre strengths and distances from the extension. Use the names to identify the chosen pieces after ranking. Neither the scroll name nor the order of the candidates enters the score.

```sh
python tear.py result-with-ct-extension.json --adaptive
python crease.py tests.json
```

The first command returns a first choice for review and an optional match. The second takes a separate `fiberjoin pieces --report tests.json` report and groups its pairs by action. Both leave the source grids and links untouched.

## Which candidate comes first?

We scored every measured trial in the four real-tear panels, the six fresh 2 and 5 mm gap panels and the two PHercParis4 hidden-gap files. A trial can have several correct answers. Each first choice earns at most one hit. The baseline uses FiberJoin's recorded combined decision. The adaptive and fixed columns rerank its measurements.

| Panel | Cases | FiberJoin | Fixed | Adaptive | Adaptive gains / losses against FiberJoin |
|---|---:|---:|---:|---:|---:|
| PHerc0139 tears | 66 | 41 | 44 | 43 | 6 / 4 |
| PHerc0172 tears | 20 | 8 | 10 | 10 | 2 / 0 |
| PHerc1667 tears | 51 | 29 | 33 | 34 | 6 / 1 |
| PHerc0009B tears | 21 | 17 | 16 | 18 | 2 / 1 |
| Six gap panels | 311 | 223 | 236 | 234 | 25 / 14 |
| PHercParis4 | 119 | 77 | 85 | 86 | 12 / 3 |
| Total | 588 | 395 | 424 | 425 | 53 / 23 |

The adaptive option leads the recorded decisions on eleven of twelve panels. PHerc1667 at 5 mm drops to 16/34 versus 17/34. On PHerc0009B the nearest CT candidate alone gets 18/21. The adaptive score recovers that count. Over all panels the two RectoBridge rules differ by one correct first choice.

For each candidate take its distance in micrometres with a floor of 20. The fixed score subtracts 2.5 times the log of distance divided by 180 from the positive part of the fibre strength. The adaptive rule raises 2.5 to the ratio of median distance to nearest distance when that ratio is larger. A tie produces no first choice. A match must also satisfy the [original rule](FIBRES.md), have the same winner under both scores and reach a fibre strength of four.

## When should a link go to review?

The numerator counts correct matches and the denominator counts all matches. For the last two columns we remove **every** correct candidate and count how often a match is still proposed. FiberJoin supplies its recorded removal control. We rerun the adaptive rule from scratch on each reduced list.

| Cases | FiberJoin matches | Adaptive matches | FiberJoin absent calls | Adaptive absent calls |
|---|---:|---:|---:|---:|
| 158 real tears | 20 / 20 | 22 / 22 | 0 | 0 |
| 311 masked gaps | 92 / 93 | 80 / 80 | 3 | 0 |
| 119 PHercParis4 | 41 / 42 | 42 / 43 | 2 | 2 |
| All | 153 / 155 | 144 / 145 | 5 | 2 |

The stricter rule makes ten fewer calls and loses nine correct links. Its one incorrect match is on PHercParis4 turns 028–045. Each Paris panel also gives one false call when the correct candidates are removed. The original fixed rule gives 175/179 with twelve absent calls.

We changed the distance weight after inspecting the four tear panels, including PHerc0009B. We raised the match threshold after checking the six masked-gap panels. The two Paris panels were then run with those decisions fixed. Different gaps on a scroll can share source material. These results condition on the candidates that FiberJoin measured.

## Cuts where sheets touch

The separate [0.7.0 experiment](https://github.com/rotem4997/fiberjoin/tree/cc6408bce26a665351f5901b6f67e05751db65be/results/0.7.0) tests a change of layer inside a gap. We leave direct `join` decisions alone. For `likely`, keep the provisional pair if the longer CT trace is within 30 µm or the median strength is at least two. Otherwise flag it for review. Other dispositions stay out of the queue. The filter never promotes a refused pair.

| Test | Correct kept / original | Wrong kept / original, both wraps listed | Wrong kept / original, true wraps hidden |
|---|---:|---:|---:|
| Sheets touching at cut | 72 / 77 of 173 | 0 / 0 of 173 | 0 / 2 of 173 |
| Ordinary cuts | 69 / 74 of 138 | 0 / 0 of 128 | 0 / 0 of 128 |

We selected this review rule after inspecting the released decisions. It sends ten correct and two wrong links to review. The test above follows the release convention for wrong cuts, separation at least 47 µm. For the twelve closer cases, the original accepts two and the filter still keeps one. The [cut table](results/cut-review.csv) reports these separately. A correct cut here means the pieces follow the same input trace.

## Reproduce

Use the pinned upstream revision to keep input lists and measurement precision fixed. The script needs only the published reports, with no CT download. It reads `0.3.0/*tears*.json`, the six root-level `fresh_*.json` files, both `PHercParis4/hidden_gaps_*.json` files and `0.7.0/answers.jsonl.gz` under the FiberJoin results directory.

```sh
python continuation_score.py ../fiberjoin/results audit
python -m unittest test_tear test_crease
```

[Source and licence information](NOTICE.md)
