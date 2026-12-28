# Which sheet continues across a break?

A torn edge can be clear in one strip and ambiguous in the next. Use the clearest strips to support a decision elsewhere on the same side. This needs persistent IDs for the candidate surfaces and several measurements along a source. For one break or a set of unrelated fragments, use [the single-site rule](CONTINUATIONS.md).

```sh
python continuations.py observations.json
python continuations.py observations.json --radius 2048
```

Pass one panel of [FiberJoin](https://github.com/rotem4997/fiberjoin/tree/cc6408bce26a665351f5901b6f67e05751db65be) measurements at a time. Each item of `trials` needs a source ID, a side, a location (`centre`, `edge`) and three equal length lists (`names`, `strength`, `from_extension_um`). Keep different scans separate. The optional `scroll` field also separates sources. No grading fields are required. Output follows input order.

- **review** gives the first choice. Compare it to **local** to see whether the neighbours changed the decision.
- **match** recommends a continuation on a stable track. Use **guarded** when a trace might jump sheets. A null decision leaves the gap open. The command never changes a mesh.

A strip scores each candidate by its positive fibre signal minus three times the log of its distance in µm divided by 180, with a distance floor of 20. A unique winner gets a vote equal to its lead, capped at three. Only local winners vote. The score at a new site can gain up to six from other sites more than 128 grid units away. The same source and side are required. A tie within 1e-9 or fewer than two options yields no decision.

A local winner with signal at least 4.5 and a nonnegative score is an anchor. If it wins the vote too, both policies accept. Otherwise a match needs a pooled margin of three plus a local score of at least two with one supporting anchor or at least zero with two. Guarded mode also requires the local winner to lead by at least one and anchors to bracket the site in (centre, edge) order.

## Replaying 17 panels

[Panel counts](results/batch.csv) · [Sensitivity to broken tracks](results/track-switches.csv)

| Cases | n | FiberJoin first | Local first | With other sites | Correct / matched | Correct / guarded |
|---|---:|---:|---:|---:|---:|---:|
| Measured tears in four scrolls | 158 | 95 | 103 | 134 | 30/30 | 19/19 |
| Fresh 2 and 5 mm gaps | 311 | 223 | 238 | 277 | 103/103 | 71/71 |
| PHercParis4 hidden gaps | 119 | 77 | 88 | 118 | 77/77 | 53/53 |
| Additional fit panels | 204 | 158 | 164 | 178 | 85/85 | 56/56 |
| All with recorded decisions | 792 | 553 | 593 | 707 | 295/295 | 199/199 |
| Early tears with distance labels | 127 | — | 65 | 89 | 17/17 | 11/11 |

The 17 files contain 281 source-side groups. We used these panels to develop the rule. The grouped method has additional observations unavailable to a single-break matcher. It reuses FiberJoin's measurements, including the extension distances. Only cases with measurements enter the table. For the early file we skip 32 unmeasured cases, grade at less than 47 µm and leave the missing original decisions blank.

Of 919 sites, 836 have a separated peer whose winner is present. Using neighbours gains 154 first choices and loses 16. The PHerc0172 held-out tear panel drops from 10 to 9 relative to the local method. Removing all correct candidates gives zero matches both when only the focal list is changed and when the entire panel is changed.

## What carries the information?

Every replay separates source and target ID spaces. Even if the source string is the correct answer in the original file, the two labels have no shared value. Shuffle candidate order, reverse the observations and assign fresh opaque IDs. All decoded decisions agree. The scorer receives no distances to the truth.

Across 919 locations, first choices rise from 658 to 796. Limiting votes to identical candidate sets still gives 715. Earlier locations alone give 747, limiting the radius to 2,048 gives 735, and increasing minimum separation to 512 gives 788. Randomly reassigning each peer's winning vote among its own candidates while keeping the focal measurement intact gives 597.05 on average over 20 seeds.

## When a trace changes sheets

We deliberately broke target identity by cycling the IDs in a section of each track, leaving local measurements and their correct answers paired. Each test runs 20 permutations of the same 919 sites. The totals count decisions across repeats, not independent samples.

| Synthetic error | Changed sites per run | Wrong / matched | Wrong / guarded |
|---|---:|---:|---:|
| Second half switches | 467 | 41/5,072 | 0/3,858 |
| Middle switches and returns | 297 | 40/5,309 | 0/3,891 |
| One random position per eligible track | 201 | 28/5,340 | 0/4,027 |

We tuned the guard on the first two patterns, then tested one-position slips with separate seeds. These changes test correspondence errors without introducing new CT measurements. A wrong local anchor can still mislead both policies.

```sh
python batch_score.py ../fiberjoin/results batch.csv
python switch_score.py ../fiberjoin/results switches.csv
python -m unittest test_continuations
```
