# Which patch continues across a tear?

For the later distance rule, twelve candidate panels and a check on the 0.7.0 piece reports, see [selecting a continuation](CONTINUATIONS.md). The fixed-scale results below record the original experiment.

[Four tear panels](results/tear-study.csv) · [Three PHerc0139 branch tests](results/fork-witness.csv) · [Try the local CT tracer](FORK.md) · [Join partial grids](STAGGER.md)

## Triage from a candidate list

[FiberJoin](https://github.com/rotem4997/fiberjoin/tree/cc6408bce26a665351f5901b6f67e05751db65be/results/0.3.0) publishes trials with a fibre score and the distance from a CT extension to each candidate. [The ranker](tear.py) takes those two measurements as inputs. It depends on FiberJoin for the candidate set and measurements. The baseline columns use the original combined decisions stored in each trial.

| Scan | Trials | FiberJoin first | New first | Original confident | New confident | Correct among new confident |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0139 | 66 | 41 | 44 | 13 | 15 | 15 |
| PHerc0172 | 20 | 8 | 10 | 2 | 2 | 2 |
| PHerc1667 | 51 | 29 | 33 | 2 | 8 | 8 |
| PHerc0009B | 21 | 17 | 16 | 3 | 0 | 0 |

We chose the rule on the first three panels. It finds 87 of 137 first choices, up from 78. On PHerc0009B we used the frozen rule once. It loses one first choice and makes no confident call. Across the four panels, removing every true candidate before ranking produces zero confident calls. This check reuses each trial's remaining measurements.

Score a candidate by its positive fibre strength minus 2.5 times the natural log of its distance in µm divided by 180. Distances below 20 µm tie on distance. For a unique top choice among at least two candidates, show the name under `review`. Return a `match` when strength reaches 4.2, or when strength is at least 3, distance at most 250 µm and the lead at least 2. The command leaves the grids intact.

```sh
python tear.py result-with-ct-extension.json
python tear_score.py fiberjoin/results/0.3.0 tear-study.csv
python -m unittest test_tear
```

Each entry in the `candidates` array needs `name`, `strength` and `from_extension_um`. The evaluation command uses the four original trial files at the linked revision.

## Choosing a side from winding geometry

For the same start P and endpoints A and B as the [fibre desk](FORK.md), we also asked which endpoint lies closer to the same reconstructed turn as P. The [TurnLinks meshes](https://github.com/marttibot/turnlinks-data/tree/6a6490ad6c4f34c2eec0d06fdd2469925b979c91) supply 130 automatic and 126 assisted windings of PHerc0139 in scan 20260102150214. We use this scan for all three columns of evidence. The [geometry probe](turn_probe.py) and the endpoint decision are ours. These numbers evaluate our use of the released surfaces.

| Places | Local CT | Automatic geometry | Assisted geometry | Combined |
|---|---:|---:|---:|---:|
| 100 fibre starts | 81 | 81 | 83 | 84 |
| 57 corrected starts | 40 | 47 | 40 | 48 |
| Same 57 at the common point | 30 | 35 | 31 | 35 |

For each mark, intersect the winding at its Z coordinate and find the closest point on a complete XY segment. For each endpoint, take the minimum joint Euclidean distance over allowed winding IDs. The ID changes by one across the polar cut, according to the scan's chirality. Add half the hyperbolic tangent of the summed B-minus-A margins divided by 36 to the signed CT confidence. A positive result votes A. The two reconstructions share evidence. The assisted version uses prior unrollings and human fibre information. This retrospective combination gains just one decision over the best individual column on each fibre-start list. The two 57-place rows describe the same fibres.

Use both parts of each PHerc0139 winding ZIP from the linked commit. Keep the original file names. The probe checks archive hashes and scan coordinates. The local predictions and marks are in [results](results).

```sh
python turn_probe.py turnlinks-data automatic.csv
python turn_probe.py turnlinks-data assisted.csv --best
python fork_witness.py automatic.csv assisted.csv fork-witness.csv
python -m unittest test_turn_probe
```
