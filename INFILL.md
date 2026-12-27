# How many sheets are missing?

This page covers a single count for each pair of meshes. The [local solver](GAPS.md) also handles a changing number of sheets and includes a review map for all 36 adjacent intervals.

Two surface registrations can have consecutive names and still enclose a sheet of papyrus. In PHerc0139, W046 largely repeats W045. The [earlier report by nerln](https://github.com/ScrollPrize/villa/issues/1547) and [axial checks by mrluker](https://github.com/ScrollPrize/villa/issues/3076) document the problem and the gap before W047. We asked whether a model given just the bracket geometry and the m7 profiles could flag such gaps and place the missing surfaces.

[Download the W046–047 candidate](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/infill-w046.zip) · [Inspect the CT offline](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/infill.html) · [Layer counts](results/infill-count.csv) · [Depth comparisons](results/infill.csv)

## Run the example

In the repository root, use Python 3.11 or 3.12. After installing dependencies this example runs offline on CPU.

```sh
python -m pip install -r requirements.txt "torch>=2.6,<3"
python brackets.py fit results/bracket-46-47.npz proposal
```

The input contains 97,398 rays, their positions in the lower chart and packed m7 samples. The model gave one intervening sheet the highest score (0.832). The resulting TIFXYZ surface has **73,013 vertices, 67,695 complete quads and 25.67 cm²** after screening. Open it in VC3D with PHerc0139 scan 20250728140407. For the full fit, including uncertain areas, choose a fresh directory and add `--threshold 0`.

This sheet has no official intermediate t2 registration to verify it against. The area describes the proposal. Other reconstructions include [Scroll Between](https://github.com/HTC682/scroll-between), [a candidate ink map using Scroll Layers](https://github.com/rotem4997/pherc0139-missing-sheet-ink) and [VOLUTA's whole-scroll reconstruction](https://github.com/AndreasHad04/pherc139-unrolled). The first window in the [offline atlas](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/infill.html) shows equal spacing, Scroll Between and the learned fit. Move through z with the arrow keys and press H to inspect the underlying CT.

## Count first

We trained the model on brackets with zero to three interior registrations. It averages the four count logits over all supported rays, in both directions along the profile, before choosing a count. The count head never receives the expected number or the names of the bounding meshes.

Among **86 brackets** with an expected count from the registrations, the highest score agreed in **85**. These included 23 adjacent controls. W038–041 was the exception. The network favoured three intervening sheets (0.567), while the registrations give two. At the exploratory review threshold of 0.60 the CLI accepts 80 counts, all matching the registration sequence, and asks for a count on the other six. The scores rank hypotheses and are uncalibrated. W046–047 is reported separately.

## Place the sheets

Both methods received the same number of hidden layers here. We used the original Scroll Between bracket construction and intersections. Equal spacing, nearest m7 band and the Scroll Between solver are reruns of the [upstream implementation](https://github.com/HTC682/scroll-between/blob/98a732025d8cf91cda78d758638b38d2959a72ac/between.py). All 63 baseline rows on PHerc0139 agree with their published counts and mean errors to the reported precision.

The metric below counts absolute depth errors above 8 original voxels, about 75 µm, along the same ray. The totals pool all finite reference hits strictly between the endpoints, **before screening**. A target is one interior sheet in one bracket. Several brackets overlap and rays on a surface are correlated.

| PHerc0139 targets | Ray–target pairs | Equal spacing | Nearest m7 | Scroll Between | RectoBridge |
|---|---:|---:|---:|---:|---:|
| Published development, 8 | 507,439 | 23.07% | 12.80% | 7.21% | 6.03% |
| Published extension, 13 | 1,164,584 | 28.69% | 19.73% | 13.73% | 10.98% |
| Published combined, 21 | 1,672,023 | 26.99% | 17.63% | 11.75% | **9.48%** |
| Additional, 100 | 9,946,184 | 23.77% | 17.68% | 9.93% | **9.20%** |
| All 121 | 11,618,207 | 24.23% | 17.68% | 10.19% | **9.24%** |

On the published PHerc0139 cases the learned fit reduced large deviations on **20 of 21** targets and mean absolute error on 19. On the additional set those counts were **82 of 100** and 66 of 100. Across all 121, mean absolute error fell from 3.198 to 3.085 voxels. The share within two voxels rose from 56.81% to 57.15%. The largest benefit is avoiding big mistakes.

![Equal spacing, Scroll Between, learned fit and registered trace at the same CT positions](results/infill.png)

The W049 fit between W047 and W051 remains difficult. Large deviations fell from 36.93% to 28.94%. In the other direction, W026 between W025 and W029 rose from 8.35% to 9.93%. On rays at least 60 voxels long the fit made 1,290 more large errors than Scroll Between, accounting for nearly all of the 1,296 excess errors on that target.

The atlas covers 16 windows and 208 XY sections, including both examples. The locations come from available CT coverage and common surface support. A window shows local texture and sheet placement. Its percentage covers the entire target. All measurements here use PHerc0139. The PHerc1447 case in the upstream study needs its own m7 data and is outside this comparison.

## Fitting details

[The model](infill.py) samples each line in 81 fractions of the distance between the two meshes, with extra context beyond the endpoints. It keeps the physical width in another channel. Spatial convolutions combine evidence across neighbouring rays at two resolutions. A second head predicts a distribution over 65 positions for each requested layer. Training uses cross entropy and the integrated squared difference between predicted and reference cumulative distributions in voxel units.

For each layer we average distributions from the two depth orientations. Starting at the median, four reweighting steps favour a consistent neighbourhood of depths. A spacing constraint preserves order along a ray. The export screen keeps at least 0.60 of the position mass within three voxels, then drops connected patches smaller than 64 complete quads. The screened columns of the CSV use the pointwise mass test alone and the same retained rays for every method.

We trained [one model](infill23.npz) on W023–035 and [one](infill47.npz) on W047–059. Each uses 36 brackets, including six adjacent controls. Testing always uses the model trained outside the entire interval, endpoints included. The two blocks trade roles. This separation applies to our models. The upstream m7 training set may contain related observations. We used the published cases during development. The extra depth comparisons were made after selecting the estimator.

## Reproduce the comparison

Summarize the shipped tables with just Python.

```sh
python infill_report.py results
```

For working with new meshes or reproducing the evaluation, put the pinned [Scroll Between](https://github.com/HTC682/scroll-between/tree/98a732025d8cf91cda78d758638b38d2959a72ac) checkout on the Python path. These commands use a POSIX shell. In PowerShell set `$env:PYTHONPATH = (Resolve-Path ../scroll-between).Path` in place of the export.

```sh
git clone https://github.com/HTC682/scroll-between.git ../scroll-between
git -C ../scroll-between checkout 98a732025d8cf91cda78d758638b38d2959a72ac
export PYTHONPATH="$PWD/../scroll-between"
python infill_report.py results --reference ../scroll-between/scores.csv
```

For a single pair of overlapping PHerc0139 t2 grids, the sampler reads the [m7 mask](ripple.py) at threshold 0.2. Use `--layers 1`, `2` or `3` on the fit command if you have an independent count. Choose `infill47.npz` for brackets near W023 and `infill23.npz` for those near W047.

```sh
python brackets.py sample lower.tifxyz upper.tifxyz sample.npz
python brackets.py fit sample.npz my-fit --weights infill23.npz
```

The full study reads all listed [surface registrations](layers.py), m7 chunks and, for the last two steps, the original CT windows. Keep the cache. The [case list](infill_study.py) omits W026–027 from the adjacent controls because part of its m7 input was missing locally. The 63 brackets with interior references are complete.

```sh
python brackets.py study pairs
python train_infill.py pairs 23 retrained23.npz
python train_infill.py pairs 47 retrained47.npz
python infill_study.py pairs report
python infill_report.py report --reference ../scroll-between/scores.csv
python infill_cuts.py pairs cuts
python infill_book.py cuts report/infill.csv report
```

The evaluation uses the shipped weights. We retrained both models from scratch with the scripts above and matched every saved array on the same CPU setup. [Tests](test_infill.py) check profile alignment, depth reversal, count independence, strict ordering, geometry and the split. [Data credits](NOTICE.md) cover the original inputs, comparison method and derived files.
