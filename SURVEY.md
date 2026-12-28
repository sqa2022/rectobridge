# Unwrap a box or read a CT crop

[Five-box comparison](results/box-trials.csv) · [26 regions](results/survey-results.csv) · [28 CT runs](results/direct-results.csv) · [Raw CT evaluation](results/cube-scores.csv)

Choose a route based on the input. With the M7 surface prediction, trace all visible sheets in a large rectangular box. With CT alone, run a small learned detector on a local volume, trace its ridges, render the best-supported large chart and optionally run Reader V5. Both paths use the same compressed surface format. Neither needs a hand-placed seed, scroll centre or winding number.

For a second pass on the same masks, [trace staggered views and join them](STAGGER.md). The comparison with First-pass Sheets uses exact triangle intersections.

## Start with one scroll

Install [the dependencies](requirements.txt). The CT route also needs PyTorch. The benchmark used Python 3.12 and PyTorch 2.8 on CPU. All output directories should be new. Only commands with `--fetch` download CT or M7 blocks.

```sh
python -m pip install -r requirements.txt torch
g++ -O3 -std=c++17 -fPIC -shared radial.cpp -o libradial.so
python survey.py trace PHerc0139 masks region --library ./libradial.so --fetch
python survey.py export region/PHerc0139.zip largest --limit 3
python read_volume.py ct --example PHerc0139 --library ./libradial.so --cache chunks --fetch
RADIAL_LIB=./libradial.so python -m unittest test_survey
```

Omit `--limit` to export all charts to TIFXYZ. To trace your own level-zero uint8 ZYX TIFF, provide the native origin and voxel size in microns. The viewer treats Z=0 as missing. Use a positive Z origin. Each side should be a multiple of eight from 128 to 512.

```sh
python read_volume.py local --tiff crop.tif --pitch 9.362 --origin 7552 3712 4096 --library ./libradial.so
```

For an offline ink reader, install [Domenico Russo's Reader V5 and weights](LEAVES.md), then run the following commands. The second command creates `direct.html`, an offline viewer with five selectable CT layers, a coordinate probe and 16-bit ink scores, and `direct-samples.zip`, the selected meshes and maps. The program checks the exact model digest. The CT and M7 manifests specify different regions.

```sh
python read_volume.py readings --example all --library ./libradial.so --reader reader-v5.pt --cache chunks --fetch
python direct_book.py readings review
```

## A comparison with two public tracers

We ran the [AllSheets evaluator](https://github.com/JorisViaudQuantAI/allsheets/tree/c2194d303a7714ddd40ed2f695f99903c23b1347/benchmark) on the same five reference meshes, origins, extents and voxel sizes. AllSheets and VC3D columns are the authors' published values. VC3D started with six seeds on the reference. Both automatic methods trace many layers. Each box contributes one vote in the mean. We used these boxes to compare settings. The differences here are development results.

| Coverage within three voxels | AllSheets | VC3D | RectoBridge |
|---|---:|---:|---:|
| 0 · PHerc0139 W028 | 80.4% | 49.6% | 81.4% |
| 1 · PHerc0139 W039 | 74.8% | 55.9% | 76.2% |
| 2 · PHerc0211 | 76.6% | 58.3% | 78.2% |
| 3 · PHerc0814 | 57.7% | 63.4% | 58.0% |
| 4 · PHerc0500P2 | 37.3% | 81.6% | 76.6% |
| **Mean** | **65.36%** | **61.76%** | **74.08%** |

PHerc0500P2 accounts for most of the gain. Without it, the four-box means are 72.38% for AllSheets and 73.45% for RectoBridge. The advantage on PHerc0814 is only 0.3 percentage points. The seeded tracer covers more of the last two references.

| Five-box average | AllSheets | VC3D | RectoBridge |
|---|---:|---:|---:|
| Coverage within six voxels | 79.78% | 75.00% | 89.34% |
| Minimum greedy pieces for 90% of covered area | 5.0 | 3.4 | 4.4 |
| Coverage by the largest contributor | 24.70% | 33.44% | 27.00% |
| On-sheet, the above 90% set | 69.94% | 85.76% | 78.22% |
| On-sheet, all touching meshes | 50.00% | 79.78% | 48.54% |

The last two metrics count nearby excursions off the reference. The all-mesh measure includes a neighbouring winding with 200 or more matching samples. Our all-mesh ratio falls on four of five boxes. On PHerc0814 it is 33.9%. That makes the shape of the candidate and its contact with neighbours important when deciding which surfaces to keep. [Individual contributors](results/box-scores.json).

The level-one tracer follows M7 runs from two perpendicular views. For each rim step it extrapolates from pairs of measured neighbours and looks up the nearest active run within four native voxels. A proposal must agree with adjacent depths. It blends the observed depth with the prediction and clips to the volume. The last pass retains connected pieces of at least 0.3 cm². The initial version without growth averaged 72.56% coverage and 53.28% on-sheet across touching meshes. One step reached 73.18% and 51.18%, three reached 73.86% and 49.22%. The [trial table](results/box-trials.csv) also includes exploratory cost, trimming and finer sampling runs. The final bounded run limits every new depth to the last valid voxel. The code reads the exact hashed mix of level-one M7 blocks and decimated level-zero blocks in the two PHerc0139 windows.

```sh
git clone https://github.com/JorisViaudQuantAI/allsheets
git -C allsheets checkout c2194d303a7714ddd40ed2f695f99903c23b1347
python box_trace.py 3 inputs b3.zip --library ./libradial.so --fetch --benchmark allsheets/benchmark
```

Use IDs 0 through 4 from the table. If you already have a ZIP, omit `--library` to score it with the same reference. [Block checksums](results/box-inputs.csv) · [Scans and segment paths](results/box-locations.json).

## How far does the regional survey reach?

Each of the [26 volumes](results/survey-boxes.json) spans 2,304 × 3,072 × 3,072 native voxels. These are regions of scrolls. The selection favours places with many ATLAS labels in the middle slab. The trace itself uses only the M7 data, its voxel size and the box. PHerc0009B and PHerc1451 lack a matching scan ID for this survey. The CT experiment below includes them.

* 1,248 level-two M7 blocks. 589.26 seconds in the cached runs.
* 56,875 charts and 250,850,515 vertices. Gross area 14,587.48 cm². Charts at least 0.3 cm² account for 9,277.66 cm². The largest is 6.25 cm². Charts can overlap and include errors. The gross area does not measure unique papyrus or readable text.
* 3,043 registered ATLAS strips wholly inside these boxes with eight voxels to spare. We compare every fourth sample in both directions, using 336 points per strip. A match needs a complete quadrilateral, absolute normal cosine of at least 0.85 and an axial difference up to eight. We project that difference onto the local normal.
* Among 1,022,448 points, 55.38% were within two voxels, 69.16% within three and 81.07% within six. The best single piece for each strip covers 61.39% at three. On the original eight test scrolls the three-voxel figure is 69.07%. PHerc0268 and PHerc0490B are the weakest cases at 13.59% and 19.70% on three and eleven strips.

These numbers use a different estimator from the five-box comparison. We provide [the strip rows](results/survey-hits.csv), [computed archives' sizes and SHA-256 digests](results/downloads.csv) and [source digests](results/survey-blocks.csv). ZIP timestamps may change byte hashes on re-creation. Compare decoded coordinates for a numerical replay. The archives store a JSON index and row differences of quarter-voxel depths. The grid pitch is eight voxels. Preserve zero as missing when decoding. The area calculation integrates complete faces in the native XYZ system.

```sh
python survey.py trace all masks regions --library ./libradial.so --fetch
python slab_score.py strips regions hits.csv
```

Use the pinned [ATLAS extraction](REPRODUCE.md#source-grids) for `strips` here and in the training example.

## From raw CT to the reader

The detector has four 3D convolution layers followed by a pointwise output. Training uses narrow bands around 28 ATLAS annotations on 14 scrolls. Eight examples on two additional scrolls select the checkpoint at step 400 of 650. At inference we average four reflections, select local ridges, trace them and remove overlapping views. The tiler includes the full model receptive field. The tests compare tiled and whole predictions.

[The cube study](results/cube-scores.csv) uses 129³ crops centred on ATLAS labels. Of 220,804 interior test vertices on 80 strips across eight disjoint test scrolls, 137,137 (62.11%) are within three voxels of a traced chart. A single chart per crop reaches 114,219 (51.73%). The other twelve extra regions are kept separate. [Training and test locations](results/cube-location.csv) · [Sources](results/cube-sources.csv).

```sh
python tissue.py strips chunks fitted.npz --fetch
python tissue_score.py results/tissue.npz ./libradial.so strips chunks cube-test --split train val test extra --fetch
```

The [28 end-to-end runs](results/direct-cases.csv) take the largest available contiguous cube of two to four cached blocks per side, breaking ties by distance to the scan centre. There are 25 crops of side 256, two of side 384 and one of side 512, all level zero. [318 source checksums](results/direct-blocks.csv). Across all 28 runs we obtained 3,806 candidate charts covering a gross 31.30 cm². Every largest candidate had at least 1,024 supported samples. Those 28 selected surfaces account for 1.45 cm² and 1,531,872 supported samples. The elapsed time in the [run table](results/direct-results.csv) totals 245.44 seconds from cached inputs after loading the models.

An ink score uses a 21-layer stack at native offsets along the normal, with at least 20 measured nonzero samples at each displayed pixel. Inspect the CT, surface support, and both orientation scores. These small windows lack ground-truth ink labels. The scores indicate where to look. For paired reader measurements and larger renders, see [eight turns of PHerc0139](LEAVES.md).

[Attribution and terms](NOTICE.md)
