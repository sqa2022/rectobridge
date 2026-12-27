# How much of a winding stays in one piece?

[**Download 41 TIFXYZ surfaces**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/radial-vc3d.zip) · [**Open the CT review offline**](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/radial.html) · [All 596 charts](https://github.com/sqa2022/rectobridge/raw/refs/heads/main/results/radial-scan.zip)

Start with **RB0139-0007**. It spans 8.22 cm² in PHerc0139 and passes through a gap in the W023–059 registrations. Open the first comparison in the downloaded HTML. At XYZ **4388, 4146, 7344** two separate reconstructions place the paper surfaces within one voxel of each other. Move the slice to check where the traces go. Sheet 0241 shows a much harder region.

The ZIP contains a `segments` directory for review in a separate copy of the 9.362 µm volume package. Each folder has `x.tif`, `y.tif`, `z.tif` and `meta.json`. These are geometries in level-zero coordinates. Use the actual XYZ values to measure lengths. The nominal pitch describes the rows. Column pitch varies with the radius.

![Matched CT fibres and axial cuts for two agreements and a bend with large differences](results/radial.jpg)

## Two boxes with a published comparison

[Joris Viaud's AllSheets benchmark](https://github.com/JorisViaudQuantAI/allsheets/tree/c2194d303a7714ddd40ed2f695f99903c23b1347/benchmark) asks whether tracing without seeds can recover a trusted segment. We used its two PHerc0139 boxes, crop dimensions, M7 level, t2 references, 0.3 cm² threshold and original evaluator. AllSheets and VC3D scores come from [the published runs](https://github.com/JorisViaudQuantAI/allsheets/blob/c2194d303a7714ddd40ed2f695f99903c23b1347/benchmark/results/results.json). The VC3D run used six seeds on the reference and the first growth stage. We developed our tracer on these two boxes. The other three scrolls in that benchmark are outside this comparison.

| Box | Method | Within 3 | Within 6 | Pieces for 90% ↓ | Largest | On sheet | All meshes |
|---|---|---:|---:|---:|---:|---:|---:|
| W028 | VC3D | 49.6% | 56.5% | 4 | 19.0% | 90.8% | 80.5% |
| | AllSheets | 80.4% | 91.6% | 6 | 31.8% | 75.3% | 57.1% |
| | RectoBridge | **81.8%** | **91.8%** | **3** | **48.0%** | 88.4% | 65.5% |
| W039 | VC3D | 55.9% | 63.2% | 4 | 21.1% | 95.7% | 90.3% |
| | AllSheets | 74.8% | 86.0% | 7 | 22.1% | 77.9% | 63.8% |
| | RectoBridge | **76.8%** | **87.8%** | **2** | **40.5%** | 78.9% | 66.6% |

The main gain is continuity. In W039 one piece covers 40.5% of the reference. Two cover at least 90% of the recovered part. The VC3D pieces have higher on-sheet fractions in both boxes.

- Coverage checks a distance of 3 or 6 voxels along the estimated normal, with lateral displacement at most 5 and a search radius of 8.
- The scorer greedily adds pieces by uncovered area. Its on-sheet ratio compares nearby hits to offsets of 8–60 voxels within a 300-voxel neighbourhood of a hit. The last column admits any mesh with at least 200 hits. It also counts adjacent layers where the scroll is compressed.
- Every qualifying connected output was exported, 171 meshes for [W028](results/radial-w028.zip) and 198 for [W039](results/radial-w039.zip). We decoded the archives to TIFXYZ before scoring. [Scores, file digests and piece counts](results/radial-scores.json).

## From an M7 mask to individual pieces

1. Choose one approximate scroll centre from an axial slice. Here it is (3050, 3500) in XY, fixed across the stack. One ray starts at positive Y and rotates towards positive X. The cut at angle zero stays open. Each run of 1–20 foreground samples gives a candidate at its midpoint.
2. Match peaks along both angle and Z. A third ray halfway along each edge checks whether the local ridge follows the proposed connection. Rank by that residual, the radius change and changes in thickness. Require mutual best matches and favour edges whose neighbouring square closes by both routes.
3. Merge the best connections first. A chart can own only one peak at any (angle, Z) site. This keeps two sheets that touch from collapsing into one when their projected domains overlap.
4. Fill small gaps in two passes when at least four neighbours agree. Limit the smoothing correction to two voxels. Cut both ends of radial jumps over 18 voxels. Split the remaining faces into edge-connected components and keep those of at least 0.3 cm². Areas sum the two triangles of every complete quad. The geometry is stored to 1/8 voxel in radius.

The model needs one chart for each side of a fold that doubles back along a ray. In compressed areas a ridge can merge with its neighbour. Inspect the corresponding XY sections before extending a trace.

## A longer sweep at native resolution

The [source list](results/radial-blocks.csv) contains **7,263** original-resolution M7 blocks already available around the registrations. The sweep uses only these blocks. Missing regions supply no peaks. This is a partial scan selected by data availability, with no reference points supplied to the tracer. It covers Z from 1344 up to 8640 exclusive. It uses 768 angular sites, 12 voxels per row and nearest-neighbour mask samples. The benchmark boxes above use 1,024 sites, 8 voxels per row and bilinear samples thresholded at half intensity on level one. They overlap this run.

The sweep produced **596 pieces, 18,004,916 vertices and 1,778.92 cm²** in 84 seconds on a local Windows CPU with cached inputs, including reads and compressed output. The largest piece spans 36.39 cm². This area counts the faces of the reconstruction. It includes previously traced regions.

We measured the shortest 3D distance to complete triangle faces, using the NW–SE diagonal. Across **4,189,499** vertices of 37 t2 registrations (1,537.25 cm²), 2,711,421 were within three voxels (64.72%) and 3,389,078 within six (80.89%). Excluding W028 and W039 gives 64.35% and 80.70%. This test includes unsupported regions and has no lateral tolerance. The lowest and highest three-voxel rates were W033 at 51.1% and W040 at 76.7%. [Per-winding measurements](results/radial-coverage.csv).

## Which surfaces merit a closer look?

We first traced the entire available region. Only then did we bring in existing meshes to filter and check the output.

| Nested selection | Pieces | Area | What was measured |
|---|---:|---:|---|
| [Full sweep](results/radial-scan.zip) | 596 | 1,778.92 cm² | All qualifying connected pieces |
| [Separated](results/radial-isolated.zip) | 375 | 583.05 cm² | All retained vertices more than 8 voxels from the 37 t2 meshes and from every other chart in the sweep |
| [Matched to VOLUTA](results/radial-agreed.zip) | 41 | 49.79 cm² | All 471,454 vertices also within 3 voxels of VOLUTA T043–050 on faces with four mark-1 corners |

Each filter rebuilds connected components and reapplies the 0.3 cm² threshold. The areas are nested. The clearance check is at vertices. Some separated pieces extend beyond the footprint of the 37 registrations. The last row shows agreement between reconstructions of the same scan. It identifies existing paper that another reconstruction also found. It does not establish that the area was previously unknown.

We compared the 5,961,562 separated vertices against just eight [VOLUTA turns](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac). There were 581,425 hits before the mark filter, 554,363 afterwards and 471,454 after splitting and area filtering. A vertex outside those turns has no chance of a hit. [Separation counts](results/radial-reverse.csv) · [Turn matches](results/radial-agreement.csv) · [Final pieces](results/radial-agreed.csv) · [Parent charts](results/radial-isolated.csv).

For example, piece 0007 comes from isolated patch 34 on scan chart 37. The viewer uses the original scan chart so both agreement and disagreement remain visible. Its first window has 4,107 of 4,225 samples within three voxels along a radial line. The harder chart 241 has 587 of 1,369. These windows were chosen for available raw CT and a range of offsets. Each texture uses the nearest intersection within 14 voxels on either side of the vertex. Both textures use the same contrast limits. Each XY panel cuts the original meshes directly.

## Reproduce

Python 3.11 or 3.12 and a C++17 compiler suffice for tracing. Run these commands from the repository root. To expand any compact chart archive, only the Python dependencies are needed.

```sh
python -m pip install -r requirements.txt
python radial.py export results/radial-agreed.zip local-segments
g++ -O3 -std=c++17 -fPIC -shared radial.cpp -o libradial.so
g++ -O3 -std=c++17 -fPIC -shared radial_distance.cpp -o radial_distance.so
RADIAL_LIB=./libradial.so RADIAL_DISTANCE=./radial_distance.so python -m unittest test_radial
```

For MinGW on Windows use `-static` in place of `-fPIC`, use `.dll` suffixes and set the two environment variables in PowerShell. Floating-point contraction near the mask threshold can change a few coordinates across builds. The archives above pin the evaluated geometry.

### Run the benchmark

Use a separate checkout of [AllSheets at c2194d3](https://github.com/JorisViaudQuantAI/allsheets/tree/c2194d303a7714ddd40ed2f695f99903c23b1347). The first command fetches the 37 published t2 meshes from the Vesuvius Challenge archive. Only 28 and 39 are needed for the benchmark. Downloading the M7 inputs is optional when scoring the bundled outputs.

```sh
python -c "from pathlib import Path; from layers import download; [download(Path('windings/meshes'), i) for i in range(23,60)]"
python radial_bench.py ../allsheets/benchmark windings/meshes results scores.json
python radial.py box 28 m7-level1 radial-w028.zip --library ./libradial.so --fetch
python radial.py box 39 m7-level1 radial-w039.zip --library ./libradial.so --fetch
python radial_bench.py ../allsheets/benchmark windings/meshes . local-scores.json
```

Omit `--fetch` to require a local cache. For this run, `--level-zero m7` reused existing bricks at every second voxel in all three dimensions. We fetched the missing coverage at level one, checked all 380 overlapping 96³ bricks and found exact agreement.

### Rebuild the larger scan and selections

The native sweep reads about 2.43 GB of compressed M7 data. It verifies the source hashes before tracing. For the last command below, put the eight VOLUTA folders `PHerc0139_t043` through `PHerc0139_t050` in `turns` with their XYZ and mark TIFFs.

```sh
python radial_scan.py m7 radial-scan.zip --library ./libradial.so --fetch
python radial_audit.py windings/meshes radial-scan.zip audit --library ./radial_distance.so
python radial_agreement.py audit/radial-isolated.zip turns audit --library ./radial_distance.so
```

The first command below reads level-zero CT blocks and accepts `--fetch` to populate a missing cache. The second generates the figure, eight-window review and the TIFXYZ kit using only local files.

```sh
python radial_views.py radial-scan.zip windings/meshes turns chunks cuts
python radial_book.py cuts audit --kit
```

[Data, authors and licenses](NOTICE.md) · [Tracing kernel](radial.cpp) · [Distance checks](radial_distance.cpp) · [Tests](test_radial.py)
