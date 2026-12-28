# Across the height of PHerc0139

[Input manifest](results/height-inputs.csv) · [Reconstruction totals](results/height-overview.csv) · [Every winding](results/height-refined.csv) · [Every join plane](results/height-refined-seams.csv) · [Long strips](results/reach.csv)

The scan is taller than the area with registered windings. To trace it in bounded memory, we follow the paper through 28 overlapping windows. A second run substitutes original-resolution surface samples wherever they are available before tracing. We then revisit the long strips from the [earlier sweep](RADIAL.md) and extend them without moving any original vertex.

## What changes on the same paper?

On PHerc0139 scan 20250728140407, the 37 t2 surfaces W023–059 supply 4,189,499 vertices. For each one we measure distance to the nearest triangle in the output, in native voxels. The tracer never sees these triangles. This is a development comparison in a region we have inspected repeatedly.

| Reconstruction | Within 3 | Within 6 | Largest strip after angular joining |
| --- | ---: | ---: | ---: |
| Original-resolution region | 64.72% | 80.89% | 156.57 cm² |
| [Full height, coarse](results/height-score.csv) | 54.98% | 70.82% | 13.35 cm² |
| [Full height, mixed](results/height-refined.csv) | **66.73%** | **83.68%** | 42.44 cm² |

The mixed run adds 205,565 hits at three voxels and drops 121,315 of the old hits. The net gain of 84,250 covers all 37 windings, from +0.32 percentage points on W042 to +3.62 on W027. The union of the two outputs reaches 69.63%. That figure counts a hit in either collection and can include duplicate geometry.

The mixed run keeps 9,526 connected charts with 83,896,222 vertices between Z 1424 and 20488. The sum of their triangle areas is 5,927.82 cm². It measures gross traced surface. Multiple charts can follow the same sheet, an adjacent winding can contribute a hit, and the registrations cover only part of this height. The largest single chart is 20.28 cm². The area of the later assemblies overlaps these totals.

## Tracing and checking the joins

1. Read the 1,081 listed M7 level-two blocks (540,588,851 compressed bytes) into slabs of up to 192 planes. Sample around (3050, 3500) at 768 angular columns with intermediate rays. Rows are eight native voxels apart. The first and last windows yield no retained charts. In the mixed run, [7,263 level-zero blocks](results/radial-blocks.csv) supply nearest samples inside radius 2,560 from Z 1344 to 8640 exclusive. Other locations retain the bilinear coarse samples. Only windows 1 through 11 need another trace.
2. Adjacent windows share 24 rows. Keep five central rows out of matching. On the others vote for pairs with the same angular column and four-voxel radial bin. When several top charts occupy a bin, the last chart in archive order supplies the vote. Solve a one-to-one assignment after dropping counts below 96.
3. Check the five reserved rows. Require at least 94% of shared radii within two voxels and none over six. Keep at least six supported faces at the cut and reject a crossing step over 18 voxels. Each side owns its half of the overlap. Split the result at disconnected faces and keep charts of at least 0.12 cm².
4. Of 6,610 proposed mixed pairs, 3,982 pass. On 285,088 faces across 25 cuts, probe the surface mask at the face centre and twelve voxels to either side. At the 89,514 faces covered by all three native probes the counts are **88,379 centre, 15,026 inward, 15,123 outward**. When both end-row midpoints lie within three voxels of a t2 winding, 38,325 of 39,440 pairs share their nearest winding. These probes measure local agreement with the same mask family and partial registrations. A correct centre alone cannot establish sheet identity. [Coarse control](results/height-seams.csv)
5. Reconnect free angular boundaries using [profile agreement](ASSEMBLY.md). Of 348 matches, 342 remain in acyclic paths, giving 304 strips. At seven artificial cuts inside existing charts, 9,075 of 10,638 possible pairs are selected, all with the original chart ID. This checks the matching operation on known continuations.

## Extending long native strips

A dense cross-section can fragment a long chart. We therefore use the 65 original assemblies as anchors. A donor votes for a strip and turn on every common Z plane, 24 voxels apart. The winner needs 64 votes and twice the runner-up count. Interpolate to 12-voxel spacing only between valid neighbouring samples. Check the intermediate rows separately. All variants require at least 32 shared intermediate samples.

| Contact rule | Strips enlarged | Added vertices | Total cm² | Largest cm² | Same t2 winding on eligible crossing edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Whole donor](results/reach-strict-check.csv) | 26 | 218,344 | 1,152.13 | 156.83 | 577 / 680 |
| [Local](results/reach-check.csv) | 64 | 786,294 | 1,204.11 | 164.49 | 24,683 / 26,993 |
| [Local with bend check](results/reach-smooth-check.csv) | 64 | 642,537 | 1,189.74 | 162.37 | 12,054 / 13,015 |

The whole-donor control asks for 94% agreement within three voxels and no error over eight. The local rule starts at 80% agreement. It cuts away material closer to a conflict than to agreement, discards ties and keeps a two-cell buffer around conflicts. Each retained point must be within 80 grid steps of agreement. Only face-connected material attached to a supported contact can enter. The default bend check also removes the new side of a crossing if the radius jumps over twelve voxels or misses an available one-step tangent by over four.

All 11,983,513 original vertices survive exactly. In the default run, the largest strip retains 2,369,222 original coordinates and adds 91,805. Across all strips, 412,788 of the 426,702 new points with complete native probes hit M7 at the centre, versus 89,541 inward and 87,394 outward. Of 42,304 old-to-new edges, 13,015 have both endpoints within three voxels of t2. Their 961 winding disagreements are candidates for inspection. The table reports different eligible subsets for each rule. None of these measurements establishes a reading of new text.

## Which of the 961 edges need attention first?

A change of nearest winding can occur even when the same registered surface is close to both endpoints. We [measured each winding separately](seam_audit.py) for every crossing. For each winding take the larger of the two endpoint distances, then take the minimum across all 37 windings. This gives the smallest radius that lets a single winding explain both ends.

| Radius where a shared reference first appears | Edges with different nearest IDs |
|---|---:|
| At most 3 voxels | 761 |
| Over 3 and at most 6 | 192 |
| Over 6 | 8 |

The [per-slab counts](results/reach-ambiguity.csv) reproduce the original nearest-ID counts. Among the 961 changes, 774 have at least two references within three voxels of one or both endpoints. All 961 remain in the review file. The eight highest-priority crossings span seven strips. They have a common-reference radius of 6.07 to 6.95 voxels. These ranges order the inspection queue. They cannot prove continuity or establish that any given join is wrong. The other 29,289 edges outside the original two-endpoint test have no such assessment.

After the full-height run, use the same archive, native M7 cache and t2 registrations as below.

```sh
python seam_audit.py full/joined.zip windings/meshes reach-ambiguity.csv --library ./libdistance.so --review winding-review.csv
python seam_view.py winding-review.csv native windings/meshes seams.html
python -m unittest test_seam_audit
```

Open `seams.html` offline to inspect the eight crossings. The central view cuts through the extension edge and the local radial direction. The two parallel sections sit eight native voxels to either side. The lines intersect the two nearest t2 meshes with the section through complete triangles of valid quads. Toggle each trace or the M7 prediction and click any plane to recover native XYZ coordinates. Keep the generated page and coordinate list with the local scan data.

## Check the path between endpoints

Run [edge_guard.py](edge_guard.py) after the mixed sweep for a more conservative archive. At each old-to-new edge, sample eleven evenly spaced positions including both ends. Repeat twelve voxels radially inward and outward. Require all 33 original-resolution M7 probes, at least nine hits on the edge, and fewer than nine hits on each displaced path. These are correlated probes of the same prediction used for tracing.

Of 42,304 edges, 27,473 have all probes and 15,341 pass. A new vertex must pass every incident crossing. After keeping only complete faces connected to the original surface, 13,411 crossings remain. The [65 strips](results/guard-strips.csv) retain all 11,983,513 original vertices and 361,983 of the 642,537 additions. Area falls from 1,189.74 to 1,166.64 cm². 61 strips still grow. The largest covers 160.48 cm².

Only after closing and reading back the archive do we check [the 37 references](results/guard-windings.csv). Of 7,024 retained edges eligible for that comparison, 6,580 agree on the nearest ID. Two of the eight priority cases above survive, on strips 55 and 23. The other six were excluded. This filter sacrifices coverage, including where the native cache lacks a block. Use the original review page for both surviving cases.

```sh
python edge_guard.py full/joined.zip native guarded --refs windings/meshes --library ./libdistance.so
python radial.py export guarded/guarded.zip guarded-tifxyz
python -m unittest test_edge_guard
```

Omit both optional arguments to build the same surfaces without references. The archive uses `radial-strips-u16-v1` so the angular pitch stays constant across multiple turns. Use `sheets(path, allow_strips=True)` to read it in Python.

## Reproduce

Use Python 3.11+ and a C++17 compiler. Run from the repository root with fresh output directories. Omit `--fetch` for existing caches. The two input manifests contain SHA-256 digests. [Attribution and terms](NOTICE.md#radial-tracing)

```sh
python -m pip install -r requirements.txt
g++ -O3 -std=c++17 -fPIC -shared radial.cpp -o libradial.so
g++ -O3 -std=c++17 -fPIC -shared radial_distance.cpp -o libdistance.so
python -m unittest test_height test_reach
python height.py masks windows --library ./libradial.so --fetch
python height_join.py windows coarse
python radial_scan.py native original.zip --library ./libradial.so --fetch
python height_refine.py masks native extra --library ./libradial.so
python height_join.py windows full --refined extra
python height_book.py full/joined.zip masks full/height.html
```

Open `full/height.html` offline. Choose a cut and click a point to see the chart against the M7 cross-section. Hide the overlay to inspect the mask. **Save face CSV** exports four native XYZ corners. To unpack every chart use `python radial.py export full/joined.zip charts`.

```sh
python -c "from pathlib import Path; from layers import download; [download(Path('windings/meshes'), i) for i in range(23,60)]"
for d in coarse full
do
  python height_check.py "$d/joined.zip" masks native windings/meshes "$d/seams.csv" --library ./libdistance.so
  python height_score.py "$d/joined.zip" windings/meshes "$d/scores.csv" --library ./libdistance.so
  python roll.py "$d/joined.zip" "$d/roll" --export 3
done
for mode in strict local smooth
do
  python reach.py full/joined.zip "$mode" --mode "$mode" --export 3
  python reach_check.py full/joined.zip native windings/meshes "$mode/check.csv" --mode "$mode" --library ./libdistance.so
done
python height_summary.py coarse full strict local smooth tables
```

The score and extension scripts use the archived [native sweep](results/radial-scan.zip) and [original strip IDs](results/roll-strips.csv). The native download command also rebuilds that sweep as `original.zip`. Supply `--native original.zip` to `height_score.py` to compare the rebuilt version. Set `--export 65` on `reach.py` to write every extended strip in TIFXYZ. The CSV tables include all 65 regardless of the export count.
