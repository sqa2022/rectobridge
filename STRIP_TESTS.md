# Reproduce the winding joins

[Results and example](STRIPS.md) · [Input hashes](results/strip-inputs.sha256) · [Credits](NOTICE.md#joined-strips)

## Data

Use [Sheetwalk scrolls-1.1.0](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0) for PHerc0139, PHerc0332, PHerc1451, PHerc0814 and PHercMANB. The [TurnLinks](https://github.com/marttibot/turnlinks-data/tree/b5dad31f7175f40059235f3c7653aedede4c151e) comparison uses the standard windings of PHerc0139 (both parts) and PHerc0332. Each pair of methods on the same scroll shares the same annotations. Count a scroll once when pooling traces.

Place the [fibre stores](https://dl.ash2txt.org/other/annotators/fibers_db/) and the archives as listed in the hash file. PHerc0139 uses version 21, the others version 22. Keep a copy of each database closed while scoring. All five scans use 2.399 µm level-zero voxels. The Sheetwalk grids refer to level 2. TurnLinks uses level 0.

## One scan

From the repository root with the [dependencies](requirements.txt) installed, point `WJ` to a separate checkout of [Winding Join](https://github.com/phantom755/winding-join/tree/d208c7cd668093dc4c8eb13bebce879b6faca512).

~~~sh
export PYTHONPATH="$WJ:$PYTHONPATH"
g++ -O3 -std=c++17 -fPIC -shared radial_distance.cpp -o cells.so
PASSAGE_LIB=./cells.so python -m unittest test_passage test_strip

scan=PHerc0332
src=$scan-windings.tar.xz
db=$scan/objects-hosted-v22.vcobj
python passage.py "$scan" 2.399 graph "$src"
python passage_reference.py sheetwalk "$scan" 2.399 ordered "$src"
python passage_fibres.py "$scan" 2.399 ./cells.so "$db" traces "$src"
python strip_report.py "$scan" sheetwalk graph ordered traces > scores.csv
python strip_export.py "$scan" 2.399 graph roll "$src"
python strip_review.py roll --all > crossings.csv
vc_tifxyz2obj roll/roll-1 check.obj --no-inpaint
~~~

Use fresh output directories for each scan. For TurnLinks, replace `sheetwalk` with `turnlinks` and pass its ZIP files in place of the tar archive. To repeat the shuffle, add `--seed 52` to `passage.py` and compare contact arrays by ordered pair of map names. The default seed is 617.

## What the scores measure

* **Order.** Each exposed end offers up to 32 columns of intact faces. Contacts must have compatible orientation and position. We require 12 reciprocal votes and at least 10% of the smaller exposed boundary. Competing edges need a twofold margin in both directions. Cycles are excluded. We compare the resulting links with consecutive numbers in the source release.
* **Area.** Label edge-connected quadrilaterals within each map, then merge the labels touched by a contact. To estimate duplicate area at an overlap, count a face on the second side once if its centre projects onto a first-side face within 0.12 grid steps in depth and 0.02 steps beyond the edge. The exported grid is measured separately after trimming.
* **Traces.** Sample each live polyline at equal intervals of at most 32 native voxels. Find its nearest valid cell on each map independently. Successive hits may move up to two cells in either grid direction. A change of map must fall within two cells of a paired contact on both sides. The scorer follows all reachable paths and keeps the longest continuous run. It counts the minimum number of breaks across consecutive hits and divides by total annotated metres. Samples beyond the radius are recorded separately.
* **Ordered control.** Sheetwalk uses Winding Join's raw matches for every adjacent pair in the published order. TurnLinks uses coincident edge midpoints within 0.18 steps. The same trace scorer evaluates every graph. The [placement test](CROSSINGS.md#placement-in-an-overlap) assesses the fitted correspondence fields separately.

## Ink and CT

Use a level-2 Sheetwalk export for PHerc0332 or PHerc1451. Install PyTorch, put the official [Stos module](https://github.com/ScrollPrize/villa/blob/f76124709b200dd6ba411bf048378f5761795f89/vesuvius/src/vesuvius/ink_detection/stos/model.py) on `PYTHONPATH` as `stos_model.py` and download the [linear fs4 checkpoint](https://huggingface.co/scrollprize/stos/tree/38deedbfaee18939b94ecaac7fc7d9d2bd493e6a). The tables use PyTorch 2.8 on CPU.

~~~sh
python strip_ink.py "$scan" roll ct stos-25.57m-linear-fs4.pt ink.csv --fetch
python strip_view.py "$scan" roll ct seam.png --fetch
~~~

Take five successive rows and two columns on each side of a seam. All 20 vertices must lie inside one 128³ CT block, six voxels or more from the field boundary. Use the two distinct blocks with the largest margins when available. Score these vertices once. Compare rows 1–3 with rows 3–5 in both directions. The aligned pairs use identical weights, including the double weight of the middle row. The neighbouring steps on each native map serve as controls.

The surface panels show the brightest CT value within five voxels on either side of the surface. The XY panels show a single slice through the centre. Level-2 centres in XYZ are (1002, 2132, 3376) on PHerc0332 and (3235, 2759, 4100) on PHerc1451.
