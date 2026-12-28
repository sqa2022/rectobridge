# Reproduce the scroll desk

[Measurements](SCROLL_DESK.md) · [Source releases](NOTICE.md#turn-refinement-and-scan-atlas) · [Rim setup](RIM_REPLAY.md)

Use Python 3.12, Bash and a C++17 compiler. Install the packages and compile the four libraries in the [initial setup](RIM_REPLAY.md). Start in this repository. The individual paths can run separately. The complete desk needs the derived local files from both paths. Store the full builds on a data volume. Sector and registration caches can take tens of GiB.

~~~sh
for lib in ribbon contact; do
    g++ -O3 -std=c++17 -fPIC -shared "$lib.cpp" -o "./lib$lib.so"
done
export RIBBON_LIB=./libribbon.so CONTACT_LIB=./libcontact.so
python -m unittest test_scroll_desk
~~~

## One independent scan

This entry point runs M7 inventory verification, tracing, chart linking, ordering, flattening, slit repair, scoring and the artificial slit check. Without `--fetch` it uses the local cache. The CT and model options are independent of the surface solver. Use a new destination for each full rebuild.

~~~sh
python unroll_scan.py 0490B trial --masks masks --fetch --ct cache
python ribbon.py extract trial/0490B.zip 40608 40800 sample.tifxyz
~~~

Use `--weights reader-v5.pt` alongside `--ct` to run Reader V5. Install the [pinned reader](RIM_REPLAY.md#scan-path) first. To reproduce the complete collection start with the eleven scans and initial CT fields in that section. The commands below reuse those outputs.

~~~sh
mkdir ribbons scores
for code in 0139 0175A 0175B 0846A 0490B 0358 0814 1203 1545 0211 0841; do
    case "$code" in
        0139) key=139-fine ;;
        0175*) key=${code#0} ;;
        *) key=$code ;;
    esac
    python ribbon.py repair "run/out-$code/strips.zip" "masks/$key" "masks/$key.json" \
        "$RIBBON_LIB" "scratch/$code" "ribbons/$code.zip" --check "scores/$code-cuts.csv"
    python transect.py "$code" "run/scan-$code" cache fields --fetch
done
python ribbon_score.py "$RIBBON_LIB" scores/strips.csv ribbons/*.zip
for pick in 1 2 3 4; do
    python atlas_profiles.py "fields/$pick" reader-v5.pt
done
~~~

The slit checks are one row per scan. Each profile table carries its field index through the folder name. The desk also records median native Z and the number of CT blocks in each input log. The strip archives keep the original source header, grid and per-site insertion pass. In slot `i`, `i.r` stores little-endian uint16 radii in eighth voxels, with zero reserved for gaps. `i.pass` stores one byte per site. A zero pass at a valid site means the original panel supplied that site. Global column equals slot times ray count plus local column. Ranges passed to `extract` are half-open.

## Five registered volumes

Build `source`, `rim` and `anchored` as in the [turn path](RIM_REPLAY.md#turn-path). Fetch all 1,362 ink maps, the 862 secondary geometries with their marks and the four defect lists using the same pinned revisions. The extra fetcher compares Git object IDs before saving. It accepts the source files locally if already present.

~~~sh
python folio_inputs.py extra --fetch
for sc in PHerc0139 PHerc1451 PHerc0332 PHerc0842 PHercParis4; do
    python folio.py "$sc" "source/$sc" extra/second_layers "anchored/$sc" extra/ink "$RIM_LIB" desk
done
python contact.py masks/139-fine masks/139-fine.json scratch/contact "$CONTACT_LIB" anchored/PHerc0139 contact
python contact_smooth.py anchored/PHerc0139 contact rim/PHerc0139 smooth --workers 3
python scroll_desk.py desk ribbons samples fields --contact contact --smooth smooth
~~~

Open `desk/index.html` in a browser with DecompressionStream support. Keep its neighbouring folders together. The desk loads one surface at a time. The proximity button temporarily reads nearby layers. The files are for local use under the [source terms](NOTICE.md). The public repository includes code and aggregate measurements.

## Compare with reference geometry and fibres

Use the t2 meshes, transformation and fibre database from the [reference checks](RIM_REPLAY.md#fibres). Distances use the native scan frame. The fibre scorer uses a separate registered frame. All derived geometries are computed before the reference query. The same 209 unmodified secondary layers are included on both sides of each t2 comparison. Only primary meshes enter fibre scoring.

~~~sh
python scroll_report.py "$RADIAL_DISTANCE" windings/meshes source contact extra desk scores --smooth smooth
python ribbon_overlap.py "$RADIAL_DISTANCE" windings/meshes source/PHerc0139 anchored/PHerc0139 \
    extra/second_layers ribbons/0139.zip scores/overlap.csv
for method in contact smooth; do
    python register_turns.py "$method" "registered/$method" transform.json --workers 3
    PYTHONPATH=scorer python -m spiralrepair.score 0139-21.vcobj scorer/umbilicus/PHerc0139.json 0 20000 \
        "VOLUTA=registered/source@2.4" "$method=registered/$method@2.4" --unit 9.362 --out "scores/$method.json"
    python paired_fibres.py "scores/$method.csv" "scores/$method.json" --method "$method"
done
~~~

Combine the two fibre comparison tables with a single header. Per-fibre records stay local. The four public defect lists exclude removed entries. A single turn can contain several reported problems. The site budget in each aggregate counts that turn once.
