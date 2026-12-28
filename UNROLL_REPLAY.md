# Reproduce the unwrapping study

[Measurements](UNWRAPPING.md) · [Input credits and terms](NOTICE.md#whole-scans-and-the-reading-room)

Use a fresh checkout on a volume with room for tens of GiB. The commands below use Bash, Python 3.12 and a C++17 compiler. On Windows use the corresponding DLLs. Run from the repository root. Directories that contain generated fits, scans and exports must be new. Reuse the verified input cache between stages. A rebuild of the textures needs the specific set of available CT blocks in the manifest, so keep that cache separate from other studies.

## Inputs and libraries

~~~sh
set -eu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for lib in radial helix sheet_field radial_distance; do
    g++ -O3 -std=c++17 -fPIC -shared "$lib.cpp" -o "./lib$lib.so"
done
export RADIAL_LIB=./libradial.so RADIAL_DISTANCE=./libradial_distance.so
export FIELD_LIB=./libsheet_field.so HELIX_LIB=./libhelix.so
python -m unittest test_radial test_helix test_full_scan test_surface_fit

for label in 139 139-fine 175A 175B voluta; do
    python scan_inputs.py inputs "$label" --fetch
done
python -c "from pathlib import Path; from layers import download; [download(Path('windings/meshes'), i) for i in range(23,60)]"
~~~

The four M7 inventories have 1,081, 6,907, 1,288 and 1,939 blocks. The loader checks the inventory hash, object lengths and ETags. The last input uses the pinned VOLUTA repository at f213afe7e8ce8f6e6eb2b6037b82895b707b97ac. Re-run scan_inputs without the fetch flag to check local files. The t2 meshes provide calibration and evaluation targets on PHerc0139.

## Trace from M7 alone

~~~sh
scan() {
    label=$1
    out="scan-$label"
    panels="panels-$label"
    python full_scan.py "inputs/$label" "inputs/$label.json" "$RADIAL_LIB" "$out" "$2" \
        --sectors "$3" --scale "$4" --workers 3
    python meridians.py "$out"
    python sweep_order.py "$out"
    python atlas_uv.py "$out"
    python spiral_scan.py "$out" "$HELIX_LIB" "$panels"
    if [ "$2" = PHerc0139 ]; then
        python sweep_score.py "$RADIAL_DISTANCE" windings/meshes "$panels/reference.csv" \
            "$out/linked.zip" "$panels/strips.zip"
    fi
}
scan 139 PHerc0139 48 4
scan 139-fine PHerc0139 48 2
scan 175A PHerc0175A 32 4
scan 175B PHerc0175B 32 4
~~~

Each scan produces charts.zip, linked.zip and atlas.zip with flat coordinates. The panels directory has the ordered strips.zip. Compare scan.csv, atlas.csv and ordered.csv with the [scan summary](results/unroll-scans.csv), then check both reference.csv files against [the two sweep resolutions](results/unroll-sweep.csv). The three-volume total uses the 2× PHerc0139 reconstruction. The 4× run serves as a control. Once the archives have been verified, the sectors and spool directories are disposable intermediates.

## Refine the existing 118 turns

~~~sh
release() {
    fit="fit-$1"
    dest="edition-$1"
    python surface_score.py windings/meshes inputs/turns "$fit" "$RADIAL_DISTANCE" "$fit/t2.csv"
    python surface_release.py "$2" "$FIELD_LIB" inputs/turns "$fit" "$dest"
    python surface_audit.py "$dest" inputs/by_lot.csv "$dest/sites.csv"
    python readable_area.py "$dest" "$dest/area.csv"
}
fit_profile() {
    field="field-$1"
    python sheet_field.py "inputs/$1" "inputs/$1.json" "$field" --scale "$2"
    python profile_fit.py "$field" "$FIELD_LIB" inputs/turns windings/meshes "coeff-$1.npy"
    python surface_fit.py "$field" "$FIELD_LIB" inputs/turns "fit-$3" --profile "coeff-$1.npy"
    release "$3" "$field"
}
fit_profile 139 4 coarse
fit_profile 139-fine 2 fine
for mode in hybrid bend smooth crisp; do
    python surface_detail.py field-139-fine "$FIELD_LIB" inputs/turns fit-fine "fit-$mode" --variant "$mode"
    release "$mode" field-139-fine
done
~~~

The reader uses **fine** (Surface fit) and **hybrid** (Continuity). The other four fits are controls for the tables. The fitted shifts and winding counts are in the fit folders. Each edition has TIFXYZ grids, original and additional masks, report.csv with orientation checks, and area.csv with complete and mask-cleared areas. Sum by turn within one edition. Compare the fit counts with [profiles](results/unroll-points.csv) and [curvature controls](results/unroll-variants.csv).

## Reconstruct the native views

Build the [independent strips](HELIX.md) using the original-resolution survey. The native M7 cache uses 7,263 blocks. The [texture inventory](results/unroll-ct.txt) adds 1,270 raw 128³ CT blocks, about 2.48 GiB. The crossing fetcher requests the missing XY ranges separately. Reader V5 runs on CPU, once per crop.

~~~sh
python radial_scan.py native original.zip --library "$RADIAL_LIB" --fetch
python helix.py native "$HELIX_LIB" long --archive original.zip
python helix_flat.py long
python leaf_fetch.py inputs --manifest results/unroll-ct.txt --fetch
python crossing_ct.py sections --cache inputs/cache
python -m pip install "git+https://github.com/DomRusso2/reader-v5.git@6b9b3d21120c688786dc6e27746963b84d508aae"
curl -fL https://huggingface.co/domenicor046/reader-v5/resolve/187f7bd61d9597a01e5e46740da8bcdc55d49b6c/reader-v5.pt -o reader-v5.pt
python flat_scan.py long inputs/cache patches --weights reader-v5.pt \
    --window 0 210 12362 896 1152 \
    --window 0 220 10849 896 1152 \
    --window 0 226 11597 896 1152 \
    --window 0 217 13149 896 1152 \
    --window 1 172 12383 704 832 \
    --window 1 187 11614 704 832
python flat_scan.py long inputs/cache wide --weights reader-v5.pt \
    --window 0 424 12348 832 3968 \
    --window 0 314 13292 3120 1184
~~~

Each window specifies the strip index, centre row and column, height and width. Matches below are in filename order. The comparisons use the same eight crops for both editions.

~~~sh
room() {
    edition="edition-$1"
    small="compare-$1"
    large="wide-$1"
    python window_compare.py patches inputs/turns "$edition" inputs/ink "$small" --matches 57 58 55 56 31 30
    python window_compare.py wide inputs/turns "$edition" inputs/ink "$large" --matches 58 57
    python crossing_views.py inputs/turns "$edition" windings/meshes long/strips.zip sections "$2/assets" --cache inputs/cache
    python reading_room.py "$edition" "fit-$1" inputs/ink field-139-fine "$FIELD_LIB" patches "$small" "$2" \
        --scans scan-139-fine scan-139 scan-175A scan-175B --long wide "$large"
    python flat_sections.py inputs/turns "$edition" inputs/cache "$2" patches "$small" --long wide "$large"
}
room hybrid ReadingRoom
room fine Surface
python pair_rooms.py ReadingRoom Surface
~~~

Open **ReadingRoom/index.html** locally. Keep both folders together. Pairing checks all 37 winding rows per build against the archived counts before attaching the published fibre results. Each viewer also works on its own. Under **Fibres**, the letters follow display order even if the texture was mirrored to match Studio. Under **CT sections**, assets/paired.csv uses C for VOLUTA, A for the selected fit and B for the independent strip. The suffix identifies the trace. Sum before70 and after70 over the same samples for the five-site comparison.

## Repeat the external fibre test

This step is independent of the viewer and Reader V5. Use the same fits, the v21 hand traces and the external scorer below. The scoring environment used NumPy 2.4.6, Numba 0.65.1, llvmlite 0.47.0, SciPy and tifffile.

~~~sh
python -m pip install numpy==2.4.6 numba==0.65.1 llvmlite==0.47.0
git clone https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair.git scorer
git -C scorer checkout 3842f827aa9f30bc022fc6a98f9697b3b5e254e0
curl -fL https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json -o transform.json
curl -fL https://dl.ash2txt.org/other/annotators/fibers_db/PHerc0139/objects-hosted-v21.vcobj -o v21.vcobj
echo "a807e17b3a5696c6f9997cf26871fd1c5b36219d045dba3dea2a8898588e8388  v21.vcobj" | sha256sum -c -
python register_turns.py inputs/turns t-original transform.json --workers 6
models=(VOLUTA=t-original@2.4)
for mode in coarse fine bend smooth crisp hybrid; do
    python register_turns.py "edition-$mode" "t-$mode" transform.json --workers 6
    models+=("$mode=t-$mode@2.4")
done
score() {
    PYTHONPATH=scorer python -m spiralrepair.score v21.vcobj scorer/umbilicus/PHerc0139.json "$@" --unit 9.362
}
score 5320 7980 "${models[@]}" --out first.json
score 8000 11000 "${models[@]}" --out second.json
score 0 20000 VOLUTA=t-original@2.4 hybrid=t-hybrid@2.4 --out full.json
python fibre_report.py first.json second.json full.json counts.csv
~~~

The inverse r2 transform moves the 9.362 µm geometry to scan 20260102150214. Its SHA-256 and the landmark checks are enforced in register_turns.py. On 234 landmarks the maximum round trip was 0.000992 fixed voxels. The @2.4 suffix follows the scorer’s fibre coordinate convention. The unit flag specifies its reach scale. Compare counts.csv to [the archived counts](results/unroll-fibres.csv). For each region divide turn25 or um42 by samples, including points without a hit. The last group removes every fibre that occurred in either tuning interval.
