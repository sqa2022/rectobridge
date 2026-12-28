# Rebuild the five turn sets and the scan atlas

[Results and use](RIM.md) · [Input credits](NOTICE.md#turn-refinement-and-scan-atlas)

There are two independent paths. Rebuild one scroll with `rim.py` to inspect margin recovery. To trace new surfaces directly from M7, go to [Scan path](#scan-path). Only the final combined viewer needs both. All commands start in the repository root and use Bash, Python 3.12, fresh output folders and a C++17 compiler. Put outputs on a volume with tens of GiB free. Set the paths to the matching DLLs on Windows.

~~~sh
set -eu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for lib in radial helix radial_distance rim; do
    g++ -O3 -std=c++17 -fPIC -shared "$lib.cpp" -o "./lib$lib.so"
done
export RADIAL_LIB=./libradial.so RADIAL_DISTANCE=./libradial_distance.so
export RIM_LIB=./librim.so HELIX_LIB=./libhelix.so
python -m unittest test_rim test_atlas
~~~

## Turn path

The fetcher uses immutable Git revisions in [scan_inputs.py](scan_inputs.py) and [stitch_fetch.py](stitch_fetch.py). Only the original PHerc0139 download also includes its pictures and audit list. The fit reads XYZ. The cuts use the mark files as well.

~~~sh
mkdir -p source rim flags
python scan_inputs.py primary voluta --fetch
ln -s ../primary/turns source/PHerc0139
for scroll in PHerc1451 PHerc0332 PHerc0842 PHercParis4; do
    python scan_inputs.py "source/$scroll" "$scroll" --fetch
done
for scroll in PHerc0139 PHerc1451 PHerc0332 PHerc0842 PHercParis4; do
    python rim.py "$scroll" "source/$scroll" "$RIM_LIB" "rim/$scroll"
    python rim_support.py "$scroll" "source/$scroll" "rim/$scroll" "flags/$scroll"
    python rim.py "$scroll" "source/$scroll" "$RIM_LIB" "anchored/$scroll" --mode anchored
done
python rim_faces.py source anchored faces.csv
python rim_check.py "$RIM_LIB" source cuts.csv
for scroll in PHerc0139 PHerc1451; do
    python rim.py "$scroll" "source/$scroll" "$RIM_LIB" "cubic/$scroll" --mode cubic
done
~~~

For the five-scroll table, join each `grid.csv` and `support.csv` by turn. The first and second counts in grid.csv are inserted coarse nodes. In support.csv they count dense positions touching at least one such node, and overlap. See [per-turn results](results/rim-turns.csv). The anchored and cubic controls use the same source turns.

## Fibres

Use the unmodified scorer in its own checkout and environment. The measured environment used NumPy 2.4.6, Numba 0.65.1, llvmlite 0.47.0, SciPy and tifffile. Get the official inputs and check exact digests before scoring.

~~~sh
git clone https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair.git scorer
git -C scorer checkout 3842f827aa9f30bc022fc6a98f9697b3b5e254e0
curl -fL https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json -o transform.json
for sample in 0139-21 1451-21 1451-22; do
    curl -fL "https://dl.ash2txt.org/other/annotators/fibers_db/PHerc$(echo "$sample" | cut -d- -f1)/objects-hosted-v$(echo "$sample" | cut -d- -f2).vcobj" -o "$sample.vcobj"
done
sha256sum -c <<'EOF'
a807e17b3a5696c6f9997cf26871fd1c5b36219d045dba3dea2a8898588e8388  0139-21.vcobj
72bf511b1b1f8935f6395d896ca1fe650024381f5c9a610025c49df958eb612a  1451-21.vcobj
d04ac51fa0bd339c4336811cb253578d84521797658e9bc58e585466ee305c0c  1451-22.vcobj
EOF
for method in source cubic rim anchored; do
    python register_turns.py "$method/PHerc0139" "registered/$method" transform.json --workers 3
done
score139() {
    PYTHONPATH=scorer python -m spiralrepair.score 0139-21.vcobj scorer/umbilicus/PHerc0139.json "$1" "$2" \
        VOLUTA=registered/source@2.4 cubic=registered/cubic@2.4 rim=registered/rim@2.4 \
        "${@:4}" --unit 9.362 --out "$3.json"
}
score139 5320 7980 first
score139 8000 11000 second
score139 0 20000 all139 anchored=registered/anchored@2.4
score1451() {
    PYTHONPATH=scorer python -m spiralrepair.score "$1.vcobj" scorer/umbilicus/PHerc1451.json "$2" "$3" \
        VOLUTA=source/PHerc1451@2.4 cubic=cubic/PHerc1451@2.4 rim=rim/PHerc1451@2.4 \
        "${@:5}" --unit 8.64 --out "$4.json"
}
score1451 1451-21 9000 12000 held --only scorer/results/heldout_PHerc1451.json anchored=anchored/PHerc1451@2.4
score1451 1451-22 9000 12000 updated --only scorer/results/heldout_PHerc1451.json
score1451 1451-22 1800 14970 all1451 anchored=anchored/PHerc1451@2.4
for group in first second all139 held updated all1451; do
    python paired_fibres.py "$group.csv" "$group.json"
done
python paired_fibres.py other.csv all139.json --exclude first.json second.json
for group in all139 held all1451; do
    python paired_fibres.py "$group-a.csv" "$group.json" --method anchored
done
python paired_fibres.py other-a.csv all139.json --method anchored --exclude first.json second.json
~~~

The suffix `@2.4` follows the fibre frame convention. Only PHerc0139 needs the inverse r2 transform. The 1451 v21 list gives all 85 fibres, v22 matches 83 of those names. The code rejects unequal per-fibre sample counts. Combine rows by region and comparison method for [rim](results/rim-paired.csv) and [anchored](results/rim-anchor.csv).

For the separate distance check on the 37 t2 registrations, use the same original XYZ frame throughout.

~~~sh
python -c "from pathlib import Path; from layers import download; [download(Path('windings/meshes'), i) for i in range(23,60)]"
for method in rim anchored; do
    python surface_score.py windings/meshes source/PHerc0139 "$method/PHerc0139" "$RADIAL_DISTANCE" "$method-t2.csv" --meshes
done
~~~

## Scan path

Each inventory covers a full public M7 pyramid level. A and B are two scans under the same catalogue number. The first three runs used twice as many rays and half the vertical spacing of the other eight.

~~~sh
mkdir -p run
trace() {
    code=$1
    label=$2
    scan="run/scan-$code"
    python scan_inputs.py masks "$label" --fetch
    python full_scan.py "masks/$label" "masks/$label.json" "$RADIAL_LIB" "$scan" "PHerc$code" \
        --sectors "$3" --scale "$4" --angles "$5" --dz "$6" --workers 3
    python meridians.py "$scan"
    python sweep_order.py "$scan"
    python spiral_scan.py "$scan" "$HELIX_LIB" "run/out-$code"
    python atlas_uv.py "$scan"
    python atlas_sample.py "$code" "$scan" cache samples --fetch
}
trace 0139 139-fine 48 2 1536 8
trace 0175A 175A 32 4 1536 8
trace 0175B 175B 32 4 1536 8
for code in 0846A 0490B 0358 0814 1203 1545 0211 0841; do
    trace "$code" "$code" 24 4 768 16
done
python -m pip install "git+https://github.com/DomRusso2/reader-v5.git@6b9b3d21120c688786dc6e27746963b84d508aae"
curl -fL https://huggingface.co/domenicor046/reader-v5/resolve/187f7bd61d9597a01e5e46740da8bcdc55d49b6c/reader-v5.pt -o reader-v5.pt
python atlas_profiles.py samples reader-v5.pt
python atlas_book.py Atlas samples run source rim
~~~

Compare `samples/*.txt` with the [CT inventory](results/atlas-ct.txt). `absent` marks a 404 on the masked Zarr store. The sampler requires all trilinear samples along a profile. It never infers CT intensity from an absent brick. Each new pick is bounded at 68 blocks of 2 MiB. For a second field, click the left section, expand **Extract CT at this point** and use the command with a fresh output path. For example, this off-centre selection produced 95,389 complete profiles from 17 blocks.

~~~sh
python atlas_sample.py 0139 run/scan-0139 cache picked --point 2675 61 113 --fetch
~~~

`Atlas/index.html` works from disk. Keep `assets` beside it. Open the section CSV to recover chart and local row/column for any plotted point. The binary PLY exports zero-offset XYZ in native voxels, original 8-bit CT intensity, Reader V5 score scaled to 65,535 and the column and row of the flattened field. The export keeps complete profiles only.
