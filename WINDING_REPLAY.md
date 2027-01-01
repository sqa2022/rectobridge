# Reproduce the winding comparisons

[Results](WINDING_FUSION.md) · [Data and licences](NOTICE.md#winding-details)

## PHerc1451, 85 fibres

Run these commands from the repository root with Python 3.12 and a C++17 compiler. The paths below use Bash. On Windows use the matching DLLs. Allow 16 GiB of free space for the inputs, packed prediction and both sets of surfaces.

~~~sh
set -eu
python -m pip install -r requirements.txt numba==0.65.1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for name in rim contact; do
    g++ -std=c++17 -O3 -fPIC -shared "$name.cpp" -o "lib$name.so"
done
git clone https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair.git scorer
git -C scorer checkout 3842f827aa9f30bc022fc6a98f9697b3b5e254e0
export PYTHONPATH="$PWD/scorer"
python scan_inputs.py primary PHerc1451 --fetch
python scan_inputs.py masks 1451-1 --fetch
python roll_paths.py archives paths --scan PHerc1451 --fetch --inputs-only
db=https://dl.ash2txt.org/other/annotators/fibers_db
curl -fL "$db/PHerc1451/objects-hosted-v21.vcobj" -o 1451.vcobj
echo '72bf511b1b1f8935f6395d896ca1fe650024381f5c9a610025c49df958eb612a  1451.vcobj' | sha256sum -c -
~~~

Rebuild and score in one command. Give each run a fresh output directory.

~~~sh
python winding_fusion.py PHerc1451 primary archives/PHerc1451-windings.tar.xz masks ./librim.so ./libcontact.so run1451 --vote --benchmark scorer 1451.vcobj
~~~

The scorer reads the original v21 database, the published centreline and the held-out list for the 9000–12000 interval. In `run1451/scores.json`, expect 38,898 samples, 18,219 within a quarter turn for the fitted surface and 46.17% for the vote. A fresh local rebuild matched every per-fibre count in both exports.

The output includes `fused/windings.csv`, which assigns each chart a winding number. In `sources.csv`, row and column index the top left of the crop on the coarse input grid. On a transferred patch, two output intervals span one input interval. Each chart has an 8-bit support map.

| Value | Origin |
| ---: | --- |
| 0 | Hole |
| 1 | Inside the primary input |
| 2 | Extended primary edge |
| 3 | Transferred from Sheetwalk |
| 4 | Transferred and moved by the M7 fit |

The primary grid supplies tangent planes, indexed by height with a 54-voxel halo. An anchor needs a neighbour within 42 native voxels, a normal offset below 17 voxels and absolute normal agreement above 0.75. Each missing point takes the most frequent winding in a 15 × 15 neighbourhood. The fit transfers the local normal offset, checks the added patch against the M7 prediction and limits corrections on the primary surface to seven voxels. The vote uses the same register without these corrections.

## Controls and point queries

~~~sh
axis=scorer/umbilicus/PHerc1451.json
only=scorer/results/heldout_PHerc1451.json
python winding_inputs.py archives/PHerc1451-windings.tar.xz sheets1451
python rim.py PHerc1451 primary ./librim.so rim1451
python -m spiralrepair.score 1451.vcobj "$axis" 9000 12000 VOLUTA=primary@2.4 Rim=rim1451@2.4 Sheetwalk=sheets1451@2.4 --only "$only" --unit 8.64 --out controls.json
python paired_fibres.py paired.csv controls.json run1451/scores.json --method fused
python winding_score.py 1451.vcobj "$axis" 9000 12000 8.64 run1451/fused pooled.json --only "$only"
python winding_jumps.py 1451.vcobj "$axis" 9000 12000 8.64 changes.csv VOLUTA=primary Rim=rim1451 vote=run1451/vote fused=run1451/fused --only "$only" --pooled run1451/fused --locations review.csv
printf '16090.79,9249.3,41095.38\n' > points.csv
python winding_phase.py run1451/fused "$axis" points.csv winding.csv
~~~

Each row of `points.csv` contains X, Y and Z in level-zero voxels with no header. A query returns the two winding numbers and the distances in µm. The example lies between turns 70 and 71, about 57.15 and 2.94 µm away. A missing bracket yields NaNs. The optional pooled reader combines tangent distances within each turn, weighting points by lateral distance and depth. Its scores use that neighbourhood estimate in the same scoring formula. The main table uses the unmodified scorer throughout.

For each jump check, fit the angular cut once on the original VOLUTA surface. Require six consecutive samples bracketed by all five readers, with gaps at most 32.01 native voxels. Within each group of three the winding range must be below 0.35. Count an event when the medians differ by at least 0.75. The review CSV gives the midpoint between the groups and zero-based line and step indices. Paired intervals in the fibre tables resample complete fibres 10,000 times. The paired t-test in the CSV gives each fibre equal weight.

## Other inputs

| Scan | Fibre store | Bounds | Working voxel | Selection |
| --- | --- | --- | ---: | --- |
| PHerc1451 | v22 | 1800–14970 | 8.64 µm | All 757 |
| PHerc0332 | v22 | 0–20000 | 9.6 µm | All 303 |

The [checksums](results/strip-inputs.sha256) cover both stores. Download the matching `objects-hosted-v22.vcobj` from the same host. Omit `--only` for both v22 sets. Keep the scorer convention of 2.4 µm at level zero and the physical scan pitch of 2.399 µm for TIFXYZ.

~~~sh
python scan_inputs.py primary332 PHerc0332 --fetch
python scan_inputs.py masks 0332-1 --fetch
python roll_paths.py archives paths --scan PHerc0332 --inputs-only --fetch
curl -fL https://raw.githubusercontent.com/AndreasHad04/voluta-pherc0332/3cf2f0377cf044476db9ae8b86ff27f280fe86d4/centre.csv -o centre.csv
python winding_inputs.py centre.csv centre.json --axis
python winding_fusion.py PHerc0332 primary332 archives/PHerc0332-windings.tar.xz masks ./librim.so ./libcontact.so run332 --vote
curl -fL "$db/PHerc0332/objects-hosted-v22.vcobj" -o 0332.vcobj
python -m spiralrepair.score 0332.vcobj centre.json 0 20000 VOLUTA=primary332@2.4 fused=run332/fused@2.4 vote=run332/vote@2.4 --unit 9.6 --out 0332.json
~~~

Use the [pinned TurnLinks grids](https://github.com/marttibot/turnlinks-data/tree/b5dad31f7175f40059235f3c7653aedede4c151e) with `winding_inputs.py` to convert an archive to a scorer directory. The comparison uses `PHerc1451_best_windings.zip` and the standard, best, benchmark and axwraps editions of PHerc0332. To extend the guided fit replace `primary332` in the fusion command with `PHerc0332_axwraps_windings.zip` and give the output a new name.

## Images

~~~sh
python winding_view.py PHerc1451 run1451/fused ct images --fetch
python winding_fields.py PHerc1451 primary run1451/fused ct images --fetch
~~~

The small fields use the deepest supported M7-adjusted point in a transferred chart, measured in grid steps from the edge. Centres lie in level-2 Z ranges 9000–12000 and 2400–6200 respectively, with absolute normal Z below 0.48. The wide fields use the middle turn and the 64 × 64 cell window gaining the most support among windows with over 85% original coverage and a valid centre.

## Map order

~~~sh
python roll_paths.py archives paths --fetch
~~~

The [manifest](results/roll-archives.csv) lists the required inputs. Each ZIP from TurnLinks has a Git blob identifier and each Sheetwalk archive a SHA-256 checksum. Limit the run with `--scan PHerc0125` to read a single volume. The path files use the original map names. Each array gives rows and columns on the first and second map, in that order.

For the [five traced scrolls](STRIP_TESTS.md), run `python roll_transfers.py graph traces crossings.csv` after preparing the trace files. Each side must carry at least three samples through the crossing and extend the other side's run by at least three positions. Each fibre counts once per seam. The control slides the right-hand points by half their sorted length while preserving both sets of cells.
