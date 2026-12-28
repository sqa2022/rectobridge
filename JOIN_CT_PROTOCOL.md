# CT sampling protocol for RectoBridge Join

The [input version](https://github.com/sqa2022/rectobridge/tree/da91336bff448b2731b3d2d1a8531787862f4e68) fixes paths, bridge faces and rankings before CT scoring. The [results](JOIN_CT.md) compare matches with the published order after assembly.

## Scans and paths

We sampled all bridges on PHerc0139, PHerc1451, PHerc0332 and PHercParis4. PHerc0842 uses a separate reconstruction. Each masked volume uses the native map frame, at level 0 on PHerc0139 and level 2 elsewhere. In each axis the voxel centre transforms as `(x + 0.5) / scale − 0.5`.

The bridge path runs between the midpoints of the left and right edges of its quad. Its controls are the preceding and following cells and a path from the same departure to the closest eligible start on the same destination map. The landing comparison uses cases where the paths differ.

Each map pair that passes the distance rule in [join_roll.py](join_roll.py) contributes one path to the order test. We use the upper median of the distinct eligible left rows in ascending order and the nearest eligible start. Published order separates consecutive pairs from other pairs.

## CT score and calibration

At 13 equally spaced stations we measure central CT differences one voxel either side along the path and along the departure normal. Each direction pools squared differences over depths −4…4 and lateral offsets −2, 0 and 2 voxels along the edge. The angle is `atan2(RMS along the path, RMS along the normal)`. Missing support, degenerate frames and zero gradient energy leave the angle undefined.

The displacement test moves the endpoint by ±25, ±50, ±100 and ±150 µm along the departure normal while holding the start fixed. Each scan uses a threshold fitted on original incoming cells and their ±100 µm displacements in the other three scans. We maximise balanced accuracy on a half-degree grid, taking the higher cutoff on a tie. Scans receive equal weight, as do seams within each scan. Depths, nearby paths and repeated offsets contribute to the same seam summary.

## Visual review

Each seam has a section through the upper median bridge in recipe order. The first 32 seams per scan in ascending order of the SHA-256 digest of the UTF-8 string `join-ct-v1/LEFT/RIGHT` also have wider fields. Each stack shows 25 depths (−12…12) alongside the CT sections.

## Marked faults

For each location in VOLUTA’s `by_lot.csv`, the score is the 90th percentile of readings along both axes of the nine nearest complete faces within five pitches. At least 12 of the 18 readings must be available. The comparison patch is 24 columns away on the same turn, with the opposite direction and then both row directions as fallbacks. All comparison faces lie more than 12 pitches from any listed location on that turn.
