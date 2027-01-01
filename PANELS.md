# From roll to page

[Download the viewer](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/winding-index.html) and open the HTML file locally. Drag the roll to rotate it. Point to either view to find that spot on the other side. The viewer samples up to 16,000 points per panel. The ZIP files below include every vertex.

These **22 scans cover 21 catalogue numbers**, including both scans of PHerc0175. Each panel starts with the M7 surface prediction for that volume. We trace ridges by angle and height, join adjacent sectors and follow the spiral across the angular cut. Each download contains the largest panel in that scan, measured by mesh area.

## Open a panel in VC3D

From the repository root, with the [Python dependencies](requirements.txt) installed, run

~~~sh
python winding_panel.py results/panels/PHerc0125.zip page
~~~

Open the UUID folder under `page` as a TIFXYZ surface in VC3D. The default spacing is 16 native voxels on the flattened grid. Set `--step 8` for a denser mesh. Samples that touch a hole remain empty.

## Downloads

The last column gives the fraction of triangles whose worst length error after flattening is at most 10%. Over all **15,582,020 triangles** in these panels, the UV maps raise this share from 16.1% on a square grid to 53.6%. PHerc0139 accounts for over half the triangles. Its fitted grid failed the monotonicity check, so we used the median step along each axis to keep its coordinates in order.

| Panel | Volume | Panels in scan | Largest, cm² | Vertices | Within 10% |
| --- | --- | ---: | ---: | ---: | ---: |
| [PHerc0125](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0125.zip) | 20250821151825 | 9,437 | 35.35 | 167,015 | 98.2% |
| [PHerc0139](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0139.zip) | 20250728140407 | 5,477 | 203.52 | 4,405,604 | 34.9% |
| [PHerc0175A](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0175A.zip) | 20250521115057 | 6,053 | 62.74 | 1,654,798 | 66.3% |
| [PHerc0175B](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0175B.zip) | 20250521125822 | 11,635 | 6.49 | 77,656 | 82.8% |
| [PHerc0191](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0191.zip) | 20250821151635 | 9,807 | 69.07 | 224,820 | 91.1% |
| [PHerc0211](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0211.zip) | 20250821151803 | 6,088 | 16.97 | 105,613 | 80.4% |
| [PHerc0257](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0257.zip) | 20250821151750 | 5,099 | 17.51 | 71,994 | 97.0% |
| [PHerc0268](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0268.zip) | 20251110183117 | 3,578 | 18.34 | 43,495 | 98.2% |
| [PHerc0306B](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0306B.zip) | 20250521133212 | 6,302 | 24.38 | 200,516 | 64.6% |
| [PHerc0343](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0343.zip) | 20250521140437 | 7,637 | 9.51 | 56,438 | 87.2% |
| [PHerc0358](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0358.zip) | 20250821151737 | 6,166 | 14.33 | 60,314 | 97.6% |
| [PHerc0490B](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0490B.zip) | 20250521151215 | 320 | 1.01 | 7,549 | 92.5% |
| [PHerc0800](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0800.zip) | 20250521135224 | 8,373 | 34.74 | 162,735 | 79.5% |
| [PHerc0813](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0813.zip) | 20250821151723 | 7,336 | 26.02 | 93,435 | 95.6% |
| [PHerc0814](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0814.zip) | 20250804134230 | 6,189 | 5.66 | 33,726 | 86.7% |
| [PHerc0826](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0826.zip) | 20250821151701 | 2,226 | 20.95 | 94,408 | 94.1% |
| [PHerc0841](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0841.zip) | 20250821151531 | 7,888 | 22.22 | 69,663 | 96.0% |
| [PHerc0846A](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc0846A.zip) | 20250728152254 | 2,610 | 10.65 | 84,197 | 60.8% |
| [PHerc1203](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc1203.zip) | 20250820131727 | 8,182 | 42.98 | 181,719 | 85.1% |
| [PHerc1218](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc1218.zip) | 20250521120456 | 1,916 | 6.84 | 45,718 | 89.3% |
| [PHerc1447](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc1447.zip) | 20250521151220 | 6,415 | 13.25 | 83,141 | 80.9% |
| [PHerc1545](https://raw.githubusercontent.com/sqa2022/rectobridge/main/results/panels/PHerc1545.zip) | 20250821151648 | 6,378 | 30.99 | 125,329 | 91.8% |

[All panels by scan](results/winding-native.csv) · [UV measurements](results/winding-panels.csv) · [VC3D exports](results/panel-check.csv) · [Data credits and licence](NOTICE.md#winding-details)

For each download we sampled the UV grid, read the TIFXYZ files back and converted them with `vc_tifxyz2obj --no-inpaint`. Each valid sample gave one OBJ vertex and each complete cell two triangles.

## Trace another panel

Build the [radial and helix libraries](RIM_REPLAY.md) and set `RADIAL_LIB` and `HELIX_LIB`. Run the following commands with a fresh output folder for each scan.

~~~sh
code=0125
src="scan-$code"
dst="panels-$code"
python scan_inputs.py masks "$code" --fetch
python full_scan.py "masks/$code" "masks/$code.json" "$RADIAL_LIB" "$src" "PHerc$code" \
    --sectors 24 --scale 4 --angles 768 --dz 16 --workers 2
python meridians.py "$src"
python sweep_order.py "$src"
python spiral_scan.py "$src" "$HELIX_LIB" "$dst"
python atlas_uv.py "$src"
python winding_panel.py "$dst/strips.zip" largest.zip --pack
~~~

Use this recipe for 0125, 0191, 0257, 0268, 0306B, 0343, 0800, 0813, 0826, 1218 and 1447. For the other eleven scans use the [scan settings in the atlas](RIM_REPLAY.md#scan-path) through `spiral_scan.py`, then pack the resulting `strips.zip`. To rebuild the viewer run `python panel_gallery.py results/panels viewer.html`.

For scans with existing winding maps, [compare two surfaces in CT](WINDING_FUSION.md) or [reconnect maps in winding order](WINDING_FUSION.md#joining-existing-winding-maps).
