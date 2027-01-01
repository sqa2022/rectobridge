# Data credits

## Winding details

The [route collection](https://github.com/sqa2022/rectobridge/blob/main/WINDING_FUSION.md) contains seam coordinates derived from [TurnLinks](https://github.com/marttibot/turnlinks-data/tree/b5dad31f7175f40059235f3c7653aedede4c151e) by marttibot and [Sheetwalk](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0) by musicowololo-source. The panel archives and the interactive gallery use surfaces traced from EduceLab and Vesuvius Challenge M7 predictions with fitted UV control points. The source volume, sampling and original panel are recorded in each archive. These derived data carry the [CC BY-NC 4.0 licence](https://creativecommons.org/licenses/by-nc/4.0/). The comparison on PHerc0332 also uses [AxWraps](https://github.com/axquiles/AxWraps/releases/tag/v1.2.0) by axquiles and [scrollturns](https://github.com/NikhilGogu/scrollturns) by NikhilGogu through the corresponding TurnLinks releases. See the CT credit below.

The CT views, support maps and 21 × 21 grids in `results/winding` use the scan authorship and [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/) below. The samples come from PHerc1451 (20260319101107) and PHerc0332 (20251211183505). RectoBridge registers [Sheetwalk](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0) grids to [AndreasHad04's winding maps](https://github.com/AndreasHad04), resamples the surface and fits it to the M7 prediction. The views use contrast-adjusted CT sections and a projection through the paper. The comparison tables use [TurnLinks](https://github.com/marttibot/turnlinks-data) and the fibre scorer by [Abd-Elilah Tauil](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair).

## Joined strips

The [seam views](STRIPS.md) use the level-2 masked scans of PHerc0332 and PHerc1451, sampled on new cuts through the [Sheetwalk](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0) winding grids by musicowololo-source. The two images, the rendered surface textures and the underlying scan data carry [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We added a view of each cut, a projection onto the CT slice and coloured traces.

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Vesuvius Challenge.

[Trace comparisons](STRIP_TESTS.md) also use [TurnLinks](https://github.com/marttibot/turnlinks-data/tree/b5dad31f7175f40059235f3c7653aedede4c151e), [hand-traced fibres](https://dl.ash2txt.org/other/annotators/fibers_db/), [Stos](https://huggingface.co/scrollprize/stos) and the Winding Join checkout credited below. [Layer comparisons](CROSSINGS.md) use [FiberJoin's panels](https://github.com/rotem4997/fiberjoin/tree/4d9455b7547828dcace62ec214911b9a3ad19a1a/results) and cite the [plymatch results](https://github.com/CarlQLange/vesuvius-plymatch/blob/8c2031e029a9bea10990c86c0a844c59fa3df974/docs/results.md).

## Turn refinement and scan atlas

The [scroll desk](SCROLL_DESK.md) also uses all 862 secondary pieces, 1,362 Studio ink maps and the available defect coordinates from these five releases. The reader adds nearest-node lookup, new edge estimates, geometry-based warnings, local M7 refitting on PHerc0139 and independent CT fields. Source data, registered views, profiles and model files remain local. The derived data retain their source terms. The published tables contain aggregate counts and measurements.

The five turn sets use the main meshes, turn numbering and marks published by AndreasHad04 in [PHerc0139](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac), [PHerc1451](https://github.com/AndreasHad04/voluta-pherc1451/tree/b926fa287906ba117f06c21eef8a38290d62a9c5), [PHerc0332](https://github.com/AndreasHad04/voluta-pherc0332/tree/3cf2f0377cf044476db9ae8b86ff27f280fe86d4), [PHerc0842](https://github.com/AndreasHad04/voluta-pherc0842/tree/5398226ae8f5d75e7972330d6c18d78313467b4c) and [Paris 4](https://github.com/AndreasHad04/voluta-paris4/tree/e253afbde5f20b1b3d7671ce8dfc0b8a8daa9324). Their data and derived surfaces and images retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). RectoBridge extends short margins, subdivides cells, optionally adjusts normals and produces per-site support flags. The caution masks on PHerc0332 and Paris 4 follow the author's reported numbering errors. PHerc0842 remains in the author's reconstruction frame.

Scans, meshes, hand-traced fibres and the centre lines come from the [Vesuvius Challenge and EduceLab](https://github.com/ScrollPrize/open-data). The upstream winding model is credited to Sean Johnson and the Vesuvius Challenge team. The [PHerc1451 fibres](https://dl.ash2txt.org/other/annotators/fibers_db/PHerc1451/) supplement the PHerc0139 evaluation below. The held-out list, centre lines and external fibre metric are from [Abd Elilah Tauil](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair/tree/3842f827aa9f30bc022fc6a98f9697b3b5e254e0).

The independent atlas traces M7 from the open scans, samples native CT, fits local depth and runs Domenico Russo's [Reader V5](https://github.com/DomRusso2/reader-v5) over fixed fields. The local charts, sections, CT samples and exports retain the data terms above. The repository contains the software, measurements and block identifiers with digests. See [replay](RIM_REPLAY.md) for versions.

## Whole scans and the reading room

[Unwrapping](UNWRAPPING.md) uses the Vesuvius Challenge and EduceLab [open data](https://github.com/ScrollPrize/open-data) and the scan credits below. PHerc0139 uses CT 20250728140407, the t2 registrations W023–059, M7 and the [r2 transformation](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json) from 20260102150214. PHerc0175A and B use their corresponding M7 predictions. See [Radial tracing](#radial-tracing) and [Full-width bands](#full-width-bands). The tracer resamples the masks, orders patches and exports new surfaces and coordinates.

The two registered editions derive from all 118 turns, review marks and Studio projections in [VOLUTA v1.1](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac) by AndreasHad04. Studio is by Priyank Aranke. The independent strips use Domenico Russo’s Reader V5 as credited in [Eight leaves](#eight-leaves). We adjust vertex positions, preserve input marks, flag weak support and compare the textures on common rays. The [hand-traced fibres](https://dl.ash2txt.org/other/annotators/fibers_db/PHerc0139/) are from the Vesuvius Challenge team. We run [Abd Elilah Tauil’s scorer](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair/tree/3842f827aa9f30bc022fc6a98f9697b3b5e254e0) in a separate checkout.

The source scans and derived data, including the locally generated views and meshes, retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and the source credits. The repository software licence applies to our code. The unroll tables contain measurements and the CT inventory contains file identifiers and digests.

## Winding comparisons

The [CT seam audit](JOIN_CT.md) resamples masked Vesuvius Challenge CT scans PHerc0139 (20250728140407), PHerc1451 (20260319101107), PHerc0332 (20251211183505) and PHercParis4 (20260411134726). The Vesuvius data credit below and VOLUTA release credits above apply. The landmark controls use AndreasHad04's published defect coordinates. Changes include directional differences, normal offsets, cell interpolation, cropping, contrast adjustment, overlay geometry and screening. The derived measurements and figure in `results/join-ct-*`, local profiles and registered images retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [array names](join_scan.py).

The [roll assembly and inspector](JOIN_STACK.md) use the five primary VOLUTA releases and their marks, Studio ink and reconstruction frames credited under [Turn refinement and scan atlas](#turn-refinement-and-scan-atlas). RectoBridge selects exposed margins, adds connecting faces and writes native vertex addresses. The PHerc0139 evidence check uses M7 and t2. The displacement test follows the Sheetwalk and Winding Join sources below. The measurements in `results/join-*.csv` and locally generated surfaces, recipes and inspection data preserve [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The source code is MIT licensed.

The [multi-turn strip study](CHAIN.md) uses the 37 original PHerc0139 t2 registrations, M7 and local radial reconstruction credited under Radial tracing. We rank the charts, warp overlap regions, test connections, save original source addresses and compare crossings against the mask and the automatic sweep. The derived tables and locally generated geometry and viewer use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The stack uses Winding Join's correspondences, path search and shape checks via the separate checkout credited below.

The [overlap study](FLANKS.md) uses PHerc0139, PHerc0211 and PHerc1447 winding grids from [musicowololo-source, Sheetwalk scrolls-1.1.0](https://github.com/musicowololo-source/sheetwalk/releases/tag/scrolls-1.1.0) and [Vesuvius Challenge](https://scrollprize.org/data) scans by Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales. We fit maps across withheld sections, resample connected pieces, check their source locations and report aggregate errors and counts. Respect the source credits and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms for resulting data.

The benchmark design, baseline measurements, anchor extraction, crossing and quality checks use [Winding Join](https://github.com/phantom755/winding-join/tree/d208c7cd668093dc4c8eb13bebce879b6faca512) via a separate checkout. The window construction adapts the geometry and acceptance protocol in its patch module. See [their source notes](https://github.com/phantom755/winding-join/blob/d208c7cd668093dc4c8eb13bebce879b6faca512/SOURCES.md) and license below.

```
MIT License

Copyright (c) 2026 Winding Join contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Full-width bands

The [inclined patches](INCLINE.md) use these same bands, M7 (CC BY-NC 4.0) and ATLAS-15k (© 2026 Samir Lerognon, MIT) credited below. The correction learns from the PHerc0175A references. Changes include local rotation, masked tracing, profile resampling, a learned depth update and ray scoring. The comparison tables report counts against the winding-scan v1 releases listed here. Generated surfaces and measurements retain the data attribution and CC BY-NC 4.0 terms.

The [continuous stack](TOWER.md) and [direction comparison](DIRECTIONS.md) also use PHerc0800 Lasagna normals `20250521135224-lasagna-20260419180421` from the [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data) under the attribution and CC BY-NC 4.0 terms below. The tables report counts, area sums, hashes and comparisons. We sample grids in each scan, assemble radial fragments, trace Cartesian sections, extend their edges and compare the estimates with measurements from ATLAS and Lasagna. The direction metric and normal encoding follow [damsolanke's check_direction.py](https://github.com/damsolanke/winding-scan/blob/cc63686b961103602ee3e9a151a2f9941cef1b41/mesh/check_direction.py).

The [four-band comparison](BANDS.md) uses the two public scans PHerc0175A 20250521115057 and PHerc0800 20250521135224, their M7 predictions and the ATLAS-15k reference grids credited under [Regional survey](#regional-survey-and-direct-ct-tracing). We estimate the centre, trace radial surfaces, join half-turn patches and sample the seams. The [block manifest](results/band-blocks.csv) records input checksums. The comparison reads W020–110 from [damsolanke, winding-scan v1](https://github.com/damsolanke/winding-scan/releases/tag/v1), derived from Vesuvius Challenge data, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We calculate intersections and coverage counts on those grids. Download the mesh archives separately.

## Continuations and cut review

The [tear and hidden-gap comparisons and cut review](CONTINUATIONS.md) use the published [FiberJoin trial reports](https://github.com/rotem4997/fiberjoin/tree/cc6408bce26a665351f5901b6f67e05751db65be/results). The new measurements change the candidate ranking, match conditions and handling of provisional links. The tables contain counts by panel or scan. Candidate measurements and source volumes remain with their providers.

## Local surface tracing

The [inner face experiments](SKIN.md) use the same scans, M7 predictions, First-pass grids and ATLAS strips as the local tracing measurements. Added operations include inward edge estimation, depth correction around a marked point and repeated measurements with a shifted origin.

The [local grid measurements](MARCH.md) use the same Vesuvius Challenge M7 masks and ATLAS strips credited below. Changes include local tangent fitting, grid refinement, surface selection and normal-line scoring. The scan data terms are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The comparative counts use our measurements on [First-pass Sheets v1.0.0](https://github.com/ArcheyChen/herculaneum-first-pass-sheets/releases/tag/v1.0.0).

## Regional survey and direct CT tracing

The [automatic tracing comparison](TRANSFER.md) uses the same 25 non-training survey boxes, ATLAS source strips and M7 masks described below. We rotated local coordinates, traced, adjusted depths, extended overlapping patches, selected patches at clicks and counted normal intersections. The seven matched comparisons use ArcheyChen's [First-pass Sheets v1.0.0](https://github.com/ArcheyChen/herculaneum-first-pass-sheets/releases/tag/v1.0.0), measured with the same ray test on both sides. Obtain the original windings from their release. Derived measurements follow the CC BY-NC 4.0 terms below.

Source scans, masks, learned detector parameters, meshes, example textures, prediction maps and numerical results for [the survey](SURVEY.md) use Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://github.com/ScrollPrize/open-data) (2026), and the team's [M7 prediction](https://huggingface.co/scrollprize/surface_m7_nnunet). [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [regions](results/survey-boxes.json), [benchmark windows](results/box-locations.json), [raw CT volumes](results/direct-cases.csv) and [training locations](results/cube-location.csv) identify the scans. Changes include cropping, fitting a local detector, tracing, trimming, orthogonal surface matching, resampling and scoring. The reference grids use [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), copyright © 2026 Samir Lerognon, [MIT](LICENSE). The separate Reader V5 dependency and its weights are credited below.

Benchmark protocol, boxes, published AllSheets and VC3D scores, and external scoring implementation by Joris Viaud, [AllSheets](https://github.com/JorisViaudQuantAI/allsheets/tree/c2194d303a7714ddd40ed2f695f99903c23b1347/benchmark) (2026), [MIT license](results/allsheets-license.txt). The external scorer runs from its own checkout. The tables include our measurements on those boxes.

## Multi-patch and radial assemblies

The assembly examples, source masks, contact fits and ATLAS section of the inspector use the MIT licensed [ATLAS-15k grids](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), copyright © 2026 Samir Lerognon. The source IDs are in [assembly-audit.csv](results/assembly-audit.csv). The roll files and the radial section of the inspector use PHerc0139, scan 20250728140407, the M7 predictions, original scan authors and registrations credited under [Radial tracing](#radial-tracing), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes include matching and trimming contours, TIFXYZ export, occupancy profiles and distance checks.

## Overlapping patches

Original geometry for the [join study](JOIN.md) comes from [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), copyright © 2026 Samir Lerognon, [MIT](LICENSE). The archive of contact points, example input and joined meshes, donor masks, benchmark and audit tables use those terms. The underlying patches are credited by their ATLAS IDs in the [pair list](results/seam-pairs.csv) and example manifests.

The textures and axial sections in `results/seam-views.jpg` use the [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data), CT scans of Herculaneum Papyri by Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al. (2026), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). PHerc0009B 20250521125136, PHerc0358 20250821151737, PHerc0800 20250521135224 and PHerc1545 20250821151648. Changes include resampling on the joined meshes, masking, contrast adjustment and cross-section overlays.

## Point tracer

The two HTML files under `results/point-*`, the illustrations, `point.npz` and the CT-based predictions use the [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data), CT scans of Herculaneum Papyri by Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al. (2026). [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes include cropping, resampling, fitting and contrast adjustment. The [case list](results/point-cases.csv) identifies the eight source volumes. The local-only build includes the learned weights without CT examples.

Reference grids in `results/point-grids.npz`, the comparison viewer, training and test coordinates use Samir Lerognon's [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), copyright © 2026 Samir Lerognon, [MIT](LICENSE). The RectoBridge software is MIT licensed.

## Eight leaves

The release under `results/leaf-*` and `results/leaves*` covers PHerc0139, scan 20250728140407 at 9.362 µm. It uses the CT, M7, VOLUTA v1.1 meshes and quality maps credited under [Radial tracing](#radial-tracing). Reference ink comes from the same [VOLUTA release](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac) by AndreasHad04, using Priyank Aranke's Studio model on the 20261223220525 reconstruction. We projected that ink onto the original volume's rays, cropped and contrast-adjusted views, traced and refined eight surfaces and generated new ink maps on their CT slabs. Derived data and images are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

We used Domenico Russo's [Reader V5](https://github.com/DomRusso2/reader-v5/tree/6b9b3d21120c688786dc6e27746963b84d508aae) under MIT with his [CC BY-NC 4.0 weights](https://huggingface.co/domenicor046/reader-v5/blob/187f7bd61d9597a01e5e46740da8bcdc55d49b6c/reader-v5.pt). Both are separate downloads. The RectoBridge code is MIT licensed.

## Sheet repair

The six W044–W049 windows in `results/stitch*` use the PHerc0139 20250728140407 scan, M7 prediction and t2 registrations credited under [Radial tracing](#radial-tracing), and the same VOLUTA v1.1 source, authors and licence. The meshes, viewer, pictures and measurements use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We subdivided the registrations, estimated normal displacements, extracted patches based on agreement with marked VOLUTA faces, sampled the CT and annotated cross-sections. We used the locations reported by [daskaersan and AndreasHad04](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-8041655375). The code is MIT licensed.

## Branch desk

The derived branch measurements and annotated cuts in `results/fork*` use [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data#license) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). CT scans of Herculaneum Papyri by Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al. (2026). PHerc0139 20260102150214 and PHerc1451 20260319101107, 2.399 µm series, downsampled levels 1 and 2. Changes include local cuts, interpolation, intensity scaling, traces, comparison tables and a review interface.

We use the positions of disputes between AndreasHad04 and Abd Elilah from [TAUIL-Abd-Elilah, spiral-fit-repair](https://github.com/TAUIL-Abd-Elilah/spiral-fit-repair/tree/3331563b2950fe8660a3bfd0a54fc1935791e118/places) and fibre readings from the Vesuvius Challenge team. The 78-place selection, corrected and 100-place starts, start audit and OneSheet comparisons are from [Pray Apostel, OneSheet](https://github.com/praysimanjuntak/onesheet/tree/85411606bed2d8204a42daeb0b2bf71276a49328/src/winding/plans) and its [published results](https://github.com/praysimanjuntak/onesheet/tree/85411606bed2d8204a42daeb0b2bf71276a49328/results), [data licence](https://github.com/praysimanjuntak/onesheet/blob/85411606bed2d8204a42daeb0b2bf71276a49328/LICENSE). We converted ZYX to XYZ, encoded endpoints as A/B and grouped shared fibres. Ridge totals come from [AnonymousCat, Papyrus Ridge](https://github.com/waleed2247/papyrus-ridge-tracer/tree/eec19582aa7bc64900b72db244485f4698736d39/continuation/contact139/branch_review), with individual common-start calls reconstructed from OneSheet's published comparison. The RectoBridge source code is MIT licensed.

## Radial tracing

The [multi-turn reconstruction](HELIX.md) uses the PHerc0139 native M7 survey, mask blocks and t2 registrations credited in this section. It estimates turns, filters order violations, revisits mask samples and fits planar coordinates. The helix measurements and locally reconstructed surfaces and coordinate maps are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The [full-height study](HEIGHT.md) uses the same PHerc0139 scan, M7 predictions and t2 registrations credited below, under CC BY-NC 4.0. The [level-two manifest](results/height-inputs.csv) and [original-resolution manifest](results/radial-blocks.csv) identify the inputs. The height and reach tables report measurements after resampling, tracing overlapping windows, trimming and joining charts, testing seams, and extending native strips. The offline viewer renders cross-sections of the prediction and outlines derived from the meshes.

The scan, masks, registrations and all derived files under `results/radial*` use the [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data) credit and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. PHerc0139, scan 20250728140407, M7 surface prediction 20260413222639, and the 37 [t2 registration IDs](layers.py) are by Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al. (2026). Modifications include polar sampling, surface tracing and filtering, distance measurements, TIFXYZ export, CT crops, texture resampling, contrast adjustments and annotations.

The agreement checks, filtered geometry and comparison views also use [VOLUTA PHerc. 139 v1.1](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac) by AndreasHad04, turns T043–050 and quality maps. The source scan and published wraps are from the Vesuvius Challenge and EduceLab. [Original credits](https://github.com/AndreasHad04/pherc139-unrolled/blob/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac/README.md#licence-and-credits). These comparisons and changes use the same CC BY-NC 4.0 license.

Box definitions, reference results and evaluation protocol come from [AllSheets](https://github.com/JorisViaudQuantAI/allsheets/tree/c2194d303a7714ddd40ed2f695f99903c23b1347) by Joris Viaud (2026), [MIT](https://github.com/JorisViaudQuantAI/allsheets/blob/c2194d303a7714ddd40ed2f695f99903c23b1347/LICENSE). The benchmark runner imports its scorer from a separate checkout. The RectoBridge code is MIT licensed.

## Local gaps

The variable-count meshes, review tables, figures and offline viewer (`results/gaps*`, `gap-views.png`, `gap-*.csv`, `turn-audit.csv`, `chart-check.csv`) extend the intervening-layer study below. They use the same PHerc0139 data, credits and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. The review tool samples raw scan patches, adjusts contrast, traces surface intersections and overlays them on axial sections. Individual vertices in the map are rounded to quarter voxels. The exported TIFXYZ coordinates retain float32 precision.

The cross-check uses [VOLUTA PHerc. 139 v1.1](https://github.com/AndreasHad04/pherc139-unrolled/tree/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac) by AndreasHad04, turns 043–050 and accompanying quality marks, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Source scan and published wraps by the Vesuvius Challenge and EduceLab. We intersect the turn meshes with registration normals and report counts, positional agreement and review flags. The VOLUTA data are used for comparison only. See the [original credits](https://github.com/AndreasHad04/pherc139-unrolled/blob/f213afe7e8ce8f6e6eb2b6037b82895b707b97ac/README.md#licence-and-credits).

## Intervening layers

The PHerc0139 inputs to the two-ended solver are the t2 registrations and m7 mask of scan 20250728140407, with the Vesuvius Challenge attribution and CC BY-NC 4.0 terms in the following section. This applies to the derived meshes, ray data, crops, plots, tables and learned parameters in `results/infill*`, `results/bracket-46-47.npz`, `infill23.npz` and `infill47.npz`. The study samples profiles between meshes, trains models for layer count and position, traces intermediate surfaces, evaluates them against hidden registrations and renders CT textures and section overlays. [The input list](https://github.com/sqa2022/rectobridge/blob/main/layers.py) identifies the registrations.

The ray geometry, evaluation protocol and ten PHerc0139 comparison pairs follow HTC682, [Scroll Between](https://github.com/HTC682/scroll-between/tree/98a732025d8cf91cda78d758638b38d2959a72ac), copyright 2026 HTC682, [MIT license](https://github.com/HTC682/scroll-between/blob/98a732025d8cf91cda78d758638b38d2959a72ac/LICENSE). Earlier reports on the W046–047 gap include [nerln's investigation](https://github.com/ScrollPrize/villa/issues/1547) and [mrluker's axial survey](https://github.com/ScrollPrize/villa/issues/3076). The sampling and comparison scripts import a separate checkout. Its forward solver provides the baseline depths and associated overlays. The neural count and position estimator, training code and offline fitter are part of RectoBridge.

## PHerc0139 winding study

The matched cuts and textures in `results/native-xy.html` and `results/native-xy.png` use the same PHerc0139 CT source, attribution, changes and CC BY-NC 4.0 terms as the winding study below. The fitted traces show the phase and learned models at identical locations.

The controls, depth samples, coordinates, diagrams, evaluation tables and learned weights in `results/native-grid*` and `native_grid.npz` are derived from the Vesuvius Challenge PHerc0139 t2 registrations and the m7 mask for scan 20250728140407. The Vesuvius credit and CC BY-NC 4.0 terms below apply. See [the registration list](https://github.com/sqa2022/rectobridge/blob/main/layers.py) for W023–040 and W047–059. Changes include sparse sampling, ray counts, model fitting, reconstruction, coordinate comparison, CT rendering and overlays. The code is MIT licensed.

The Vesuvius Challenge credit and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms below apply to the derived training data and `transport.npz`, and to the sampled CT, surface images, contours and measurements in `results/transport*`. The [comparison](TRANSPORT.md) uses W047–055 to train the model, eight even-numbered windings from W024 to W038 and W056–059 for evaluation. The m7 mask was produced by the [m7 team](https://huggingface.co/scrollprize/surface_m7_nnunet). We trained on resampled, masked registrations, traced new surfaces, intersected them with CT planes and rescaled contrast. We also ran [Papyrus Front](https://github.com/phantom755/papyrus-front/tree/f726091decaf2c4d399ce1e45798fc1288355a28), © 2026 Papyrus Front contributors, [MIT](https://github.com/phantom755/papyrus-front/blob/f726091decaf2c4d399ce1e45798fc1288355a28/LICENSE), from a separate checkout. Figures label its outputs.

The local tracing model `recenter.npz` was trained on masked extensions of W047–055. The two W059 inputs in `results/extension.zip` are masked TIFXYZ grids and excerpts from the Vesuvius Challenge m7 prediction on scan 20250728140407. The error maps use the same registrations. The Vesuvius Challenge data credit and CC BY-NC 4.0 terms below apply to these adaptations. [Source segment identifiers](layers.py) and [case definitions](recenter_demo.py) specify the traces. The toolkit code is MIT licensed.

The W059 archive in `results/from-w059.zip` and CT editor in `results/trace-next.html` use the same PHerc0139 data credit and CC BY-NC 4.0 terms below, including exported surface candidates. The editor samples two perpendicular families of CT sections along source normals. Its selection records store local row, column and depth. Its source registration is `20250223000000-w059_2025022312` on scan `20250728140407`.

The Vesuvius Challenge credit and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms below apply to the derived crossing profiles and distances in `crossings/`, the fitted `step.npz` weights and the CT strips, overlays, masks, coordinates and proposals in `results/adjacent.png`, `results/next-xy.png`, `results/w057-two-steps.npz`, `results/crossings.html`, `results/next-sheet.zip` and `results/review-patches.zip`. For this study we used W023–W040 and W047–W059 on PHerc0139. [The manifest](https://github.com/sqa2022/rectobridge/blob/main/layers.py) identifies the original segment versions, and [the m7 reader](https://github.com/sqa2022/rectobridge/blob/main/ripple.py) identifies the surface prediction. Adaptations include counting binary m7 responses along nine rays, intersecting registered surfaces, fitting the model, computing candidate coordinates, contrast adjustment and annotation. The example archive reproduces the W058 input with a distinct segment ID. The code remains under MIT.

The coordinates in `results/PHerc0139-w056-w059.zip`, the scans, contours, fitted surfaces and reference views in `results/turns.png` and `results/turns/*.html` are derived from Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://github.com/ScrollPrize/open-data) (2026) and the Vesuvius Challenge team's registered traces and surface predictions. These artifacts are shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) under the [dataset terms](https://scrollprize.org/data#licenses). Changes include subsampling, interpolation, phase-based fitting, rendering, rescaling, cropping, contrast adjustments and overlays. The software license applies separately to the code.

We used the masked 9.362 µm scan 20250728140407 at levels 0 and 2, the level-0 m7 surface mask `20250728140407-surface-20260413222639-surface-m7-L0-th0.2` and the t2 registrations of w056 through w059. Full source paths in the public Vesuvius bucket are in the [upstream manifest](https://github.com/nestorvfx/RectoLocalScrollSolvers/blob/54435f432b755469c4214105037507f667dd18f9/benchmark/cases.yaml). Figures show reconstructions of existing traces. The corresponding inputs are sampled control grids. The actual mesh traces come from the Vesuvius Challenge team.

The MIT-licensed source grids in [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f) were created by Samir Lerognon (Qualzz20), 2026. The [MIT permission and warranty terms](LICENSE) apply to the example coordinates, the geometry in the review page and the derived proposal tables. RectoBridge contributes the fitted interpolation and bending kernels, solvers, review workflows, proposed additions and replay experiments.

The CT panels in `results/ct.png` are adapted from Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://github.com/ScrollPrize/open-data), 2026. The panels use resampled CT sections, local contrast, projected paths and labels. This figure is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The scan URLs are recorded in the source ATLAS rows. No raw volume is included.

The same CT credit and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms apply to the XY and texture panels in `results/xy.png`, the CT content of `results/workshop.png` and the WebP images in `results/scans/`. The [gallery](GALLERY.md) identifies each source grid. Those views use the masked PHerc0800 scan 20250521135224 at 8.64 µm, with cropped XY sections, normal-offset resampling, local contrast and overlaid mesh vertices. The exported geometry excludes all scan imagery.

The matched pair `results/input-surface.png` and `results/candidate-surface.png` use the same CT credit and CC BY-NC 4.0 terms. They show the PHerc0800 grid `PHerc0800-x03168-y06355-z11806` resampled at the centre layer under two different masks with a shared contrast mapping.

The two eight-scroll comparison figures use the following ATLAS IDs, in order.

- `PHerc0125-x05224-y03120-z04888`
- `PHerc0175A-x02840-y06507-z04778`
- `PHerc0358-x05279-y05477-z04159`
- `PHerc0483A-x02138-y05090-z12821`
- `PHerc0800-x02986-y05374-z13488`
- `PHerc0846B-x01848-y04812-z06810`
- `PHerc1203-x02635-y02743-z09565`
- `PHerc1545-x02229-y02597-z07674`
- `PHerc1545-x04409-y03396-z10500`

## Tracing release

The nine 49-point lattices in `results/pins.csv`, the corresponding reference geometries, derived fits and exported mesh coordinates use the above ATLAS-15k credit and MIT terms. The HTML files bundle the attribution. The CT content of `results/lattice/*.html`, `results/lattice.png` and `results/trace.png` is cropped, resampled and contrast-adjusted Vesuvius Challenge open data under the same CC BY-NC 4.0 license and authorship listed above. Scan IDs are PHerc0800 20250521135224, PHerc0139 20250728140407 and PHerc0211 20250821151803. The training and evaluation scripts read level 0 at the original archive. The source code is MIT licensed.

Benchmark design, example cases, reference-method scores and scoring code are from Mihajlo Nestorović (nestorvfx), [RectoLocalScrollSolvers](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9), 2026, [MIT](https://github.com/nestorvfx/RectoLocalScrollSolvers/blob/54435f432b755469c4214105037507f667dd18f9/LICENSE). Reference surfaces were traced or released by the Vesuvius Challenge team. The comparison scripts import a separate checkout. The numbers in the baseline columns of the comparison tables come from its published JSONL files.

## Three views and fibre comparisons

The [staggered tracing study](STAGGER.md) uses the same M7 predictions and ATLAS source grids as the regional survey. The derived measurements of the scan and masks follow the [open-data terms](https://github.com/ScrollPrize/open-data) above, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes include shifting the sampling grid, local plane fitting, contact alignment, masked depth estimation and intersection tests.

Comparative measurements use [ArcheyChen's released windings](https://github.com/ArcheyChen/herculaneum-first-pass-sheets/releases/tag/v1.0.0), [FiberJoin trials](https://github.com/rotem4997/fiberjoin/tree/cc6408bce26a665351f5901b6f67e05751db65be) and [TurnLinks winding grids](https://github.com/marttibot/turnlinks-data/tree/6a6490ad6c4f34c2eec0d06fdd2469925b979c91). The tables give aggregate measurements. Obtain the original inputs and their terms from the linked projects.
