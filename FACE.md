# Follow the writing face

A trace down the centre of a papyrus sheet can be a few voxels away from the ink. On the older 7.91 µm scan of PHerc1667 we located the inner face on 140 CT cubes in the 7A gap. The tracer builds the sheets before seeing any reference positions.

[Detector and CT inputs](https://github.com/sqa2022/pherc1667-rescue/blob/main/STROKES.md) · [Face estimator](face.py) · [Measurements](face_score.py) · [Slice review generator](face_book.py)

## How far is the writing from the mesh?

For each reference point, intersect the generated surfaces along their chart axes. An intersection needs a complete cell. Count the nearest axial crossing within three native voxels. Each point counts at most once. Uncovered points remain in the denominator.

| CT used to trace the sheets | Charts | Original ridge | Shift 20 µm | Follow CT transition | Ink concordance on ridge → face |
|---|---:|---:|---:|---:|---:|
| [Bands interior](results/face-core.csv) | 1,137 | 2,956 | 4,987 | 5,095 | 53.83% → 59.56% |
| [Coherent export](results/face-coherent.csv) | 1,259 | 3,199 | 5,402 | 5,526 | 54.28% → 59.81% |
| [Reach preview](results/face-reach.csv) | 1,356 | 3,613 | 6,056 | 6,190 | 55.22% → 62.49% |

Each row uses the same 8,061 positions from 595 traces on 12 segments. The first row uses Rescue's implementation of the interior rule. Reach is an exploratory layer with higher exposure to false fills. At one voxel, the three methods on reach find 586, 3,292 and 4,638 positions. At six voxels, the fixed shift has a small lead over following the CT transition (6,853 versus 6,835).

We developed the rule on block layer 33 and checked it on layers 34 and 35. On those 107 cubes, 2,928, 4,656 and 4,774 of 6,178 points are within three voxels on reach. Following the CT transition beats the original ridge on 99 cubes, ties on three and loses on five. The final layer alone goes from 1,718 to 2,794 of 3,559. Nearby cubes can share a sheet.

## Does the difference survive ink scoring?

At each covered position sample the released Stos teacher at the mesh crossing, keeping the four XY rotations and within-cube ink/blank comparisons of the [direct test](https://github.com/sqa2022/pherc1667-rescue/blob/main/STROKES.md). Missing scores count as ties. Average the concordance of the 140 cubes equally. On the 107 check cubes, reach goes from 55.69% to 61.54%. With no mesh step, reading directly at transferred reference positions gives 70.07% on the full panel. This gap measures the cost of finding and sampling the surface.

These are finer-scan ink-map labels from nerln, based on Angelotti et al. (2026). The geometry is generated from CT alone. The evaluator uses the true position to choose the nearest generated surface, so this measures local coverage and discrimination at known sites. A tracer can score well here while switching sheets over longer distances. [Measure continuity separately](HEIGHT.md).

## Use on a local scan

Run [read_volume.py](read_volume.py) with the [surface library](SURVEY.md) and the approximate roll centre in global XY voxels. The origin is in ZYX. The example assumes a local 128³ TIFF from tile 33/4/12. Use this option for an inward-facing writing surface. Omitting it preserves the original ridge.

```sh
python read_volume.py --tiff cube.tif --origin 4224 512 1536 --pitch 7.91 --inner-center 1670 1670 --library ./libradial.so output
```

The local slope converts the 20 µm normal displacement to chart depth. The radial vector picks the inward direction. Across that ray, a short intensity profile gives more weight to the transition from bright papyrus into darker material. A weak or masked transition falls back to the fixed shift. A nearly tangential or out-of-bounds move leaves the measured ridge in place. The footprint stays fixed.

The TIFXYZ export, texture, profiles and measurements use full precision. The compact `surfaces.zip` stores quarter-voxel depths. The two exports carry the same footprint.

## Repeat the comparison

Make `selection.npz` and populate the cache as in [the 7A score instructions](https://github.com/sqa2022/pherc1667-rescue/blob/main/STROKES.md). Put that repository and the pinned official `stos_model.py` on PYTHONPATH. From this repository run

```sh
python face_score.py selection.npz ./libradial.so reach.csv --cache cache --offline --mode reach --weights stos-25.57m-linear-fs4.pt
python face_book.py selection.npz ./libradial.so review.html --cache cache
python -m unittest test_face
```

Use `--mode core` or `--mode coherent` on separate outputs to repeat the other rows. Without weights the first command measures geometry only. The offline review uses reach. It chooses the axial plane with the most nearby labels in each cube, independently of the scores. Filter by gains, ties or losses. Data and generated views remain subject to the [source terms](https://github.com/nerln/pherc1667-letters/blob/c9d13ee3d9bf71cd38152b357405a494e87deab3/LICENSE-DATA.md). CT and surface registrations by the Vesuvius Challenge.
