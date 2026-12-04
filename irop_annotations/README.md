# i-ROP artery/vein annotations

Manual artery / vein / crossing annotations of the **100 RetCam images of the i-ROP dataset** (640 × 480 px, posterior pole,
retinopathy of prematurity). Every annotation has the file name of its image (`<image name>.png`).

The images are not included; see the main README for the download (Zenodo, doi:10.5281/zenodo.16586250).

## Colour code

| colour | meaning | label id |
|---|---|---|
| black `(0, 0, 0)` | background | 0 |
| red `(255, 0, 0)` | artery | 1 |
| blue `(0, 0, 255)` | vein | 2 |
| green `(0, 255, 0)` | crossing: artery and vein overlap | 3 |
| white `(255, 255, 255)` | uncertain vessel, ignored (none in this set; supported for other sets) | 255 |

`premature_av.data.decode_annotation` / `encode_label` convert between the colour code and label maps. For evaluation a crossing
pixel counts as both artery and vein.

## Cross-validation folds

`../splits/irop_5fold.csv` assigns every image to one of 5 folds (20 images each), grouped by patient (74 patient groups: images of
one infant are never split between folds; images of the numbered series without a site prefix that share a number are
conservatively treated as one patient).

## License

[CC BY 4.0](../LICENSE-annotations), the same licence as the i-ROP dataset. Please credit this repository (see `../CITATION.cff`) and the
i-ROP dataset: Kalpathy-Cramer, J., Hoebel, K., & Campbell, J. P. (2025), Zenodo, https://doi.org/10.5281/zenodo.16586250
