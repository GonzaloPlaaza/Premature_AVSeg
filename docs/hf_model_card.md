---
license: mit
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - retina
  - fundus
  - retinopathy-of-prematurity
  - artery-vein-segmentation
  - medical-imaging
---

# An artery–vein segmentation for retinopathy of prematurity images

Weights of the models described in the [Premature_AVSeg](https://github.com/GonzaloPlaaza/Premature_AVSeg) repository
(code, annotations and instructions to reproduce the experiments). <!-- TODO: add paper / abstract link when available -->

## Model

- Architecture: U-Net with a RepVGG-B3 encoder (`base_unet_repvgg_b3`, built with `segmentation_models_pytorch` / `timm`), 4 output classes:
  background, artery, vein, crossing (artery and vein overlap).
- Input: RGB colour fundus image, ImageNet normalisation, fed at its native resolution (640 × 480 for RetCam), padded to a multiple of 32.
- Output: per-pixel class probabilities. The released model is a **5-fold ensemble**: the softmax is averaged over the five models and
  four flips (none, horizontal, vertical, both).

## Files

| file | content |
|---|---|
| `ensemble_200e/fold_1.pth` … `fold_5.pth` | model weights (plain PyTorch `state_dict`) of the five cross-validation folds, checkpoint with the best validation macro-Dice |
| `ensemble_200e/SHA256SUMS` | checksums |

## Training data

The 100 RetCam images of the i-ROP dataset (Kalpathy-Cramer, Hoebel & Campbell, 2025, [doi:10.5281/zenodo.16586250](https://doi.org/10.5281/zenodo.16586250),
CC BY 4.0) with our manual artery/vein/crossing annotations (CC BY 4.0, in the GitHub repository). The five folds are patient-grouped
(`splits/irop_5fold.csv`); each model was trained on 80 images and selected on the remaining 20.

## Training procedure

ImageNet-initialised RepVGG_B3 encoder with a U-Net decoder, cross-entropy + Dice loss, NAdam (learning rate 1e-4, cosine warm restarts every 5 epochs), batch size 4,
mixed precision, 200 epochs, augmentation (affine, colour jitter, contrast, bias field, blur, noise). Full details and the exact commands are in
the GitHub repository (`train.py`).

## Evaluation

On 439 RetCam images (214 infants) from Hospital Sant Joan de Déu (HSJD), never seen in training (private data). Mean ± SD over images.

| method | Dice artery | Dice vein | Dice vessel | clDice artery | clDice vein | clDice vessel |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| **This model (5-fold ensemble)** | 0.719 ± 0.100 | 0.867 ± 0.062 | 0.872 ± 0.051 | 0.760 ± 0.100 | 0.901 ± 0.053 | 0.918 ± 0.032 |
| OCULAR-Net | 0.642 ± 0.118 | 0.791 ± 0.063 | 0.793 ± 0.042 | 0.726 ± 0.124 | 0.855 ± 0.070 | 0.871 ± 0.040 |
| RetSAM | 0.547 ± 0.113 | 0.741 ± 0.058 | 0.740 ± 0.042 | 0.619 ± 0.127 | 0.831 ± 0.064 | 0.830 ± 0.042 |
| AutoMorph | 0.341 ± 0.135 | 0.633 ± 0.100 | 0.671 ± 0.059 | 0.399 ± 0.149 | 0.689 ± 0.111 | 0.747 ± 0.066 |

## Usage

```bash
git clone https://github.com/GonzaloPlaaza/Premature_AVSeg && cd Premature_AVSeg
pip install -r requirements.txt
python scripts/download_weights.py
python inference.py --weights weights/ensemble_200e/fold_*.pth --input_dir my_images --out predictions/ours --save_rgb
```

## Intended use and limitations

- Research use only. This is **not a medical device** and must not be used for diagnosis or treatment decisions.
- Trained on 100 images from one public dataset of posterior-pole RetCam images of premature infants; performance on other cameras,
  fields of view or populations has not been established by this release.
- Segmentation errors are most frequent for arteries and crossings (lowest Dice) and for very thin peripheral vessels.

## Citation

Please cite the GitHub repository (see its `CITATION.cff`) and the i-ROP dataset above.

<!-- TODO: final citation once the Zenodo DOI of the release is available -->
