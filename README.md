# Premature_AVSeg

Artery–vein (A/V) segmentation of retinal images of **premature infants (retinopathy of prematurity, ROP)**.

This repository releases the code and the manual annotations of our experiments, in which a U-Net with a RepVGG-B3 encoder is
trained on the **100 RetCam images of the i-ROP set** and evaluated against off-the-shelf state-of-the-art A/V models
(**OCULAR-Net**, **RetSAM**, **AutoMorph**) on an independent, private set of ROP images (HSJD).

Accompanies an abstract submitted to ARVO 2027 (under review). <!-- TODO(authors): add title / link once available -->


## What is in this repository

```
Premature_AVSeg/
├── irop_annotations/        manual A/V annotations of the 100 i-ROP images (same file names as the original dataset)
├── splits/irop_5fold.csv    patient-grouped 5-fold cross-validation split
├── premature_av/            library: data, model, losses, metrics, training engine, inference
├── train.py                 training (5-fold CV or all images)
├── inference.py             segmentation with trained weights (ensembles, out-of-fold predictions, OCULAR-Net)
├── evaluate.py              Dice / clDice, patient-level statistics, paired tests
├── baselines/               RetSAM and AutoMorph runners + setup script
├── scripts/                 download_weights.py, export_weights.py, run_all.sh (end-to-end public benchmark on i-ROP)
├── data/                    (not versioned) the i-ROP images you download
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/GonzaloPlaaza/Premature_AVSeg.git && cd Premature_AVSeg
python -m venv .venv && source .venv/bin/activate        # or conda, Python >= 3.10
pip install -r requirements.txt
```
A GPU is strongly recommended for training (a 200-epoch fold takes a few minutes on one modern GPU).

## Data

### i-ROP images and annotations
The **annotations** are in [`irop_annotations/`](irop_annotations/) (colour-coded PNGs, one per image, named like the original image).
You can download the dataset from Zenodo:

> Kalpathy-Cramer, J., Hoebel, K., & Campbell, J. P. (2025). *Leveraging Deep Learning to Infer Continuous Predictions from Ordinal
> Labels in Medical Imaging* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.16586250

and put the 100 images (JPG / BMP / TIF, original file names) in `data/irop/`, e.g.
```bash
mkdir -p data/irop && unzip <downloaded archive>.zip -d data/irop
```
Images are matched to annotations by file name (extension ignored; sub-folders are searched), so no conversion is needed.
`data/irop/` is git-ignored.

### Your own test set
`evaluate.py` and `inference.py` take a CSV with the columns `name,image[,annotation][,group]`
(`annotation`: colour-coded PNG with the same code as the i-ROP annotations; `group`: patient / infant id, enables patient-level
statistics). This is how the paper evaluates on the private HSJD images, which cannot be shared.

## Reproducing the experiments

### 1. Train (5-fold CV on i-ROP)
```bash
for k in 1 2 3 4 5; do python train.py --fold $k --out experiments/native_e200; done
```
Defaults = paper: U-Net/RepVGG-B3 (ImageNet encoder), 4 classes (background, artery, vein, crossing), CE + Dice loss, NAdam
(lr 1e-4, cosine warm restarts every 5 epochs), batch 4, mixed precision, 200 epochs, native 640×480 input, augmentation
(affine, colour jitter, contrast, bias field, blur, noise). Validation every 5 epochs on the held-out fold; `best_model.pth`
= best validation macro-Dice, `last_model.pth` = last epoch.
Variant with 512×512 resized input: `--geometry resize:512`. Train on all 100 images: `--fold all`.

### Released weights
The five fold models of the paper (200 epochs, native resolution) are published on Hugging Face,
[`GonzaloPlaaza/Premature_AVSeg`](https://huggingface.co/GonzaloPlaaza/Premature_AVSeg), pinned to commit **`a95f98aa763f94452da95c6e01b8ad884cd5330a`** (the files used for the
results below). To use them instead of training:
```bash
python scripts/download_weights.py          # -> weights/ensemble_200e/fold_{1..5}.pth
python inference.py --weights weights/ensemble_200e/fold_*.pth --input_dir my_images/ --out predictions/ours
```
Retraining with the commands above should give very similar, but not bit-identical, results (GPU and library versions matter).

### 2. Segment new images
```bash
python inference.py --weights experiments/native_e200/fold_*/checkpoints/best_model.pth \
                    --input_dir my_images/ --out predictions/ours --save_rgb
```
The five fold models are ensembled (softmax averaged over models and 4 flips). Label maps are written to
`predictions/ours/labels/<name>.png` (0 background, 1 artery, 2 vein, 3 crossing) at the native resolution.

### 3. Baselines
```bash
bash baselines/setup_baselines.sh      #clones AutoMorph and RetSAM, downloads the public RetSAM/OCULAR-Net weights → external/
s
python baselines/run_automorph.py --csv my_set.csv --out predictions/automorph
python baselines/run_retsam.py    --csv my_set.csv --out predictions/retsam
python inference.py --weights external/weights/OCULAR-Net.pth --geometry resize:1024 \
                    --csv my_set.csv --out predictions/ocularnet                    # OCULAR-Net
```
All three run **without retraining**, using weights published by their authors; nothing from these projects is redistributed here
(RetSAM is under a non-commercial licence). Each baseline gets the full image, no image-quality filtering, and its own
pre-processing. RetSAM or AutoMorph can need their own environment (see their `requirements`). Replace `--csv my_set.csv` by
`--dataset irop` to run them on the i-ROP images.

### 4. Evaluate
```bash
python evaluate.py --csv my_set.csv --pred_root predictions \
       --methods ours ocularnet retsam automorph --ref ours --out results/my_set
```
Dice and clDice for artery, vein and all vessels at native resolution (crossings count as artery and vein, uncertain pixels are
excluded), at image and patient level, with paired two-sided Wilcoxon signed-rank tests over patients (Holm-corrected).

**Public benchmark on i-ROP only.** Without the private data, the same comparison can be run on the i-ROP images:
out-of-fold predictions of our models (every image is segmented by the model that did not see it) against the baselines.
```bash
python inference.py --oof experiments/native_e200 --checkpoint last_model.pth --out predictions/ours_oof
for m in automorph retsam; do python baselines/run_$m.py --dataset irop --out predictions/$m; done
python inference.py --weights external/weights/OCULAR-Net.pth --geometry resize:1024 --dataset irop --out predictions/ocularnet
python evaluate.py --dataset irop --pred_root predictions --methods ours_oof ocularnet retsam automorph --ref ours_oof --out results/irop
```
Reference results of this benchmark (100 images, mean ± SD over images; our 5 fold models at their last epoch, each image segmented
by the model that did not see it; OCULAR-Net = the public weights of the OCULAR paper, one model, 1024×1024 input):

| method | Dice artery | Dice vein | Dice vessel | clDice artery | clDice vein | clDice vessel |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| **Ours (out-of-fold)** | **0.704 ± 0.098** | **0.903 ± 0.047** | **0.907 ± 0.025** | **0.698 ± 0.109** | **0.899 ± 0.057** | **0.910 ± 0.033** |
| OCULAR-Net | 0.507 ± 0.164 | 0.770 ± 0.076 | 0.809 ± 0.039 | 0.539 ± 0.170 | 0.775 ± 0.084 | 0.829 ± 0.049 |
| RetSAM | 0.475 ± 0.119 | 0.730 ± 0.050 | 0.728 ± 0.041 | 0.530 ± 0.136 | 0.812 ± 0.059 | 0.805 ± 0.044 |
| AutoMorph | 0.326 ± 0.142 | 0.647 ± 0.138 | 0.706 ± 0.080 | 0.362 ± 0.156 | 0.701 ± 0.151 | 0.760 ± 0.093 |

At patient level (74 groups) our model is better than every baseline on every class and metric (paired Wilcoxon, Holm-adjusted p < 1e-10).
These numbers are not comparable with the HSJD table below, which is an external test on a different set.

`scripts/run_all.sh` chains everything. (The i-ROP images are in the training data of our models, so out-of-fold numbers are a
cross-validation estimate within the i-ROP distribution, not an external test.)

## Results reported in the abstract

Test set: 439 RetCam images (214 infants) from HSJD, never seen during training. Models trained on i-ROP only (200 epochs,
native resolution, 5-fold ensemble). Mean ± SD over images; Dice / clDice.

| method | Dice artery | Dice vein | Dice vessel | clDice artery | clDice vein | clDice vessel |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| **Ours (i-ROP, native)** | **0.719 ± 0.100** | **0.867 ± 0.062** | **0.872 ± 0.051** | **0.760 ± 0.100** | **0.901 ± 0.053** | **0.918 ± 0.032** |
| Ours (i-ROP, 512 resize) | 0.679 ± 0.099 | 0.847 ± 0.057 | 0.847 ± 0.047 | 0.729 ± 0.101 | 0.892 ± 0.052 | 0.904 ± 0.034 |
| OCULAR-Net | 0.642 ± 0.118 | 0.791 ± 0.063 | 0.793 ± 0.042 | 0.726 ± 0.124 | 0.855 ± 0.070 | 0.871 ± 0.040 |
| RetSAM | 0.547 ± 0.113 | 0.741 ± 0.058 | 0.740 ± 0.042 | 0.619 ± 0.127 | 0.831 ± 0.064 | 0.830 ± 0.042 |
| AutoMorph | 0.341 ± 0.135 | 0.633 ± 0.100 | 0.671 ± 0.059 | 0.399 ± 0.149 | 0.689 ± 0.111 | 0.747 ± 0.066 |

At infant level (n = 214) the ranking is the same and every difference with our model is significant (paired Wilcoxon, Holm-adjusted
p < 1e-8). 

> **Note on OCULAR-Net.** The table uses a newer version of OCULAR-Net trained also on out-of-distribution artery/vein annotated retinal images. The weights released on Hugging Face (`GonzaloPlaaza/OCULAR-Net`) are those of the published OCULAR paper (trained on in-distribution public data only), so running `baselines/setup_baselines.sh` will not reproduce the OCULAR-Net row exactly.

## Citation

If you use this code or the annotations, please cite this repository (see `CITATION.cff`; GitHub shows a "Cite this repository"
button) **and** the i-ROP dataset above, whose images the annotations refer to. The archived releases are on Zenodo: [doi:10.5281/zenodo.24843599](https://doi.org/10.5281/zenodo.24843599) (all versions; `v1.0`: [10.5281/zenodo.24843600](https://doi.org/10.5281/zenodo.24843600)).

<!-- TODO(authors): replace by the paper / preprint when available -->

## License

- Code: [MIT](LICENSE).
- Annotations (`irop_annotations/`): [CC BY 4.0](LICENSE-annotations), the licence of the i-ROP dataset they were drawn on. Please credit both this repository and the i-ROP dataset.
- The baselines are not redistributed and keep their own licences (AutoMorph: Apache-2.0; RetSAM: PolyForm Noncommercial 1.0.0).
