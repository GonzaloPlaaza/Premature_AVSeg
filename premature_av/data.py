"""Data loading: annotation colour code, datasets and augmentations.

Annotation PNGs are RGB images with the colour code
    red   (255,   0,   0) artery
    blue  (  0,   0, 255) vein
    green (  0, 255,   0) crossing (artery over vein)
    white (255, 255, 255) uncertain vessel (optional, ignored in training and evaluation)
    black (  0,   0,   0) background
They are decoded to label maps with 0 background, 1 artery, 2 vein, 3 crossing and 255 ignore.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = 255
CLASS_NAMES = {0: "background", 1: "artery", 2: "vein", 3: "crossing"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path) -> np.ndarray:
    """RGB uint8 array (H, W, 3)."""
    return np.asarray(Image.open(path).convert("RGB"))


def decode_annotation(rgb: np.ndarray) -> np.ndarray:
    """RGB colour-coded annotation -> uint8 label map (0 bg, 1 artery, 2 vein, 3 crossing, 255 uncertain)."""
    rgb = np.asarray(rgb)[..., :3]
    lab = np.zeros(rgb.shape[:2], np.uint8)
    lab[(rgb == (255, 0, 0)).all(-1)] = 1
    lab[(rgb == (0, 0, 255)).all(-1)] = 2
    lab[(rgb == (0, 255, 0)).all(-1)] = 3
    lab[(rgb == (255, 255, 255)).all(-1)] = IGNORE_INDEX
    return lab


def encode_label(lab: np.ndarray) -> np.ndarray:
    """Label map (0..3, 255) -> RGB colour code."""
    rgb = np.zeros(lab.shape + (3,), np.uint8)
    rgb[lab == 1] = (255, 0, 0)
    rgb[lab == 2] = (0, 0, 255)
    rgb[lab == 3] = (0, 255, 0)
    rgb[lab == IGNORE_INDEX] = (255, 255, 255)
    return rgb


def load_label(path) -> np.ndarray:
    return decode_annotation(load_image(path))


# --------------------------------------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------------------------------------
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def find_images(images_dir) -> dict[str, Path]:
    """{file stem: path} of every image under images_dir (any format; the i-ROP images are JPG / BMP / TIF)."""
    return {p.stem: p for p in sorted(Path(images_dir).rglob("*")) if p.suffix.lower() in IMAGE_EXTS}


def irop_records(split_csv, images_dir, annotations_dir, fold=None, subset="train") -> list[dict]:
    """Records of the i-ROP set; images and annotations share the original i-ROP file name (stem).
    fold=k, subset='train' -> the 80 images outside fold k; subset='val' -> the 20 in fold k; fold=None -> all 100 images."""
    df = pd.read_csv(split_csv)
    if fold is not None:
        df = df[df.fold != fold] if subset == "train" else df[df.fold == fold]
    imgs = find_images(images_dir)
    missing = [n for n in df.name if n not in imgs]
    if missing:
        raise FileNotFoundError(f"{len(missing)} i-ROP images not found in '{images_dir}' (e.g. '{missing[0]}'). "
                                "Download the dataset first, see README ('Data').")
    return [dict(name=r.name, image=str(imgs[r.name]), annotation=str(Path(annotations_dir) / f"{r.name}.png"),
                 group=str(r.patient_id)) for r in df.itertuples()]


def csv_records(csv_path) -> list[dict]:
    """Records of a custom set. CSV columns: name, image, [annotation], [group]. Relative paths are relative to the CSV."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    resolve = lambda p: str(p if os.path.isabs(p) else (csv_path.parent / p))
    recs = []
    for r in df.to_dict("records"):
        rec = dict(name=str(r["name"]), image=resolve(r["image"]))
        if isinstance(r.get("annotation"), str):
            rec["annotation"] = resolve(r["annotation"])
        if "group" in r and not pd.isna(r["group"]):
            rec["group"] = str(r["group"])
        recs.append(rec)
    return recs


# --------------------------------------------------------------------------------------------------------------------
# Geometry (shared by training, validation and inference)
# --------------------------------------------------------------------------------------------------------------------
def parse_geometry(g: str):
    """'native' -> (None);  'resize:512' -> (512, 512);  'resize:480x640' -> (480, 640)."""
    if g == "native":
        return None
    if g.startswith("resize:"):
        s = g.split(":")[1].lower().split("x")
        return (int(s[0]), int(s[-1]))
    raise ValueError(f"unknown geometry '{g}' (use 'native' or 'resize:<N>' / 'resize:<H>x<W>')")


def normalise(x: torch.Tensor) -> torch.Tensor:
    m = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(-1, 1, 1)
    s = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(-1, 1, 1)
    return (x - m) / s


# --------------------------------------------------------------------------------------------------------------------
# Augmentation (MONAI), identical recipe to the experiments of the paper
# --------------------------------------------------------------------------------------------------------------------
def build_train_augmentation(h: int, w: int, prob: float = 0.5):
    import monai.transforms as t

    keys = ("image", "label")
    return t.Compose([
        t.RandAffined(keys=keys, prob=prob, rotate_range=(math.pi / 6, math.pi / 6), scale_range=(0.2, 0.05),
                      translate_range=(int(0.05 * h), int(0.05 * w)), mode=["bilinear", "nearest"], padding_mode="zeros"),
        t.RandLambdad(keys=("image",), prob=prob, func=lambda x: t.TorchVision(
            name="ColorJitter", brightness=(0.75, 1.5), contrast=(0.75, 1.5), saturation=(0.75, 1.5), hue=0.025)(x)),
        t.RandAdjustContrastd(keys=("image",), prob=prob, gamma=(0.75, 1.5)),
        t.RandBiasFieldd(keys=("image",), prob=prob / 5, coeff_range=(-0.25, 0.25)),
        t.RandGaussianSmoothd(keys=("image",), prob=prob / 5, sigma_x=(0.01, 0.5), sigma_y=(0.01, 0.5)),
        t.RandGaussianNoised(keys=("image",), prob=prob / 5, mean=0.0, std=0.01),
    ])


class AVDataset(Dataset):
    """Colour-fundus image + A/V label map.

    geometry: 'native' keeps the image resolution, 'resize:N' area-resizes the image (nearest for the labels) to N x N.
    train=True applies the augmentation of the paper.
    """

    def __init__(self, records: list[dict], geometry: str = "native", train: bool = False, with_labels: bool = True):
        self.records, self.size, self.train, self.with_labels = records, parse_geometry(geometry), train, with_labels
        self._aug = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = torch.from_numpy(load_image(r["image"]).copy()).permute(2, 0, 1).float() / 255.0
        lab = torch.from_numpy(load_label(r["annotation"]).astype(np.float32))[None] if self.with_labels else torch.zeros(1, *img.shape[1:])
        if self.size is not None:
            img = F.interpolate(img[None], size=self.size, mode="area")[0]
            lab = F.interpolate(lab[None], size=self.size, mode="nearest")[0]
        if self.train:
            if self._aug is None:
                self._aug = build_train_augmentation(*img.shape[1:])
            d = self._aug({"image": img, "label": lab})
            img, lab = d["image"], d["label"]
        img = normalise(img.clamp(0.0, 1.0))
        return img.float(), lab[0].round().long(), r["name"]
