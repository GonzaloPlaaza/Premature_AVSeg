"""Segment arteries and veins with trained weights. Writes one PNG per image:
    <out>/labels/<name>.png    label map (0 bg, 1 artery, 2 vein, 3 crossing), native resolution; used by evaluate.py
    <out>/overlay/<name>.png   RGB colour code (red artery, blue vein, green crossing), with --save_rgb

Inputs (one of):
    --input_dir DIR          every image in DIR
    --csv FILE               columns name,image[,annotation]   (relative paths are relative to the CSV)
    --dataset irop           the 100 i-ROP images (data/irop, see README)
    --oof EXPERIMENT_DIR     out-of-fold i-ROP predictions: images of fold k are segmented by the model trained with fold k held out

Examples:
    # ensemble of the five fold models (softmax averaged over models and 4 flips)
    python inference.py --weights experiments/native_e200/fold_*/checkpoints/best_model.pth --input_dir my_images --out predictions/ours
    # out-of-fold predictions on i-ROP (last-epoch weights: no model selection on the held-out fold)
    python inference.py --oof experiments/native_e200 --checkpoint last_model.pth --out predictions/ours_oof
    # OCULAR-Net baseline (see README): single public model, 1024x1024 input
    python inference.py --weights external/weights/OCULAR-Net.pth --geometry resize:1024 --dataset irop --out predictions/ocularnet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from premature_av.data import csv_records, encode_label, irop_records, load_image
from premature_av.predict import load_models, predict_label

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", nargs="+", help="checkpoint(s); several checkpoints are ensembled")
    p.add_argument("--oof", default=None, help="experiment folder with fold_1..fold_5 (i-ROP out-of-fold predictions)")
    p.add_argument("--checkpoint", default="best_model.pth", help="checkpoint file name used with --oof")
    p.add_argument("--input_dir", default=None)
    p.add_argument("--csv", default=None)
    p.add_argument("--dataset", choices=["irop"], default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="base_unet_repvgg_b3")
    p.add_argument("--geometry", default="native", help="native | resize:<N>   (the paper uses native for 640x480 RetCam images)")
    p.add_argument("--images_dir", default="data/irop", help="--oof only")
    p.add_argument("--annotations_dir", default="irop_annotations", help="--oof only")
    p.add_argument("--splits", default="splits/irop_5fold.csv", help="--oof only")
    p.add_argument("--amp", action="store_true", help="fp16 inference")
    p.add_argument("--save_rgb", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def run(models, recs, a, device, out):
    (out / "labels").mkdir(parents=True, exist_ok=True)
    if a.save_rgb:
        (out / "overlay").mkdir(exist_ok=True)
    n = 0
    for r in recs:
        dst = out / "labels" / f"{r['name']}.png"
        if dst.exists() and not a.overwrite:
            continue
        lab = predict_label(models, load_image(r["image"]), a.geometry, device, a.amp)
        Image.fromarray(lab, "L").save(dst)
        if a.save_rgb:
            Image.fromarray(encode_label(lab)).save(out / "overlay" / f"{r['name']}.png")
        n += 1
    print(f"{n} new / {len(recs)} images -> {out}", flush=True)


def main():
    a = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    if a.oof:
        for k in range(1, 6):
            w = Path(a.oof) / f"fold_{k}" / "checkpoints" / a.checkpoint
            recs = irop_records(a.splits, a.images_dir, a.annotations_dir, k, "val")
            print(f"fold {k}: {w}", flush=True)
            run(load_models([str(w)], a.model, device), recs, a, device, out)
        return
    assert a.weights, "give --weights (or --oof)"
    if a.csv:
        recs = csv_records(a.csv)
    elif a.dataset == "irop":
        recs = irop_records(a.splits, a.images_dir, a.annotations_dir)
    else:
        assert a.input_dir, "give --input_dir, --csv, --dataset irop or --oof"
        recs = [dict(name=p.stem, image=str(p)) for p in sorted(Path(a.input_dir).iterdir()) if p.suffix.lower() in EXTS]
    run(load_models(a.weights, a.model, device), recs, a, device, out)


if __name__ == "__main__":
    main()
