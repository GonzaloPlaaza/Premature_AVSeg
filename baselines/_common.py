"""Shared helpers of the baseline runners: image list in, label maps out (same layout as inference.py)."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from premature_av.data import csv_records, load_image  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def base_parser(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--dataset", choices=["irop"], default=None, help="the i-ROP images (downloaded to data/irop/)")
    ap.add_argument("--csv", default=None, help="custom set: columns name,image")
    ap.add_argument("--input_dir", default=None)
    ap.add_argument("--images_dir", default="data/irop", help="with --dataset irop")
    ap.add_argument("--out", required=True, help="output method folder, e.g. predictions/automorph (labels go to <out>/labels)")
    ap.add_argument("--repo", default=None, help="folder with the cloned baseline repository (default: external/<name>)")
    return ap


def get_records(a):
    if a.csv:
        return csv_records(a.csv)
    if a.input_dir:
        return [dict(name=p.stem, image=str(p)) for p in sorted(Path(a.input_dir).iterdir()) if p.suffix.lower() in EXTS]
    assert a.dataset == "irop", "give --dataset irop, --csv or --input_dir"
    from premature_av.data import irop_records
    return irop_records(ROOT / "splits/irop_5fold.csv", a.images_dir, ROOT / "irop_annotations")


def save_label(lab: np.ndarray, out, name):
    d = Path(out) / "labels"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{name}.png.tmp"
    Image.fromarray(lab.astype(np.uint8), "L").save(tmp, format="PNG")
    tmp.replace(d / f"{name}.png")


def exists(out, name):
    return (Path(out) / "labels" / f"{name}.png").exists()
