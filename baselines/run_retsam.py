"""RetSAM (Wang et al., "A General Model for Retinal Segmentation and Quantification") artery/vein segmentation with the public
checkpoint `retsam_v1_for_public.ckpt` (Hugging Face: JerryWzh/RetSAM_public), official pipeline: black-edge crop -> 640x640 ->
RetSAM normalisation -> model -> official noise filter / probability gate -> artery_vein head (per-channel sigmoid, rounded;
artery & vein overlap = 3 = crossing) -> pasted back on the native canvas.

    bash baselines/setup_baselines.sh        # clones RetSAM and downloads the checkpoint
    python baselines/run_retsam.py --dataset irop --out predictions/retsam

Note: RetSAM is released under PolyForm Noncommercial 1.0.0; it is not redistributed here. The public checkpoint is trained on public
data only and differs from the model of the paper. Its dependencies (see external/RetSAM/requirements.txt) may conflict with this
repository's: use a separate environment if needed.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from _common import ROOT, base_parser, exists, get_records, save_label


def to_label(av_logits, d):
    b = torch.round(torch.sigmoid(av_logits.squeeze(0))).cpu().numpy().astype(np.uint8)  # (2, 640, 640)
    lab = np.zeros(b.shape[1:], np.uint8)
    lab[b[0] == 1] = 1
    lab[b[1] == 1] = 2
    lab[(b[0] == 1) & (b[1] == 1)] = 3
    W, H = d["original_shape"]
    c = d["crop_coords"]
    canvas = np.zeros((H, W), np.uint8)
    xmin, xmax, ymin, ymax = int(c["xmin"]), int(c["xmax"]), int(c["ymin"]), int(c["ymax"])
    canvas[ymin:ymax, xmin:xmax] = cv2.resize(lab, (xmax - xmin, ymax - ymin), interpolation=cv2.INTER_NEAREST)
    return canvas


def main():
    ap = base_parser(__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=None, help="retsam_v1_for_public.ckpt (default: downloaded from Hugging Face)")
    a = ap.parse_args()
    repo = Path(a.repo or ROOT / "external/RetSAM")
    assert (repo / "inference_modules").is_dir(), f"{repo} not found: run baselines/setup_baselines.sh"
    sys.path.insert(0, str(repo))
    from inference_modules.config import InferenceConfig
    from inference_modules.image_processor import ImageProcessor
    from inference_modules.model_loader import ModelLoader
    from inference_modules.predictor import Predictor

    ckpt = a.ckpt
    if ckpt is None:
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download("JerryWzh/RetSAM_public", "retsam_v1_for_public.ckpt")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ModelLoader(dev).load(ckpt, multitask=True, output_channels=(2, 3, 2, 4, 5), has_coordinate_head=True, num_coordinates=2)
    model.eval().to(dev)
    proc, pred, tasks = ImageProcessor(), Predictor(dev, enable_noise_filter=True), InferenceConfig().task_names
    assert tasks[0] == "artery_vein", tasks
    recs, n = get_records(a), 0
    for r in recs:
        if exists(a.out, r["name"]):
            continue
        d = proc.load_and_preprocess(r["image"])
        out = pred.predict(model, d["tensor"], task_names=tasks)
        assert out[0].shape[1] == 2, out[0].shape
        save_label(to_label(out[0], d), a.out, r["name"])
        n += 1
    print(f"done retsam: {n} new / {len(recs)} -> {a.out}/labels")


if __name__ == "__main__":
    main()
