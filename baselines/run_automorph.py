"""AutoMorph (Zhou et al., 2022) artery/vein segmentation: ensemble of the 8 released ALL-AV models
(Generator_main + branch_A + branch_V, `CP_best_F1_*` weights), reproducing M2_Artery_vein/test_outside.py:
image centred on a black square canvas -> resize 720x720 -> AutoMorph per-image normalisation (verbatim) -> softmax averaged
over the 8 models -> argmax -> remove objects < 30 px from artery and vein -> back to the native canvas.
No quality filtering (AutoMorph's M1 module) is applied: every image is segmented.
Class 3 (overlap of artery and vein, green in AutoMorph) is treated as crossing.

    bash baselines/setup_baselines.sh        # clones AutoMorph (weights are part of its repository)
    python baselines/run_automorph.py --dataset irop --out predictions/automorph
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.morphology import remove_small_objects

from _common import ROOT, base_parser, exists, get_records, load_image, save_label

SEEDS = [28, 30, 32, 34, 36, 38, 40, 42]
SIZE = (720, 720)


def load_models(am_dir: Path, dev):
    from scripts.model import Generator_branch, Generator_main  # AutoMorph's own model definitions
    models = []
    for s in SEEDS:
        d = am_dir / f"ALL-AV/20210724_ALL-AV_randomseed_{s}/Discriminator_unet"
        g = Generator_main(input_channels=3, n_filters=32, n_classes=4, bilinear=False)
        ga = Generator_branch(input_channels=3, n_filters=32, n_classes=4, bilinear=False)
        gv = Generator_branch(input_channels=3, n_filters=32, n_classes=4, bilinear=False)
        for net, f in ((g, "CP_best_F1_all.pth"), (ga, "CP_best_F1_A.pth"), (gv, "CP_best_F1_V.pth")):
            net.load_state_dict(torch.load(d / f, map_location=dev))
            net.eval().to(dev)
        models.append((g, ga, gv))
    return models


def preprocess(sq):
    a = np.array(Image.fromarray(sq).resize(SIZE)).astype(np.float64)
    mean, std = np.mean(a[a[..., 0] > 0.0], axis=0), np.std(a[a[..., 0] > 0.0], axis=0)
    a = (a - 1.0 * mean) / 1.0 * std  # verbatim from AutoMorph dataset.py
    return torch.from_numpy(a.transpose(2, 0, 1)[None]).float()


@torch.no_grad()
def predict(models, img, dev):
    H, W = img.shape[:2]
    S = max(H, W)
    t0, l0 = (S - H) // 2, (S - W) // 2
    sq = np.zeros((S, S, 3), np.uint8)
    sq[t0:t0 + H, l0:l0 + W] = img
    x, acc = preprocess(sq).to(dev), 0
    for g, ga, gv in models:
        _, fa = ga(x)
        _, fv = gv(x)
        lg, _, _, _ = g(x, fa.detach(), fv.detach())
        acc = acc + F.softmax(lg, 1)
    lab = (acc / len(models))[0].argmax(0).cpu().numpy().astype(np.uint8)
    for c in (1, 2):
        keep = remove_small_objects(lab == c, 30, connectivity=2)
        lab[(lab == c) & ~keep] = 0
    lab = cv2.resize(lab, (S, S), interpolation=cv2.INTER_NEAREST)
    return lab[t0:t0 + H, l0:l0 + W]


def main():
    a = base_parser(__doc__.split("\n")[0]).parse_args()
    repo = Path(a.repo or ROOT / "external/AutoMorph")
    am_dir = repo / "M2_Artery_vein"
    assert (am_dir / "ALL-AV").is_dir(), f"{am_dir}/ALL-AV not found: run baselines/setup_baselines.sh"
    sys.path.insert(0, str(am_dir))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, recs, n = load_models(am_dir, dev), get_records(a), 0
    for r in recs:
        if exists(a.out, r["name"]):
            continue
        save_label(predict(models, load_image(r["image"]), dev), a.out, r["name"])
        n += 1
    print(f"done automorph: {n} new / {len(recs)} -> {a.out}/labels")


if __name__ == "__main__":
    main()
