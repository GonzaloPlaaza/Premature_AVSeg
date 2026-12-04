"""Inference: ensemble of checkpoints x flip test-time augmentation, returning label maps at the native image resolution."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import IMAGENET_MEAN, IMAGENET_STD, parse_geometry
from .models import get_model, load_checkpoint

FLIPS = [[], [-1], [-2], [-1, -2]]  # none, horizontal, vertical, both
_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def load_models(weights: list[str], arch: str = "base_unet_repvgg_b3", device="cuda") -> list[torch.nn.Module]:
    models = []
    for w in weights:
        m = get_model(arch, num_classes=4, pretrained=None)
        models.append(load_checkpoint(m, w).to(device).eval())
    return models


@torch.no_grad()
def predict_probabilities(models, img: np.ndarray, geometry: str = "native", device="cuda", amp: bool = False,
                          flips=FLIPS) -> torch.Tensor:
    """img: RGB uint8 (H, W, 3). Returns the softmax probabilities (4, H, W), averaged over models and flips.

    geometry 'native': the image is fed at its own resolution, zero-padded (black) up to a multiple of 32 and cropped back.
    geometry 'resize:N': the image is area-resized to N x N and the probabilities are bilinearly resized back."""
    size = parse_geometry(geometry)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None].float() / 255.0
    H, W = x.shape[-2:]
    top = left = 0
    if size is not None:
        x = F.interpolate(x, size=size, mode="area")
    x = (x - _MEAN) / _STD
    if size is None:  # pad with normalised black, as in training
        ph, pw = (-H) % 32, (-W) % 32
        top, left = ph // 2, pw // 2
        canvas = (-(_MEAN / _STD)).expand(1, 3, H + ph, W + pw).clone()
        canvas[:, :, top:top + H, left:left + W] = x
        x = canvas
    x = x.to(device)
    acc = 0
    for m in models:
        for fl in flips:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and torch.device(device).type == "cuda"):
                lg = m(x.flip(dims=fl) if fl else x)
            lg = lg.float()
            acc = acc + torch.softmax(lg.flip(dims=fl) if fl else lg, 1)
    p = acc / (len(models) * len(flips))
    if size is not None:
        p = F.interpolate(p, size=(H, W), mode="bilinear", align_corners=False)
    else:
        p = p[:, :, top:top + H, left:left + W]
    return p[0]


def predict_label(models, img, geometry="native", device="cuda", amp=False) -> np.ndarray:
    """Label map (H, W) uint8: 0 background, 1 artery, 2 vein, 3 crossing."""
    return predict_probabilities(models, img, geometry, device, amp).argmax(0).cpu().numpy().astype(np.uint8)
