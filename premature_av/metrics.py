"""Segmentation metrics. Class masks follow one rule everywhere: artery = {artery, crossing}, vein = {vein, crossing},
vessel = any of the three; crossing pixels therefore count as both artery and vein."""
import numpy as np
from skimage.morphology import skeletonize

from .data import IGNORE_INDEX

EVAL_CLASSES = {"artery": (1, 3), "vein": (2, 3), "vessel": (1, 2, 3)}


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    s = gt.sum() + pred.sum()
    return float("nan") if s == 0 else float(2.0 * (gt & pred).sum() / s)


def cldice(gt: np.ndarray, pred: np.ndarray) -> float:
    """Centreline Dice (Shit et al., 2021) of two binary masks."""
    sg, sp = skeletonize(gt > 0), skeletonize(pred > 0)
    den = sg.sum() + sp.sum()
    return float("nan") if den == 0 else float(((sg & (pred > 0)).sum() + (sp & (gt > 0)).sum()) / den)


def av_scores(gt_label: np.ndarray, pred_label: np.ndarray) -> dict:
    """Dice and clDice for artery / vein / vessel of one image. Uncertain pixels (255 in gt) are removed from both masks.
    NaN when the class is absent from the ground truth."""
    unc = gt_label == IGNORE_INDEX
    out = {}
    for name, ids in EVAL_CLASSES.items():
        g = np.isin(gt_label, ids) & ~unc
        p = np.isin(pred_label, ids) & ~unc
        out[f"dice_{name}"] = dice(g, p) if g.any() else float("nan")
        out[f"cldice_{name}"] = cldice(g, p) if g.any() else float("nan")
    return out


def per_class_dice(gt: np.ndarray, pred: np.ndarray, n_classes: int = 4) -> list:
    """Per-class Dice (%) over the foreground classes of one image, used for model selection during training.
    Pixels with gt == IGNORE_INDEX are excluded; a class absent from both gt and prediction is NaN."""
    valid = gt != IGNORE_INDEX
    gt, pred = gt[valid], pred[valid]
    res = []
    for c in range(1, n_classes):
        g, p = gt == c, pred == c
        res.append(100.0 * dice(g, p) if (g.any() or p.any()) else float("nan"))
    return res
