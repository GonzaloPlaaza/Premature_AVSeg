import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IGNORE_INDEX


class DiceLoss(nn.Module):
    """Soft Dice over the batch, foreground classes only; pixels labelled IGNORE_INDEX are excluded."""

    def __init__(self, smooth=1.0, eps=1e-6, ignore_index=IGNORE_INDEX):
        super().__init__()
        self.smooth, self.eps, self.ignore_index = float(smooth), float(eps), int(ignore_index)

    def forward(self, logits, target):
        c = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        valid = target != self.ignore_index
        safe = target.clone()
        safe[~valid] = 0
        onehot = F.one_hot(safe, num_classes=c).permute(0, 3, 1, 2).float()
        v = valid.unsqueeze(1).float()
        probs, onehot = probs * v, onehot * v
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth + self.eps)
        return (1.0 - dice[1:]).mean()


class CEDiceLoss(nn.Module):
    """alpha_ce * CrossEntropy + alpha_dice * Dice (the loss used in the paper, both weights 1)."""

    def __init__(self, alpha_ce=1.0, alpha_dice=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        self.dice = DiceLoss()
        self.a, self.b = alpha_ce, alpha_dice

    def forward(self, logits, target):
        loss = self.a * self.ce(logits, target)
        if self.b:
            loss = loss + self.b * self.dice(logits, target)
        return loss
