"""Training and validation loops."""
from __future__ import annotations

import numpy as np
import torch

from .metrics import per_class_dice


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, device, scaler=None):
    model.train()
    total, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
            loss = loss_fn(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()
        total += loss.item() * x.shape[0]
        n += x.shape[0]
    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, loss_fn, device, amp=False):
    """Returns (mean loss, per-class Dice % [artery, vein, crossing], macro Dice %). Dice is computed per image and averaged."""
    model.eval()
    total, n, dscs = 0.0, 0, []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            lg = model(x)
            loss = loss_fn(lg, y)
        total += loss.item() * x.shape[0]
        n += x.shape[0]
        for gt, pr in zip(y.cpu().numpy(), lg.argmax(1).cpu().numpy()):
            dscs.append(per_class_dice(gt, pr))
    per_class = np.nanmean(np.array(dscs, float), axis=0)
    return total / max(n, 1), per_class, float(np.nanmean(per_class))
