"""Train the A/V segmentation network on i-ROP (or on any set of images + colour-coded annotations).

5-fold cross-validation on i-ROP (patient-grouped folds of splits/irop_5fold.csv), one fold per call:
    python train.py --fold 1 --out experiments/native_e200
    ...
    python train.py --fold 5 --out experiments/native_e200
Train on all 100 images (no validation set, the last-epoch weights are saved):
    python train.py --fold all --out experiments/native_e200

Defaults reproduce the paper: U-Net/RepVGG-B3 (ImageNet encoder), CE + Dice, NAdam lr 1e-4 with cosine warm restarts every
`--vl_interval` epochs, batch 4, mixed precision, 200 epochs, native 640x480 input. The checkpoint with the best validation
macro Dice (every `--vl_interval` epochs) is saved as best_model.pth, the last epoch as last_model.pth.
Use `--geometry resize:512` for the 512x512-resize variant.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from premature_av.data import AVDataset, csv_records, irop_records
from premature_av.engine import train_one_epoch, validate
from premature_av.losses import CEDiceLoss
from premature_av.models import get_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fold", default="1", help="1..5 (cross-validation fold used for validation) or 'all'")
    p.add_argument("--out", required=True, help="experiment folder; weights go to <out>/fold_<k>/checkpoints/")
    p.add_argument("--images_dir", default="data/irop", help="folder with the downloaded i-ROP images (see README)")
    p.add_argument("--annotations_dir", default="irop_annotations")
    p.add_argument("--splits", default="splits/irop_5fold.csv")
    p.add_argument("--train_csv", default=None, help="custom training set instead of i-ROP (columns name,image,annotation)")
    p.add_argument("--val_csv", default=None, help="custom validation set (with --train_csv)")
    p.add_argument("--model", default="base_unet_repvgg_b3")
    p.add_argument("--pretrained", default="imagenet", help="encoder initialisation: imagenet | none")
    p.add_argument("--geometry", default="native", help="native | resize:<N>")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--vl_interval", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision")
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    a = parse_args()
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not a.no_amp) and device.type == "cuda"
    if a.train_csv:
        tr, vl = csv_records(a.train_csv), (csv_records(a.val_csv) if a.val_csv else [])
        tag = "custom"
    else:
        fold = None if a.fold == "all" else int(a.fold)
        tr = irop_records(a.splits, a.images_dir, a.annotations_dir, fold, "train")
        vl = irop_records(a.splits, a.images_dir, a.annotations_dir, fold, "val") if fold else []
        tag = f"fold_{a.fold}"
    ckpt_dir = Path(a.out) / tag / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (Path(a.out) / tag / "config.json").write_text(json.dumps(vars(a), indent=2))
    print(f"device={device} amp={amp} | train {len(tr)} images, val {len(vl)} images | {ckpt_dir}", flush=True)

    tr_loader = DataLoader(AVDataset(tr, a.geometry, train=True), batch_size=a.batch_size, shuffle=True,
                           num_workers=a.num_workers, drop_last=False)
    vl_loader = DataLoader(AVDataset(vl, a.geometry), batch_size=a.batch_size, num_workers=a.num_workers) if vl else None

    model = get_model(a.model, num_classes=4, pretrained=None if a.pretrained == "none" else a.pretrained).to(device)
    loss_fn = CEDiceLoss()
    opt = torch.optim.NAdam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=a.vl_interval * len(tr_loader), eta_min=0)
    scaler = torch.amp.GradScaler("cuda") if amp else None

    best, best_ep, log, t0 = 0.0, 0, [], time.time()
    for ep in range(1, a.epochs + 1):
        tr_loss = train_one_epoch(model, tr_loader, loss_fn, opt, sched, device, scaler)
        if vl_loader is not None and ep % a.vl_interval == 0:
            vl_loss, pc, macro = validate(model, vl_loader, loss_fn, device, amp)
            row = dict(epoch=ep, train_loss=tr_loss, val_loss=vl_loss, val_dice=macro, dice_artery=pc[0], dice_vein=pc[1], dice_crossing=pc[2])
            log.append(row)
            print(f"ep {ep:03d} train {tr_loss:.4f} val {vl_loss:.4f} | Dice {macro:.2f} (A {pc[0]:.1f} V {pc[1]:.1f} X {pc[2]:.1f})", flush=True)
            if macro > best:
                best, best_ep = macro, ep
                torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "best_metric": macro}, ckpt_dir / "best_model.pth")
        elif ep % a.vl_interval == 0:
            print(f"ep {ep:03d} train {tr_loss:.4f}", flush=True)
    torch.save(model.state_dict(), ckpt_dir / "last_model.pth")
    if log:
        import pandas as pd
        pd.DataFrame(log).to_csv(Path(a.out) / tag / "val_log.csv", index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min | best val Dice {best:.2f} at epoch {best_ep}", flush=True)


if __name__ == "__main__":
    main()
