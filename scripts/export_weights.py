"""Strip training checkpoints (model + optimizer state) down to plain model state dicts for release, and write SHA-256 sums.

    python scripts/export_weights.py --experiment experiments/native_e200 --out hf_upload/native_e200 [--checkpoint best_model.pth]

Writes <out>/fold_<k>.pth (k = 1..5) and <out>/SHA256SUMS. The files load with premature_av.models.load_checkpoint / inference.py.
"""
import argparse
import hashlib
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, help="folder with fold_1..fold_5/checkpoints/")
    ap.add_argument("--checkpoint", default="best_model.pth")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sums = []
    for k in range(1, 6):
        src = Path(a.experiment) / f"fold_{k}" / "checkpoints" / a.checkpoint
        ck = torch.load(src, map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        dst = out / f"fold_{k}.pth"
        torch.save({k_: v.contiguous() for k_, v in sd.items()}, dst)
        chk = torch.load(dst, map_location="cpu")
        assert chk.keys() == sd.keys() and all(torch.equal(chk[n], sd[n]) for n in sd), f"mismatch in fold {k}"
        h = hashlib.sha256(dst.read_bytes()).hexdigest()
        sums.append(f"{h}  {dst.name}")
        print(f"fold {k}: {src.name} (epoch {ck.get('epoch', '?') if isinstance(ck, dict) else '?'}) -> {dst} {dst.stat().st_size / 1e6:.0f} MB", flush=True)
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
