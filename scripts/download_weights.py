"""Download the released weights (5-fold ensemble trained on i-ROP) from Hugging Face into weights/ensemble_200e/.

    python scripts/download_weights.py
    python inference.py --weights weights/ensemble_200e/fold_*.pth --input_dir my_images --out predictions/ours

The Hugging Face revision (commit hash) is pinned so that the files are exactly those used for the results reported in the README.
"""
import argparse
from pathlib import Path

REPO = "GonzaloPlaaza/Premature_AVSeg"
REVISION = "a95f98aa763f94452da95c6e01b8ad884cd5330a"  # commit hash of the Hugging Face upload, see README ("Released weights")
FILES = [f"ensemble_200e/fold_{k}.pth" for k in range(1, 6)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="weights")
    a = ap.parse_args()
    if REVISION.startswith("TODO"):
        raise SystemExit("REVISION is not pinned yet in scripts/download_weights.py")
    from huggingface_hub import hf_hub_download
    for f in FILES:
        print(hf_hub_download(REPO, f, revision=REVISION, local_dir=a.out))


if __name__ == "__main__":
    main()
