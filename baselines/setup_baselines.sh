#!/usr/bin/env bash
# Fetch the code and public weights of the external baselines into external/ (nothing from them is redistributed in this repo).
#   AutoMorph  https://github.com/rmaphoh/AutoMorph  (Apache-2.0; the A/V weights are tracked in its repository)
#   RetSAM     https://github.com/Wzhjerry/RetSAM    (PolyForm Noncommercial 1.0.0) + checkpoint JerryWzh/RetSAM_public on Hugging Face
#   OCULAR-Net https://github.com/GonzaloPlaaza/OCULAR  weights: see below
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external/weights

[ -d external/AutoMorph ] || git clone --depth 1 https://github.com/rmaphoh/AutoMorph.git external/AutoMorph
[ -d external/AutoMorph/M2_Artery_vein/ALL-AV ] || { echo "AutoMorph A/V weights missing"; exit 1; }

[ -d external/RetSAM ] || git clone --depth 1 https://github.com/Wzhjerry/RetSAM.git external/RetSAM
python - <<'PY'
from huggingface_hub import hf_hub_download
p = hf_hub_download("JerryWzh/RetSAM_public", "retsam_v1_for_public.ckpt")
print("RetSAM checkpoint:", p)
PY

# OCULAR-Net (single model, base_unet_repvgg_b3, 4 classes). Released by the OCULAR repository on Hugging Face.
if [ ! -f external/weights/OCULAR-Net.pth ]; then
  curl -fL -o external/weights/OCULAR-Net.pth \
    https://huggingface.co/GonzaloPlaaza/OCULAR-Net/resolve/main/OCULAR-Net.pth \
    || { rm -f external/weights/OCULAR-Net.pth; echo "Could not download OCULAR-Net.pth automatically: get it from the OCULAR repository README and place it in external/weights/"; }
fi
echo "baselines ready in external/"
