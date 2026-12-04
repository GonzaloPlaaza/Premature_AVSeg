"""Model factory. The paper's architecture is a U-Net with a RepVGG-B3 encoder ("base_unet_repvgg_b3"), 4 output classes
(background, artery, vein, crossing)."""
import segmentation_models_pytorch as smp
import torch

# scale -> (encoder depth, decoder channels)
UNET_SCALES = {
    "tiny": (2, (64, 32)),
    "small": (3, (128, 64, 32)),
    "base": (4, (256, 128, 64, 32)),
    "large": (5, (256, 128, 64, 32, 16)),
}


def get_model(name: str = "base_unet_repvgg_b3", num_classes: int = 4, in_channels: int = 3, pretrained: str | None = "imagenet"):
    """name = '<scale>_unet_<encoder>', e.g. 'base_unet_repvgg_b3', 'base_unet_repvgg_a0', 'small_unet_resnet34'.
    pretrained: encoder initialisation ('imagenet' or None)."""
    parts = name.split("_")
    if len(parts) < 3 or parts[1] != "unet" or parts[0] not in UNET_SCALES:
        raise ValueError(f"model name must be '<{'|'.join(UNET_SCALES)}>_unet_<encoder>', got '{name}'")
    depth, dec = UNET_SCALES[parts[0]]
    enc = "_".join(parts[2:])
    if enc.startswith("repvgg"):
        enc = "tu-" + enc  # timm encoder
    return smp.Unet(encoder_name=enc, encoder_weights=pretrained, in_channels=in_channels, classes=num_classes,
                    encoder_depth=depth, decoder_channels=dec)


def load_checkpoint(model: torch.nn.Module, path, map_location="cpu") -> torch.nn.Module:
    """Load a checkpoint saved by train.py (dict with 'model_state_dict') or a plain state dict."""
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
    return model
