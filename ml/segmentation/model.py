"""Multi-modality / 2.5D U-Net (MONAI) sized for a 4 GB GPU."""
from __future__ import annotations

DEFAULT_CONFIG = {
    "spatial_dims": 2, "in_channels": 4, "out_channels": 1,
    "channels": [32, 64, 128, 256, 512], "strides": [2, 2, 2, 2],
    "num_res_units": 2, "norm": "instance",
}


def build_unet(config: dict | None = None):
    from monai.networks.nets import UNet

    cfg = dict(DEFAULT_CONFIG, **(config or {}))
    cfg["channels"], cfg["strides"] = tuple(cfg["channels"]), tuple(cfg["strides"])
    return UNet(**cfg)
