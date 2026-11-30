"""Frozen foundation-model embeddings (timm). CPU-friendly batch extraction."""
import os
import numpy as np
import torch
import timm
from PIL import Image


def _find_weights_dir():
    """CONJ_WEIGHTS env var, else <repo root>/weights, else the parent of the repo root."""
    if os.environ.get("CONJ_WEIGHTS"):
        return os.environ["CONJ_WEIGHTS"]
    here = os.path.dirname(os.path.abspath(__file__))
    for up in (("..", ".."), ("..", "..", "..")):
        cand = os.path.normpath(os.path.join(here, *up, "weights"))
        if os.path.isdir(cand):
            return cand
    return os.path.normpath(os.path.join(here, "..", "..", "weights"))


WEIGHTS_DIR = _find_weights_dir()


def load_backbone(name="vit_small_patch14_dinov2.lvd142m", img_size=224):
    """Loads timm weights from WEIGHTS_DIR/<name>.safetensors if present (checksums in weights/SHA256SUMS),
    else from the Hugging Face hub."""
    local = os.path.join(WEIGHTS_DIR, name + ".safetensors")
    kw = dict(pretrained=True, num_classes=0)
    if os.path.exists(local):
        kw["pretrained_cfg_overlay"] = dict(file=local)
    if "dinov2" in name:
        kw["img_size"] = img_size
    m = timm.create_model(name, **kw).eval()
    cfg = timm.data.resolve_data_config({}, model=m)
    cfg["input_size"] = (3, img_size, img_size); cfg["crop_pct"] = 1.0
    tf = timm.data.create_transform(**cfg)
    return m, tf


@torch.no_grad()
def embed_paths(paths, model, tf, bs=32, loader=None):
    out = []
    for i in range(0, len(paths), bs):
        ims = [loader(p) if loader else Image.open(p).convert("RGB") for p in paths[i:i + bs]]
        x = torch.stack([tf(im) for im in ims])
        out.append(model(x).numpy())
    return np.concatenate(out)
