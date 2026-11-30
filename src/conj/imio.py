"""Robust image reading. Some Eyes-defy mask PNGs have an iCCP chunk with a bad CRC: Pillow refuses them,
OpenCV decodes them (ignoring the profile). No ICC profiles are applied anywhere in this pipeline."""
import numpy as np
from PIL import Image


def read_rgb(path):
    """Return HxWx3 uint8 RGB array."""
    try:
        im = Image.open(path); im.load()
        return np.asarray(im.convert("RGB"))
    except Exception:
        import cv2
        a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if a is None:
            raise IOError(f"unreadable image: {path}")
        if a.dtype == np.uint16: a = (a // 257).astype(np.uint8)
        if a.ndim == 2: a = np.stack([a] * 3, -1)
        if a.shape[-1] == 4: a = a[..., :3]
        return np.ascontiguousarray(a[..., ::-1])


def read_pil(path):
    return Image.fromarray(read_rgb(path))


def read_cutout(path, white_thr=250):
    """Read an Eyes-defy hand-segmented cut-out. Returns (rgb uint8, fg bool).
    Foreground = alpha > 0 when the alpha channel has transparent pixels; otherwise = not near-white."""
    import cv2
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise IOError(path)
    if a.dtype == np.uint16:
        a = (a // 257).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    rgb = np.ascontiguousarray(a[..., :3][..., ::-1])
    if a.shape[-1] == 4 and (a[..., 3] < 255).any():
        fg = a[..., 3] > 0
    else:
        fg = rgb.min(-1) < white_thr
    return rgb, fg


def mask_shape_stats(fg):
    ys, xs = np.where(fg)
    if len(ys) == 0:
        return dict(fg_px=0, bbox_fill=np.nan, bbox_aspect=np.nan)
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    return dict(fg_px=int(fg.sum()), bbox_fill=float(fg.sum() / (h * w)), bbox_aspect=float(w / h))


def roi_crop(path, bg=(0, 0, 0), pad=4):
    """Tight bounding-box crop of the cut-out foreground with background pixels set to `bg`. Returns PIL image."""
    rgb, fg = read_cutout(path)
    ys, xs = np.where(fg)
    if len(ys) == 0:
        raise ValueError(f"empty mask: {path}")
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, fg.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, fg.shape[1])
    out = rgb[y0:y1, x0:x1].copy(); out[~fg[y0:y1, x0:x1]] = bg
    return Image.fromarray(out)
