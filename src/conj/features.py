"""Hand-crafted colour features of conjunctiva foreground pixels (RGB, CIELAB, HSV)."""
import numpy as np
import cv2
from PIL import Image


def colour_features(path=None, arr=None, mask=None, white_thr=235):
    from .imio import read_rgb
    a = read_rgb(path) if arr is None else arr
    fg = (a.min(-1) < white_thr) if mask is None else mask.astype(bool)
    px = a[fg].reshape(-1, 1, 3).astype(np.uint8)
    lab = cv2.cvtColor(px, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    hsv = cv2.cvtColor(px, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
    # OpenCV hue is 0-179 and red wraps at 0/180; rotate so red sits mid-scale and linear stats are valid
    hsv[:, 0] = (hsv[:, 0] + 90.0) % 180.0
    rgb = px.reshape(-1, 3).astype(float)
    v = []
    for M in (rgb, lab, hsv):
        v += list(M.mean(0)) + list(M.std(0)) + list(np.percentile(M, [10, 50, 90], axis=0).ravel())
    r, g, b = rgb.T
    v += [np.mean(r / (r + g + b + 1e-6)), np.mean((r - g) / (r + g + 1e-6))]
    return np.array(v)


FEATURE_NAMES = [f"{sp}_{ch}_{st}" for sp, chs in (("rgb", "RGB"), ("lab", "Lab"), ("hsv", "HSV"))
                 for st in ("mean", "std") for ch in chs]  # partial names; percentiles appended below
