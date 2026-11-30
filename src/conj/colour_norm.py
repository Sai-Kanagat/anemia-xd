"""Colour-constancy / normalisation arms (no colour checker available in any dataset)."""
import numpy as np
import cv2


def grey_world(rgb, mask=None):
    px = rgb.reshape(-1, 3).astype(float) if mask is None else rgb[mask].astype(float)
    g = px.mean(0); s = g.mean() / (g + 1e-6)
    return np.clip(rgb.astype(float) * s, 0, 255).astype(np.uint8)


def shades_of_grey(rgb, p=6, mask=None):
    px = rgb.reshape(-1, 3).astype(float) if mask is None else rgb[mask].astype(float)
    e = np.power(np.mean(np.power(px, p), 0), 1 / p); s = e.mean() / (e + 1e-6)
    return np.clip(rgb.astype(float) * s, 0, 255).astype(np.uint8)


def reinhard(rgb, ref_mean, ref_std, mask=None):
    """Match Lab mean/std of the ROI to a reference computed on SOURCE-domain ROIs only."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
    sel = lab.reshape(-1, 3) if mask is None else lab[mask]
    mu, sd = sel.mean(0), sel.std(0) + 1e-6
    lab = (lab - mu) / sd * np.asarray(ref_std) + np.asarray(ref_mean)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
