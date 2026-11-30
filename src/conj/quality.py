"""Per-image quality scores used for failure analysis and the on-device quality gate.
All scores are cheap (OpenCV only) so they can run on a phone."""
import numpy as np
import cv2


def quality_scores(rgb, roi_mask=None):
    """rgb: HxWx3 uint8. roi_mask: HxW bool (conjunctiva) or None (whole image)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    roi = np.ones(gray.shape, bool) if roi_mask is None else roi_mask.astype(bool)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
    px = rgb[roi].astype(float)
    out = dict(
        blur_laplacian_var=float(lap[roi].var()),
        glare_frac=float(np.mean(px.max(1) >= 250)) if len(px) else np.nan,
        dark_frac=float(np.mean(px.max(1) <= 20)) if len(px) else np.nan,
        mean_L=float(lab[..., 0][roi].mean() * 100 / 255),
        roi_area_frac=float(roi.mean()),
    )
    bg = ~roi if roi_mask is not None else np.ones(gray.shape, bool)
    m = rgb[bg].reshape(-1, 3).astype(float).mean(0) if bg.any() else np.full(3, np.nan)
    out["colour_cast"] = float(np.std(m / (m.mean() + 1e-6)))  # 0 = neutral grey-world
    return out


def ita_degrees(rgb, skin_mask):
    """Individual Typology Angle of skin pixels: arctan((L*-50)/b*) in degrees. Higher = lighter."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
    L = lab[..., 0][skin_mask] * 100 / 255; b = lab[..., 2][skin_mask] - 128
    return float(np.degrees(np.arctan2(np.median(L) - 50, np.median(b))))
