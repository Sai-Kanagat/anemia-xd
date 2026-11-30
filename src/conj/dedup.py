"""Duplicate and near-duplicate detection for conjunctiva crops.

Exact duplicates: SHA-256 of decoded pixels.
Dihedral (rotation/flip) copies: an orientation-invariant fingerprint of the
foreground pixels (count, sorted image dims, mean RGB). 90-degree rotations and
mirror flips leave these unchanged.
Near duplicates: L1 distance between 8x8x8 foreground colour histograms plus a
foreground-size ratio, single-linkage connected components.
"""
import hashlib
import numpy as np
from PIL import Image
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

WHITE_THR = 235


def fg_pixels(arr, white_thr=WHITE_THR):
    fg = arr.min(-1) < white_thr
    return fg, arr[fg]


def fingerprint(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im)
    fg, px = fg_pixels(a.astype(np.int16))
    mean = px.mean(0) if len(px) else np.zeros(3)
    hist = np.histogramdd(px, bins=(8, 8, 8), range=((0, 256),) * 3)[0].ravel() / max(1, len(px))
    return dict(
        pix_sha=hashlib.sha256(a.tobytes()).hexdigest(),
        file_sha=hashlib.sha256(open(path, "rb").read()).hexdigest(),
        nfg=int(fg.sum()), dims=tuple(sorted(a.shape[:2])),
        key=f"{int(fg.sum())}_{tuple(sorted(a.shape[:2]))}_{mean[0]:.2f}_{mean[1]:.2f}",
        hist=hist,
    )


def near_dup_groups(keys, hists, nfg, l1_thr=0.05, size_ratio=0.95):
    """Return a group id per row. Rows sharing a key are one group; distinct keys
    are merged when histogram L1 < l1_thr and fg-size ratio > size_ratio."""
    uk, first, inv = np.unique(np.asarray(keys), return_index=True, return_inverse=True)
    H = np.asarray(hists)[first]
    n = np.asarray(nfg)[first]
    L1 = np.abs(H[:, None, :] - H[None, :, :]).sum(-1)
    ratio = np.minimum.outer(n, n) / np.maximum.outer(n, n)
    _, lab = cg.connected_components(sp.csr_matrix((L1 < l1_thr) & (ratio > size_ratio)), directed=False)
    return lab[inv]
