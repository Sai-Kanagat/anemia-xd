"""Duplicate / near-duplicate audit for Eyes-defy (full eye photos and palpebral crops).
Exact: pixel SHA-256. Near: 64-bit pHash on full photos (Hamming <= 8), and cosine similarity of DINOv2 ViT-S
embeddings of palpebral crops (>= 0.97, pairs listed for visual review). Output results/eda_dedup/."""
import os, sys, json, itertools
import numpy as np, pandas as pd, imagehash, torch
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.imio import read_rgb
from conj.embed import load_backbone
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/eda_dedup"); os.makedirs(OUT, exist_ok=True)
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); I = pd.read_csv(os.path.join(ROOT, "results/eda_integrity.csv"))
img_sha = I[I.kind == "img"].set_index(I[I.kind == "img"].domain + "-" + I[I.kind == "img"].number.map("{:03d}".format)).pix_sha
M["img_sha"] = M.subject_id.map(img_sha)
exact = M[M.img_sha.duplicated(keep=False) & M.img_sha.notna()][["subject_id", "img_sha"]]
ph = {r.subject_id: imagehash.phash(Image.fromarray(read_rgb(r.path_img)).resize((512, 384))) for r in M.itertuples() if isinstance(r.path_img, str)}
ids = list(ph); near_ph = [(a, b, ph[a] - ph[b]) for a, b in itertools.combinations(ids, 2) if ph[a] - ph[b] <= 8]
torch.set_num_threads(4); m, tf = load_backbone("vit_small_patch14_dinov2.lvd142m")
def crop(p):
    a = read_rgb(p); fg = a.min(-1) < 250; ys, xs = np.where(fg)
    return Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]) if len(ys) else Image.fromarray(a)
sub = M[M.path_mask_palp.notna()].reset_index(drop=True)
with torch.no_grad():
    E = np.concatenate([m(torch.stack([tf(crop(p)) for p in sub.path_mask_palp[i:i + 16]])).numpy() for i in range(0, len(sub), 16)])
E = E / np.linalg.norm(E, axis=1, keepdims=True); S = E @ E.T; np.fill_diagonal(S, -1)
iu = np.triu_indices(len(sub), 1); sims = S[iu]
near_emb = [(sub.subject_id[i], sub.subject_id[j], float(S[i, j])) for i, j in zip(*iu) if S[i, j] >= 0.97]
np.save(os.path.join(OUT, "dinov2_palp_emb.npy"), E); sub[["subject_id"]].to_csv(os.path.join(OUT, "emb_index.csv"), index=False)
summary = dict(n_subjects=len(M), exact_duplicate_full_photos=exact.to_dict("records"),
               phash_pairs_hamming_le8=[(a, b, int(d)) for a, b, d in near_ph],
               dinov2_crop_pairs_cos_ge_0p97=near_emb,
               dinov2_cos_quantiles={q: float(np.quantile(sims, q)) for q in (0.5, 0.99, 0.999)}, dinov2_cos_max=float(sims.max()),
               top5_cos_pairs=[(sub.subject_id[i], sub.subject_id[j], float(S[i, j])) for i, j in sorted(zip(*iu), key=lambda t: -S[t])[:5]])
json.dump(summary, open(os.path.join(OUT, "dedup_summary.json"), "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
