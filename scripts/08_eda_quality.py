"""Per-image quality scores for Eyes-defy (full photo rotated 90 deg CW and resized to the mask grid; ROI = palpebral mask).
Then exploratory association of quality with per-subject transfer error (plan v1.1 section 8, RQ2).
Outputs results/quality/eda_quality.csv, results/quality/eda_quality_vs_error.csv"""
import os, sys, numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.imio import read_rgb, read_cutout
from conj.quality import quality_scores
from scipy.stats import spearmanr
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/quality"); os.makedirs(OUT, exist_ok=True)
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")).merge(pd.read_csv(os.path.join(ROOT, "results/eda_mask_alignment.csv")), on="subject_id", how="left")
M = M[M.analysable].reset_index(drop=True); rows = []
for r in M.itertuples():
    _, fg = read_cutout(r.path_mask_palp); img = cv2.rotate(read_rgb(r.path_img), cv2.ROTATE_90_CLOCKWISE)
    img = cv2.resize(img, (fg.shape[1], fg.shape[0]), interpolation=cv2.INTER_AREA)
    q = quality_scores(img, fg if r.align_err < 5 else None); q.update(subject_id=r.subject_id, domain=r.domain, roi_aligned=bool(r.align_err < 5)); rows.append(q)
Q = pd.DataFrame(rows); Q.to_csv(os.path.join(OUT, "eda_quality.csv"), index=False)
print(Q.groupby("domain")[["blur_laplacian_var", "glare_frac", "dark_frac", "mean_L", "roi_area_frac", "colour_cast"]].median().round(4).to_string())
P = pd.read_csv(os.path.join(ROOT, "results/eda_baselines/preds.csv"))
P = P[(P.features == "colour") & (P.model == "logreg")].merge(Q, on="subject_id")
P["abs_hb_err"] = (P.pred_hb - P.hb).abs(); P["brier"] = (P.pred_prob - P.y_bin) ** 2
out = []
for (s, t), g in P.groupby(["source", "target"]):
    g = g[g.roi_aligned]
    for qcol in ["blur_laplacian_var", "glare_frac", "dark_frac", "mean_L", "roi_area_frac", "colour_cast", "age"]:
        for ecol in ["abs_hb_err", "brier"]:
            rho, p = spearmanr(g[qcol], g[ecol]); out.append(dict(source=s, target=t, quality=qcol, error=ecol, n=len(g), spearman_rho=rho, p=p))
O = pd.DataFrame(out); O.to_csv(os.path.join(OUT, "eda_quality_vs_error.csv"), index=False)
print(O[O.source != O.target].sort_values("p").head(10).round(3).to_string())
