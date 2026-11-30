"""Supplementary statistics requested by the methods review and the TRIPOD+AI / CLAIM audit.
1. Paired subject-bootstrap CIs for differences in transfer AUROC: U-Net vs manual mask; naive vs alpha-aware
   mask rule; grey-world and Reinhard vs no normalisation.
2. Bland-Altman for the colour model under transfer: bias, limits of agreement, bootstrap CIs, and proportional
   bias (regression of difference on mean).
3. Observed counts (TP, FN, FP, TN) at the source-fixed operating point in each target cohort.
4. Net-benefit CIs at risk thresholds 0.2, 0.3 and 0.5.
5. Subgroups under transfer by age band and by blur tertile (sex and Hb band are in results/incremental).
6. Participant flow counts.
Outputs results/supplement/*.csv
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.metrics import sens_spec
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); R = os.path.join(ROOT, "results")
OUT = os.path.join(R, "supplement"); os.makedirs(OUT, exist_ok=True); NB = 2000
rng0 = lambda: np.random.default_rng(0)
DIRS = [("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]

def paired_delta(y, pa, pb):
    """AUROC(pa) - AUROC(pb) with a paired subject bootstrap."""
    rng = rng0(); pt = roc_auc_score(y, pa) - roc_auc_score(y, pb); reps = []
    for _ in range(NB):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        reps.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return pt, float(np.quantile(reps, .025)), float(np.quantile(reps, .975))

# ---- 1a. U-Net vs manual mask ----
rows = []
PSJ = pd.read_csv(f"{R}/predicted_roi/per_subject.csv")
for d, g in PSJ.groupby("direction"):
    w = g.pivot(index="subject_id", columns="roi", values="pred_prob").dropna()
    y = g.drop_duplicates("subject_id").set_index("subject_id").loc[w.index, "y_bin"].values
    pt, lo, hi = paired_delta(y, w.unet_predicted_mask.values, w.manual_mask.values)
    rows.append(dict(comparison="U-Net mask minus manual mask", direction=d, n=len(y), delta_auroc=pt, lo=lo, hi=hi))
# ---- 1b/1c. arms from the ablation feature banks ----
M = pd.read_csv(f"{R}/manifests/EDA.csv"); M = M[M.analysable].reset_index(drop=True)
y_all = M.y_bin.values.astype(int); dom = M.domain.values
z = np.load(f"{R}/ablations/feature_banks.npz"); B = {k: z[k] for k in z.files}
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
def tp(Xa, s, t):
    i_s, i_t = dom == s, dom == t
    return mk().fit(Xa[i_s], y_all[i_s]).predict_proba(Xa[i_t])[:, 1]
for s, t in DIRS:
    yt = y_all[dom == t]; base = tp(B["roi_none"], s, t)
    for name, Xa in (("naive white-background rule minus alpha-aware rule", B["roi_naive_white_bg_rule"]),
                     ("grey-world minus no normalisation", B["roi_greyworld"]),
                     ("Reinhard minus no normalisation", B[f"roi_reinhard_ref_{s}"]),
                     ("whole image minus conjunctiva region", B["whole_image_none"])):
        pt, lo, hi = paired_delta(yt, tp(Xa, s, t), base)
        rows.append(dict(comparison=name, direction=f"{s}_to_{t}", n=len(yt), delta_auroc=pt, lo=lo, hi=hi))
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/paired_auroc_differences.csv", index=False)
print("=== 1. paired AUROC differences ==="); print(D.round(3).to_string(index=False))

# ---- 2. Bland-Altman with CIs and proportional bias ----
P = pd.read_csv(f"{R}/eda_baselines/preds.csv")
rows = []
for s, t in DIRS:
    g = P[(P.features == "colour") & (P.model == "logreg") & (P.source == s) & (P.target == t)]
    h, ph = g.hb.values, g.pred_hb.values; dif = ph - h; mean = (ph + h) / 2
    def ba(i):
        dd = dif[i]; b, sd = dd.mean(), dd.std(ddof=1)
        slope = np.polyfit(mean[i], dd, 1)[0]
        return b, b - 1.96 * sd, b + 1.96 * sd, slope
    pt = ba(np.arange(len(h))); rng = rng0()
    reps = np.array([ba(rng.integers(0, len(h), len(h))) for _ in range(NB)])
    q = lambda k, a: float(np.quantile(reps[:, k], a))
    rows.append(dict(direction=f"{s}_to_{t}", n=len(h), bias=pt[0], bias_lo=q(0, .025), bias_hi=q(0, .975),
                     loa_low=pt[1], loa_low_lo=q(1, .025), loa_low_hi=q(1, .975),
                     loa_high=pt[2], loa_high_lo=q(2, .025), loa_high_hi=q(2, .975),
                     proportional_bias_slope=pt[3], slope_lo=q(3, .025), slope_hi=q(3, .975),
                     sign="predicted minus laboratory"))
BA = pd.DataFrame(rows); BA.to_csv(f"{OUT}/bland_altman.csv", index=False)
print("\n=== 2. Bland-Altman (predicted minus laboratory, g/dL) ==="); print(BA.round(3).to_string(index=False))

# ---- 3. observed counts at the operating point ----
TH = pd.read_csv(f"{R}/eda_baselines/metrics.csv")
rows = []
for s, t in DIRS:
    g = P[(P.features == "colour") & (P.model == "logreg") & (P.source == s) & (P.target == t)]
    thr = float(TH[(TH.features == "colour") & (TH.model == "logreg") & (TH.source == s) & (TH.target == t)].threshold.iloc[0])
    y, p = g.y_bin.values.astype(int), g.pred_prob.values; c = p >= thr
    rows.append(dict(direction=f"{s}_to_{t}", n=len(y), threshold=thr, TP=int((c & (y == 1)).sum()),
                     FN=int((~c & (y == 1)).sum()), FP=int((c & (y == 0)).sum()), TN=int((~c & (y == 0)).sum())))
C = pd.DataFrame(rows); C.to_csv(f"{OUT}/observed_counts.csv", index=False)
print("\n=== 3. observed counts at the source-fixed operating point ==="); print(C.round(3).to_string(index=False))

# ---- 4. net benefit CIs ----
rows = []
for s, t in DIRS:
    g = P[(P.features == "colour") & (P.model == "logreg") & (P.source == s) & (P.target == t)]
    y, p = g.y_bin.values.astype(int), g.pred_prob.values
    for pth in (0.2, 0.3, 0.5):
        w = pth / (1 - pth)
        nb = lambda i: ((p[i] >= pth) & (y[i] == 1)).mean() - ((p[i] >= pth) & (y[i] == 0)).mean() * w
        nba = lambda i: y[i].mean() - (1 - y[i].mean()) * w
        rng = rng0(); reps = np.array([(nb(i), nba(i), nb(i) - nba(i)) for i in (rng.integers(0, len(y), len(y)) for _ in range(NB))])
        a = np.arange(len(y)); q = lambda k, x: float(np.quantile(reps[:, k], x))
        rows.append(dict(direction=f"{s}_to_{t}", threshold=pth, nb_model=nb(a), nb_model_lo=q(0, .025), nb_model_hi=q(0, .975),
                         nb_refer_all=nba(a), diff_model_minus_refer_all=nb(a) - nba(a), diff_lo=q(2, .025), diff_hi=q(2, .975)))
NBt = pd.DataFrame(rows); NBt.to_csv(f"{OUT}/net_benefit_ci.csv", index=False)
print("\n=== 4. net benefit with 95% CI ==="); print(NBt.round(3).to_string(index=False))

# ---- 5. subgroups by age band and blur tertile ----
Q = pd.read_csv(f"{R}/quality/eda_quality.csv")[["subject_id", "blur_laplacian_var"]]
rows = []
for s, t in DIRS:
    g = P[(P.features == "colour") & (P.model == "logreg") & (P.source == s) & (P.target == t)].merge(Q, on="subject_id")
    g["age_band"] = pd.cut(g.age, [0, 40, 60, 200], labels=["<40", "40-60", ">60"], right=False)
    g["blur_tertile"] = pd.qcut(g.blur_laplacian_var, 3, labels=["blurriest", "middle", "sharpest"])
    for key in ("age_band", "blur_tertile"):
        for lv, gg in g.groupby(key, observed=True):
            ok = gg.y_bin.nunique() > 1
            rows.append(dict(direction=f"{s}_to_{t}", subgroup=key, level=str(lv), n=len(gg), n_anaemic=int(gg.y_bin.sum()),
                             auroc=roc_auc_score(gg.y_bin, gg.pred_prob) if ok else np.nan,
                             mae=float(np.mean(np.abs(gg.pred_hb - gg.hb))), uninformative=bool(len(gg) < 20 or not ok)))
SG = pd.DataFrame(rows); SG.to_csv(f"{OUT}/subgroups_age_quality.csv", index=False)
print("\n=== 5. subgroups (n < 20 or one class only flagged uninformative) ==="); print(SG.round(3).to_string(index=False))

# ---- 6. participant flow ----
A = pd.read_csv(f"{R}/manifests/EDA.csv"); Al = pd.read_csv(f"{R}/eda_mask_alignment.csv")
flow = []
for d in ("EDA-IT", "EDA-IN"):
    g = A[A.domain == d]
    flow.append(dict(cohort=d, photographs=len(g), no_hb=int(g.hb.isna().sum()),
                     no_palpebral_mask=int(g.path_mask_palp.isna().sum()),
                     invalid_mask=int((g.path_mask_palp.notna() & ~g.palp_mask_ok.fillna(False).astype(bool)).sum()),
                     analysable=int(g.analysable.sum()),
                     misaligned_excluded_from_segmentation_only=int(Al[Al.subject_id.isin(g[g.analysable].subject_id) & (Al.align_err >= 5)].shape[0])))
F = pd.DataFrame(flow); F.to_csv(f"{OUT}/participant_flow.csv", index=False)
print("\n=== 6. participant flow ==="); print(F.to_string(index=False))
