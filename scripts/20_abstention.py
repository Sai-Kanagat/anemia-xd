"""Selective prediction: answer only when confident, otherwise say "cannot tell, get a blood test" (plan v1.3, post hoc).

Two abstention mechanisms, both fixed on SOURCE data only and then applied unchanged to the target:
 1. Confidence band. On source out-of-fold probabilities choose t_lo (below it: "not anaemic") so that
    sensitivity among source positives is >= 0.95, and t_hi (above it: "anaemic") so that specificity is
    >= 0.95. Between the two: abstain.
 2. Out-of-distribution gate. Standardise, project to 10 principal components fitted on the source cohort,
    compute Mahalanobis distance; abstain when the distance exceeds the 95th percentile of source
    out-of-fold distances. This is the mechanism that should catch "a camera, light or population I was not
    trained on".
Reported per direction and outcome: coverage (fraction answered), sensitivity and specificity AMONG ANSWERED,
and per 1,000 screened the number given a wrong reassurance (anaemic told "not anaemic").
Outputs results/remediation/abstention.csv
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/remediation")
os.makedirs(OUT, exist_ok=True)
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); M = M[M.analysable].reset_index(drop=True)
hb = M.hb.values.astype(float); dom = M.domain.values
X = np.load(os.path.join(ROOT, "results/eda_baselines/features_colour.npy"))
IDX = {d: np.where(dom == d)[0] for d in ("EDA-IT", "EDA-IN")}
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
OUTCOMES = {"any_anaemia_WHO2024": M.y_bin.values.astype(int), "Hb_lt_10": (hb < 10).astype(int)}

def band(yy, pp):
    pos, neg = np.sort(pp[yy == 1]), np.sort(pp[yy == 0])
    t_lo = pos[int(np.floor(0.05 * len(pos)))]                # >=95% of positives at or above t_lo
    t_hi = neg[min(int(np.ceil(0.95 * len(neg))), len(neg) - 1)]  # >=95% of negatives below t_hi
    return float(t_lo), float(max(t_hi, t_lo))

def ood_model(Xs):
    sc = StandardScaler().fit(Xs); pca = PCA(n_components=10, random_state=0).fit(sc.transform(Xs))
    Z = pca.transform(sc.transform(Xs)); C = np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1]); Ci = np.linalg.inv(C)
    mu = Z.mean(0)
    return lambda Xn: np.sqrt(np.einsum("ij,jk,ik->i", pca.transform(sc.transform(Xn)) - mu, Ci,
                                        pca.transform(sc.transform(Xn)) - mu))

def summarise(yy, pp, t_lo, t_hi, keep):
    ans = keep & ((pp < t_lo) | (pp >= t_hi)); call = pp >= t_hi
    n = len(yy); a = ans.sum()
    tp = int((ans & call & (yy == 1)).sum()); fn = int((ans & ~call & (yy == 1)).sum())
    tn = int((ans & ~call & (yy == 0)).sum()); fp = int((ans & call & (yy == 0)).sum())
    return dict(coverage=a / n, n_answered=int(a),
                sens_answered=tp / (tp + fn) if tp + fn else np.nan,
                spec_answered=tn / (tn + fp) if tn + fp else np.nan,
                false_reassurance_per_1000=1000 * fn / n, anaemic_sent_for_test_per_1000=1000 * ((yy == 1) & ~(ans & ~call)).sum() / n)

rows = []
for oname, y in OUTCOMES.items():
    for src, tgt in [("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN"), ("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
        i_s, i_t = IDX[src], IDX[tgt]
        if y[i_s].sum() < 5 or (1 - y[i_s]).sum() < 5: continue
        P, D = np.zeros(len(i_s)), np.zeros(len(i_s))
        for s in range(5):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[i_s], y[i_s]):
                P[te] += mk().fit(X[i_s][tr], y[i_s][tr]).predict_proba(X[i_s][te])[:, 1] / 5
                D[te] += ood_model(X[i_s][tr])(X[i_s][te]) / 5
        t_lo, t_hi = band(y[i_s], P); d95 = float(np.quantile(D, 0.95))
        if src == tgt:
            p, d = P, D
        else:
            p = mk().fit(X[i_s], y[i_s]).predict_proba(X[i_t])[:, 1]; d = ood_model(X[i_s])(X[i_t])
        yt = y[i_t]
        for gate, keep in (("no_abstention", None), ("confidence_band", np.ones(len(yt), bool)),
                           ("band_plus_ood_gate", d <= d95)):
            if gate == "no_abstention":
                thr = np.quantile(P[y[i_s] == 1], 0.10)   # single sens-0.90 threshold, as in the main analysis
                r = summarise(yt, p, thr, thr, np.ones(len(yt), bool))
            else:
                r = summarise(yt, p, t_lo, t_hi, keep)
            r.update(outcome=oname, source=src, target=tgt, setting="within" if src == tgt else "transfer",
                     gate=gate, n_target=len(yt), prevalence=round(float(yt.mean()), 3),
                     t_lo=round(t_lo, 3), t_hi=round(t_hi, 3), frac_flagged_ood=float(np.mean(d > d95)))
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "abstention.csv"), index=False)
pd.set_option("display.width", 250)
print(R[["outcome", "source", "target", "setting", "gate", "prevalence", "frac_flagged_ood", "coverage",
         "sens_answered", "spec_answered", "false_reassurance_per_1000"]].round(3).to_string(index=False))
