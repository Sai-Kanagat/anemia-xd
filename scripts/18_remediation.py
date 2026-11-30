"""Can the failures be remediated? Three pre-registered-in-advance-of-running tests (post hoc, plan v1.3).

A. SEVERITY TARGET. Screening for any anaemia at 71% prevalence refers nearly everyone. Severe anaemia is
   rarer, carries a larger colour difference and a worse consequence if missed. Repeat the transfer evaluation
   with the outcome Hb < 10 g/dL (moderate-or-severe by WHO severity bands for non-pregnant adults).

B. LOCAL LABELS: TRAIN OR RECALIBRATE? Given a budget of k labelled target subjects, compare spending them on
   (i) logistic recalibration of the transferred model, (ii) adding them to the training set, (iii) training on
   them alone. Same k, same draws, evaluated on the held-out remainder. 200 draws.

C. SCLERA-REFERENCED COLOUR. Site is predictable at AUROC 0.999 and no statistical normalisation removed it.
   The sclera is a near-white surface imaged under the SAME illumination, white balance and sensor response as
   the conjunctiva in the same photograph, so conjunctiva colour expressed relative to the subject's own sclera
   is a physically motivated per-image normalisation. The sclera is not annotated, so it is estimated from the
   photograph as the brightest low-saturation region outside the conjunctiva mask. Judged on BOTH transfer
   AUROC and site predictability.

Outputs results/remediation/{severity.csv, label_budget.csv, sclera_norm.csv, sclera_site.csv}
"""
import os, sys, warnings
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.imio import read_cutout, read_rgb
from conj.features import colour_features
from conj.metrics import classification_metrics, threshold_for_sensitivity, sens_spec, bootstrap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/remediation")
os.makedirs(OUT, exist_ok=True); NB = int(os.environ.get("NBOOT", 2000)); SEEDS = range(5)
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); M = M[M.analysable].reset_index(drop=True)
hb = M.hb.values.astype(float); dom = M.domain.values
Xc = np.load(os.path.join(ROOT, "results/eda_baselines/features_colour.npy"))
IDX = {d: np.where(dom == d)[0] for d in ("EDA-IT", "EDA-IN")}
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))

def oof(X, idx, yy):
    P = np.zeros(len(idx))
    for s in SEEDS:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[idx], yy[idx]):
            P[te] += mk().fit(X[idx][tr], yy[idx][tr]).predict_proba(X[idx][te])[:, 1] / len(SEEDS)
    return P

# ----------------------------- A. severity target -----------------------------
rows = []
for name, yv in [("any_anaemia_WHO2024", M.y_bin.values.astype(int)),
                 ("moderate_or_severe_Hb_lt_10", (hb < 10).astype(int)),
                 ("severe_Hb_lt_8", (hb < 8).astype(int))]:
    for src, tgt in [("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN"), ("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
        i_s, i_t = IDX[src], IDX[tgt]
        if yv[i_s].sum() < 5 or yv[i_t].sum() < 5 or (1 - yv[i_s]).sum() < 5:
            rows.append(dict(outcome=name, source=src, target=tgt, n_target=len(i_t),
                             n_events_source=int(yv[i_s].sum()), n_events_target=int(yv[i_t].sum()),
                             auroc=np.nan, note="too few events, not estimated")); continue
        Po = oof(Xc, i_s, yv); thr = threshold_for_sensitivity(yv[i_s], Po, 0.90)
        p = Po if src == tgt else mk().fit(Xc[i_s], yv[i_s]).predict_proba(Xc[i_t])[:, 1]
        def fn(yy, pp):
            o = {"auroc": roc_auc_score(yy, pp)}
            se, sp = sens_spec(yy, pp, thr); o.update(sensitivity=se, specificity=sp)
            # referral load and misses per 1000 at the observed target prevalence
            prev = yy.mean()
            o["referred_per_1000"] = 1000 * (prev * se + (1 - prev) * (1 - sp))
            o["missed_per_1000"] = 1000 * prev * (1 - se)
            return o
        ci = bootstrap(fn, yv[i_t], p, n_boot=NB, seed=0)
        r = dict(outcome=name, source=src, target=tgt, setting="within" if src == tgt else "transfer",
                 n_target=len(i_t), n_events_source=int(yv[i_s].sum()), n_events_target=int(yv[i_t].sum()),
                 prevalence_target=round(float(yv[i_t].mean()), 3), note="")
        for k, (pt, lo, hi) in ci.items(): r.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(r)
A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, "severity.csv"), index=False)
pd.set_option("display.width", 250)
print("=== A. does a rarer, more severe target transfer better? ===")
print(A[["outcome", "source", "target", "setting", "n_events_target", "prevalence_target", "auroc",
         "auroc_lo", "auroc_hi", "sensitivity", "specificity", "referred_per_1000", "missed_per_1000"]].round(3).to_string(index=False))

# ----------------------- B. spend k local labels: train or recalibrate? -----------------------
y = M.y_bin.values.astype(int)
EPS = 1e-6
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
rows = []
for src, tgt in [("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
    i_s, i_t = IDX[src], IDX[tgt]
    base = mk().fit(Xc[i_s], y[i_s])
    pos, neg = np.where(y[i_t] == 1)[0], np.where(y[i_t] == 0)[0]
    for k in (10, 20, 40):
        acc = {m: [] for m in ("transfer_only", "recalibrate_on_k", "source_plus_k", "k_only")}
        for d in range(200):
            rng = np.random.default_rng(d)
            npos = max(2, min(len(pos) - 2, int(round(k * len(pos) / len(i_t))))); nneg = k - npos
            if nneg < 2 or nneg > len(neg) - 2: continue
            cal = np.r_[rng.choice(pos, npos, replace=False), rng.choice(neg, nneg, replace=False)]
            ev = np.setdiff1d(np.arange(len(i_t)), cal)
            if len(np.unique(y[i_t][ev])) < 2: continue
            Xt, yt = Xc[i_t], y[i_t]
            # 1 transferred model, untouched
            p0 = base.predict_proba(Xt[ev])[:, 1]
            # 2 same model, logistic recalibration (intercept + slope) fitted on the k
            lr = LogisticRegression(C=1e2, max_iter=2000).fit(logit(base.predict_proba(Xt[cal])[:, 1]).reshape(-1, 1), yt[cal])
            p1 = lr.predict_proba(logit(p0).reshape(-1, 1))[:, 1]
            # 3 retrain on source + the k
            p2 = mk().fit(np.vstack([Xc[i_s], Xt[cal]]), np.r_[y[i_s], yt[cal]]).predict_proba(Xt[ev])[:, 1]
            # 4 train on the k alone
            p3 = mk().fit(Xt[cal], yt[cal]).predict_proba(Xt[ev])[:, 1]
            for m, pp in zip(acc, (p0, p1, p2, p3)):
                acc[m].append(roc_auc_score(yt[ev], pp))
        for m, v in acc.items():
            v = np.array(v)
            rows.append(dict(source=src, target=tgt, k=k, strategy=m, n_draws=len(v),
                             auroc_mean=float(v.mean()), auroc_lo=float(np.quantile(v, .025)),
                             auroc_hi=float(np.quantile(v, .975))))
Bb = pd.DataFrame(rows); Bb.to_csv(os.path.join(OUT, "label_budget.csv"), index=False)
print("\n=== B. same k labelled local subjects, spent two ways (AUROC on the remainder) ===")
print(Bb.round(3).to_string(index=False))
