"""Incremental value of the image over demographics, haemoglobin-first pathway, spectrum and subgroup checks.
Plan v1.2 amendment items 9, 10, 11, 25 (all post hoc).

Why: the binary outcome is defined with sex-specific WHO cut-offs, and age + sex alone reaches AUROC 0.831
within Italy. Unless the image adds information beyond who the subject is, the model is a demographic model.

Outputs results/incremental/{delta_auroc.csv, hb_first.csv, subgroups.csv, spectrum.csv, epv.csv}
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.metrics import classification_metrics, regression_metrics, threshold_for_sensitivity, sens_spec, bootstrap
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/incremental")
os.makedirs(OUT, exist_ok=True); NB = int(os.environ.get("NBOOT", 2000)); SEEDS = range(5)
B = os.path.join(ROOT, "results/eda_baselines")
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); M = M[M.analysable].reset_index(drop=True)
y = M.y_bin.values.astype(int); hb = M.hb.values.astype(float); dom = M.domain.values
thr_who = M.who_threshold.values.astype(float)
Xc = np.load(os.path.join(B, "features_colour.npy")); Xd = np.load(os.path.join(B, "features_dinov2.npy"))
AS = np.c_[M.age.values.astype(float), (M.sex == "F").astype(float).values]
FE = {"age_sex": AS, "colour": Xc, "colour+age_sex": np.c_[Xc, AS], "dinov2": Xd, "dinov2+age_sex": np.c_[Xd, AS]}
RA = {"age_sex": 1.0, "colour": 1.0, "colour+age_sex": 1.0, "dinov2": 10.0, "dinov2+age_sex": 10.0}
mkc = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
mkr = lambda a: make_pipeline(StandardScaler(), Ridge(alpha=a))

def oof(X, idx, ralpha):
    P, H = np.zeros(len(idx)), np.zeros(len(idx))
    for s in SEEDS:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[idx], y[idx]):
            P[te] += mkc().fit(X[idx][tr], y[idx][tr]).predict_proba(X[idx][te])[:, 1] / len(SEEDS)
            H[te] += mkr(ralpha).fit(X[idx][tr], hb[idx][tr]).predict(X[idx][te]) / len(SEEDS)
    return P, H

IT, IN = np.where(dom == "EDA-IT")[0], np.where(dom == "EDA-IN")[0]
IDX = {"EDA-IT": IT, "EDA-IN": IN}
OOF = {(f, d): oof(FE[f], IDX[d], RA[f]) for f in FE for d in IDX}

# ---------- item 9: paired incremental value of the image over age + sex ----------
rows = []
for base, full in [("age_sex", "colour+age_sex"), ("age_sex", "dinov2+age_sex")]:
    for src, tgt in [("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN"), ("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
        i_s, i_t = IDX[src], IDX[tgt]
        if src == tgt:
            pb, pf = OOF[(base, tgt)][0], OOF[(full, tgt)][0]
        else:
            pb = mkc().fit(FE[base][i_s], y[i_s]).predict_proba(FE[base][i_t])[:, 1]
            pf = mkc().fit(FE[full][i_s], y[i_s]).predict_proba(FE[full][i_t])[:, 1]
        ci = bootstrap(lambda yy, a, b: {"auroc_base": roc_auc_score(yy, a), "auroc_full": roc_auc_score(yy, b),
                                         "delta_auroc": roc_auc_score(yy, b) - roc_auc_score(yy, a)},
                       y[i_t], pb, pf, n_boot=NB, seed=0)
        r = dict(base=base, full=full, source=src, target=tgt, setting="within" if src == tgt else "transfer",
                 n_target=len(i_t), n_anemic=int(y[i_t].sum()))
        for k, (pt, lo, hi) in ci.items(): r.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(r)
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "delta_auroc.csv"), index=False)
print("=== item 9: incremental AUROC of image over age+sex ===")
print(D[["base", "full", "source", "target", "setting", "n_target", "auroc_base", "auroc_full",
         "delta_auroc", "delta_auroc_lo", "delta_auroc_hi"]].round(3).to_string(index=False))

# ---------- item 10: haemoglobin-first pathway (image only -> Hb -> sex-specific WHO cut-off) ----------
rows = []
for feat in ("colour", "dinov2"):
    for src, tgt in [("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN"), ("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
        i_s, i_t = IDX[src], IDX[tgt]
        h = OOF[(feat, tgt)][1] if src == tgt else mkr(RA[feat]).fit(FE[feat][i_s], hb[i_s]).predict(FE[feat][i_t])
        margin = thr_who[i_t] - h          # positive margin = predicted below the cut-off = predicted anemic
        def f(yy, mm, hh, hp):
            o = {"auroc": roc_auc_score(yy, mm)}
            s, sp = sens_spec(yy, mm, 0.0); o.update(sensitivity_at_cutoff=s, specificity_at_cutoff=sp)
            o.update({k: v for k, v in regression_metrics(hh, hp).items() if k in ("mae", "within_1gdl", "bias")})
            return o
        ci = bootstrap(f, y[i_t], margin, hb[i_t], h, n_boot=NB, seed=0)
        r = dict(features=feat, source=src, target=tgt, setting="within" if src == tgt else "transfer",
                 n_target=len(i_t), rule="predicted Hb < sex-specific WHO 2024 cut-off")
        for k, (pt, lo, hi) in ci.items(): r.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(r)
HF = pd.DataFrame(rows); HF.to_csv(os.path.join(OUT, "hb_first.csv"), index=False)
print("\n=== item 10: Hb-first pathway, image only then sex-specific cut-off ===")
print(HF[["features", "source", "target", "setting", "auroc", "auroc_lo", "auroc_hi",
          "sensitivity_at_cutoff", "specificity_at_cutoff", "mae"]].round(3).to_string(index=False))

# ---------- item 11: spectrum and subgroups ----------
sp = []
for d, i in IDX.items():
    dist = hb[i] - thr_who[i]
    sp.append(dict(domain=d, n=len(i), hb_mean=hb[i].mean(), hb_sd=hb[i].std(ddof=1),
                   hb_min=hb[i].min(), hb_max=hb[i].max(), anemic=int(y[i].sum()), prevalence=y[i].mean(),
                   frac_within_1gdl_of_cutoff=float(np.mean(np.abs(dist) <= 1.0)),
                   frac_within_0p5_of_cutoff=float(np.mean(np.abs(dist) <= 0.5)),
                   median_abs_dist_to_cutoff=float(np.median(np.abs(dist)))))
S = pd.DataFrame(sp); S.to_csv(os.path.join(OUT, "spectrum.csv"), index=False)
print("\n=== item 11: Hb spectrum relative to the applicable cut-off ===")
print(S.round(3).to_string(index=False))

sub = []
for src, tgt in [("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT"), ("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN")]:
    i_s, i_t = IDX[src], IDX[tgt]
    p = OOF[("colour", tgt)][0] if src == tgt else mkc().fit(Xc[i_s], y[i_s]).predict_proba(Xc[i_t])[:, 1]
    h = OOF[("colour", tgt)][1] if src == tgt else mkr(1.0).fit(Xc[i_s], hb[i_s]).predict(Xc[i_t])
    g = pd.DataFrame(dict(sex=M.sex.values[i_t], age=M.age.values[i_t], y=y[i_t], hb=hb[i_t], p=p, h=h))
    g["hb_band"] = pd.cut(g.hb, [0, 10, 12, 14, 30], labels=["<10", "10-12", "12-14", ">=14"])
    for key, col in (("sex", "sex"), ("hb_band", "hb_band")):
        for lv, gg in g.groupby(col, observed=True):
            au = roc_auc_score(gg.y, gg.p) if gg.y.nunique() > 1 else np.nan
            sub.append(dict(source=src, target=tgt, subgroup=key, level=str(lv), n=len(gg), n_anemic=int(gg.y.sum()),
                            auroc=au, mae=float(np.mean(np.abs(gg.h - gg.hb))),
                            uninformative=bool(len(gg) < 20)))
SUB = pd.DataFrame(sub); SUB.to_csv(os.path.join(OUT, "subgroups.csv"), index=False)
print("\n=== item 11: subgroups (colour+logreg); subgroups with n < 20 flagged uninformative ===")
print(SUB.round(3).to_string(index=False))

# ---------- item 25: events per variable ----------
epv = []
for f, X in FE.items():
    for d, i in IDX.items():
        ev = min(int(y[i].sum()), int((1 - y[i]).sum()))
        epv.append(dict(features=f, domain=d, n_features=X.shape[1], n=len(i),
                        events=int(y[i].sum()), non_events=int((1 - y[i]).sum()),
                        limiting_class=ev, events_per_variable=round(ev / X.shape[1], 3)))
E = pd.DataFrame(epv); E.to_csv(os.path.join(OUT, "epv.csv"), index=False)
print("\n=== item 25: events per variable ===")
print(E.to_string(index=False))
