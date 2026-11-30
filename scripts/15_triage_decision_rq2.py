"""RQ4 triage decision analysis and decision curves, fair Hb comparators, and the single pre-specified RQ2 model.
Plan v1.2 amendment items 7, 8, 18, 19.

Item 8/18: per 1,000 screened at the observed, 30% and 50% prevalence, the number referred and the number of
  anemic people missed, PLUS decision curves (net benefit vs refer-all and refer-none). The transportability
  assumption is explicit: re-weighting assumes sensitivity and specificity are invariant to prevalence, which is
  the assumption this paper questions. Stated in the output and in the manuscript.
Item 19: fair Hb comparators, since the source-mean predictor is a strawman under mean shift.
Item 7: ONE pre-specified regression of per-subject absolute Hb error under transfer on quality and covariates.

Outputs results/triage/{triage_per_1000.csv, decision_curve.csv, hb_comparators.csv, rq2_error_model.txt}
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.metrics import sens_spec, bootstrap, regression_metrics
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/triage")
os.makedirs(OUT, exist_ok=True); NB = int(os.environ.get("NBOOT", 2000))
P = pd.read_csv(os.path.join(ROOT, "results/eda_baselines/preds.csv"))
TH = pd.read_csv(os.path.join(ROOT, "results/eda_baselines/metrics.csv"))[["features", "model", "source", "target", "threshold"]]
MF = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); MF = MF[MF.analysable].reset_index(drop=True)

# ---------------- item 8: per 1,000 screened ----------------
rows = []
for (f, mdl, s, t), g in P[P.source != P.target].groupby(["features", "model", "source", "target"]):
    thr = float(TH[(TH.features == f) & (TH.model == mdl) & (TH.source == s) & (TH.target == t)].threshold.iloc[0])
    y = g.y_bin.values.astype(int); p = g.pred_prob.values
    def fn(yy, pp):
        se, sp = sens_spec(yy, pp, thr); return {"sens": se, "spec": sp}
    ci = bootstrap(fn, y, p, n_boot=NB, seed=0)
    se, se_lo, se_hi = ci["sens"]; sp, sp_lo, sp_hi = ci["spec"]
    for lab, prev in (("observed", float(y.mean())), ("30%", 0.30), ("50%", 0.50)):
        n = 1000.0; anemic = n * prev; well = n - anemic
        tp, fn_, fp = anemic * se, anemic * (1 - se), well * (1 - sp)
        rows.append(dict(features=f, model=mdl, source=s, target=t, prevalence_setting=lab, prevalence=round(prev, 4),
                         sensitivity=se, sensitivity_lo=se_lo, sensitivity_hi=se_hi,
                         specificity=sp, specificity_lo=sp_lo, specificity_hi=sp_hi,
                         referred_per_1000=round(tp + fp, 1), missed_anemic_per_1000=round(fn_, 1),
                         true_positive_per_1000=round(tp, 1), false_positive_per_1000=round(fp, 1),
                         ppv=round(tp / max(tp + fp, 1e-9), 3), npv=round((well - fp) / max(n - tp - fp, 1e-9), 3),
                         refer_all_referred_per_1000=1000.0, refer_all_missed_per_1000=0.0))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "triage_per_1000.csv"), index=False)
pd.set_option("display.width", 260)
print("=== item 8: per 1,000 screened at the source-fixed operating point ===")
print("Assumption, stated: sensitivity and specificity are held fixed while prevalence is varied.")
print(T[(T.model == "logreg") & (T.features == "colour")][
    ["source", "target", "prevalence_setting", "prevalence", "sensitivity", "specificity",
     "referred_per_1000", "missed_anemic_per_1000", "ppv"]].round(3).to_string(index=False))

# ---------------- item 18: decision curves ----------------
rows = []
for (f, mdl, s, t), g in P[P.source != P.target].groupby(["features", "model", "source", "target"]):
    y = g.y_bin.values.astype(int); p = g.pred_prob.values; n = len(y)
    for pt in np.round(np.arange(0.05, 0.96, 0.05), 2):
        w = pt / (1 - pt)
        pred = p >= pt
        tp = float((pred & (y == 1)).sum()); fp = float((pred & (y == 0)).sum())
        nb_model = tp / n - (fp / n) * w
        nb_all = y.mean() - (1 - y.mean()) * w
        rows.append(dict(features=f, model=mdl, source=s, target=t, threshold_prob=pt, n=n,
                         net_benefit_model=nb_model, net_benefit_refer_all=nb_all, net_benefit_refer_none=0.0,
                         frac_flagged=float(pred.mean())))
DC = pd.DataFrame(rows); DC.to_csv(os.path.join(OUT, "decision_curve.csv"), index=False)
d = DC[(DC.model == "logreg") & (DC.features == "colour")]
print("\n=== item 18: decision curve, colour+logreg (net benefit; model must beat BOTH references) ===")
print(d[["source", "target", "threshold_prob", "net_benefit_model", "net_benefit_refer_all", "frac_flagged"]]
      .round(4).to_string(index=False))

# ---------------- item 19: fair Hb comparators ----------------
y_all = MF.y_bin.values.astype(int); hb = MF.hb.values.astype(float); dom = MF.domain.values
AS = np.c_[MF.age.values.astype(float), (MF.sex == "F").astype(float).values]
rows = []
for src, tgt in [("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
    i_s, i_t = np.where(dom == src)[0], np.where(dom == tgt)[0]
    ht = hb[i_t]
    comps = {"source_mean_Hb": np.full(len(i_t), hb[i_s].mean()),
             "target_mean_Hb_oracle": np.full(len(i_t), ht.mean()),
             "age_sex_regression_transferred": make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(AS[i_s], hb[i_s]).predict(AS[i_t])}
    sub = P[(P.features == "colour") & (P.model == "logreg") & (P.source == src) & (P.target == tgt)]
    comps["colour_image_model"] = sub.set_index("subject_id").loc[MF.subject_id.values[i_t], "pred_hb"].values
    for name, pred in comps.items():
        ci = bootstrap(lambda a, b: {k: v for k, v in regression_metrics(a, b).items()
                                     if k in ("mae", "within_1gdl", "bias", "loa_low", "loa_high")},
                       ht, pred, n_boot=NB, seed=0)
        r = dict(source=src, target=tgt, predictor=name, n=len(i_t),
                 uses_target_labels=(name == "target_mean_Hb_oracle"))
        for k, (ptv, lo, hi) in ci.items(): r.update({k: ptv, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(r)
HBC = pd.DataFrame(rows); HBC.to_csv(os.path.join(OUT, "hb_comparators.csv"), index=False)
print("\n=== item 19: Hb comparators under transfer ===")
print(HBC[["source", "target", "predictor", "uses_target_labels", "mae", "mae_lo", "mae_hi",
           "within_1gdl", "bias", "loa_low", "loa_high"]].round(3).to_string(index=False))

# ---------------- item 7: the single pre-specified RQ2 model ----------------
Q = pd.read_csv(os.path.join(ROOT, "results/quality/eda_quality.csv"))
E = P[(P.features == "colour") & (P.model == "logreg") & (P.source != P.target)].merge(Q, on="subject_id")
E = E[E.roi_aligned].copy()
E["abs_hb_err"] = (E.pred_hb - E.hb).abs()
E["female"] = (E.sex == "F").astype(int)
for c in ["blur_laplacian_var", "mean_L", "roi_area_frac", "colour_cast", "glare_frac", "age"]:
    E[c + "_z"] = (E[c] - E[c].mean()) / E[c].std(ddof=0)
f = ("abs_hb_err ~ blur_laplacian_var_z + mean_L_z + roi_area_frac_z + colour_cast_z + glare_frac_z "
     "+ age_z + female + C(target)")
m = smf.ols(f, data=E).fit(cov_type="cluster", cov_kwds={"groups": E.subject_id})
txt = ["Pre-specified RQ2 model (plan v1.2 item 7). One model, reported whatever it shows.",
       "Outcome: per-subject absolute Hb error under cross-site transfer (colour + logistic/ridge).",
       "Predictors standardised; cluster-robust SE by subject. Each subject appears once per transfer direction.",
       f"n = {len(E)} subject-direction records, {E.subject_id.nunique()} distinct subjects.", "",
       str(m.summary()), "",
       "Standardised coefficients with 95% CI (g/dL of absolute error per 1 SD):", str(m.conf_int().round(3))]
open(os.path.join(OUT, "rq2_error_model.txt"), "w").write("\n".join(txt))
print("\n=== item 7: pre-specified RQ2 error model ===")
print(m.summary().tables[1])
print("R-squared:", round(m.rsquared, 4), " n =", len(E))
