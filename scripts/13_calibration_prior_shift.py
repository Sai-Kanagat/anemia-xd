"""Calibration under shift, label-free prior correction, and operating-point stability.
Plan v1.2 amendment items 13, 14, 17 (post hoc).

Item 14: report calibration intercept and slope first, ECE second. ECE on 93-120 subjects with ten bins is
high-variance and biased upward, and the inflation under transfer is largely calibration-in-the-large driven by
the 19% vs 71% prevalence difference.

Item 13: before crediting few-shot local recalibration, correct for prevalence shift using NO target labels:
  (a) prior correction with the target prevalence treated as known (an oracle for prevalence only, no labels);
  (b) Saerens-Latinne-Decaestecker EM, which estimates the target prevalence from the unlabelled target
      predictions alone.
If (b) recovers most of the calibration error, the few-shot result is unnecessary for calibration-in-the-large.

Item 17: the sensitivity-0.90 threshold on Italy is set by about 2-3 of 23 positive subjects. Bootstrap the
threshold SELECTION itself and report the spread in target sensitivity and specificity.

Outputs results/calibration/{prior_shift.csv, threshold_stability.csv}
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.metrics import ece, calibration_slope_intercept, threshold_for_sensitivity, sens_spec, bootstrap
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/calibration")
os.makedirs(OUT, exist_ok=True); NB = int(os.environ.get("NBOOT", 2000))
P = pd.read_csv(os.path.join(ROOT, "results/eda_baselines/preds.csv"))
EPS = 1e-6
clip = lambda p: np.clip(p, EPS, 1 - EPS)

def prior_correct(p, pi_src, pi_tgt):
    """Saerens prior-shift adjustment of posteriors from the source prior to a target prior."""
    p = clip(p); a = p * (pi_tgt / pi_src); b = (1 - p) * ((1 - pi_tgt) / (1 - pi_src))
    return a / (a + b)

def saerens_em(p, pi_src, iters=500, tol=1e-9):
    """Estimate the target prior from UNLABELLED target posteriors. No target labels are used."""
    pi = float(pi_src)
    for _ in range(iters):
        q = prior_correct(p, pi_src, pi); new = float(q.mean())
        if abs(new - pi) < tol: pi = new; break
        pi = new
    return pi, prior_correct(p, pi_src, pi)

rows = []
for (f, mdl, s, t), g in P[P.source != P.target].groupby(["features", "model", "source", "target"]):
    y = g.y_bin.values.astype(int); p_raw = g.pred_prob.values
    src = P[(P.features == f) & (P.model == mdl) & (P.source == s) & (P.target == s)]
    pi_src = float(src.y_bin.mean()); pi_tgt_true = float(y.mean())
    pi_em, p_em = saerens_em(p_raw, pi_src)
    variants = {"none": p_raw,
                "prior_correction_known_prevalence": prior_correct(p_raw, pi_src, pi_tgt_true),
                "prior_correction_saerens_em_label_free": p_em}
    for name, p in variants.items():
        def fn(yy, pp):
            a, b = calibration_slope_intercept(yy, pp)
            return {"auroc": roc_auc_score(yy, pp), "ece": ece(yy, pp), "cal_intercept": a, "cal_slope": b,
                    "brier": float(np.mean((pp - yy) ** 2)), "mean_pred": float(pp.mean())}
        ci = bootstrap(fn, y, p, n_boot=NB, seed=0)
        r = dict(features=f, model=mdl, source=s, target=t, correction=name, n_target=len(y),
                 prevalence_source=round(pi_src, 4), prevalence_target_true=round(pi_tgt_true, 4),
                 prevalence_target_em=round(pi_em, 4),
                 target_labels_used="no" if name != "prior_correction_known_prevalence" else "prevalence only")
        for k, (pt, lo, hi) in ci.items(): r.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "prior_shift.csv"), index=False)
pd.set_option("display.width", 260)
print("=== items 13 + 14: calibration under transfer, corrected without local labels ===")
print("AUROC is unchanged by a monotone prior correction, by construction.")
print(R[R.model == "logreg"][["features", "source", "target", "correction", "prevalence_target_true",
      "prevalence_target_em", "ece", "ece_lo", "ece_hi", "cal_intercept", "cal_slope", "brier", "auroc"]]
      .round(3).to_string(index=False))

# ---------- item 17: stability of the source-fixed operating point ----------
rows = []
for (f, mdl, s, t), g in P[P.source != P.target].groupby(["features", "model", "source", "target"]):
    y = g.y_bin.values.astype(int); p = g.pred_prob.values
    src = P[(P.features == f) & (P.model == mdl) & (P.source == s) & (P.target == s)]
    ys, ps = src.y_bin.values.astype(int), src.pred_prob.values
    rng = np.random.default_rng(0); thr_b, se_b, sp_b = [], [], []
    for _ in range(NB):
        b = rng.choice(len(ys), len(ys), replace=True)
        if ys[b].sum() < 2: continue
        th = threshold_for_sensitivity(ys[b], ps[b], 0.90)       # threshold RE-SELECTED on each source resample
        se, spv = sens_spec(y, p, th)                            # then applied to the full target
        thr_b.append(th); se_b.append(se); sp_b.append(spv)
    th0 = threshold_for_sensitivity(ys, ps, 0.90); se0, sp0 = sens_spec(y, p, th0)
    q = lambda a, v: float(np.quantile(v, a))
    rows.append(dict(features=f, model=mdl, source=s, target=t, n_source=len(ys), n_source_positive=int(ys.sum()),
                     threshold=th0, threshold_lo=q(.025, thr_b), threshold_hi=q(.975, thr_b),
                     sensitivity=se0, sensitivity_lo=q(.025, se_b), sensitivity_hi=q(.975, se_b),
                     specificity=sp0, specificity_lo=q(.025, sp_b), specificity_hi=q(.975, sp_b),
                     n_boot=len(thr_b)))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "threshold_stability.csv"), index=False)
print("\n=== item 17: operating point re-selected on each source bootstrap, applied to the target ===")
print(T[T.model == "logreg"][["features", "source", "target", "n_source_positive", "threshold", "threshold_lo",
      "threshold_hi", "sensitivity", "sensitivity_lo", "sensitivity_hi", "specificity", "specificity_lo",
      "specificity_hi"]].round(3).to_string(index=False))
