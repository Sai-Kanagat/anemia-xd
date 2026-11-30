"""Few-shot local recalibration of transferred models (plan v1.1, amendment item 4).
For each transfer pair, draw k labelled target subjects (k = 10, 20, 40; stratified so >= 2 anemic and >= 2 non-anemic),
then on those k only: (a) logistic recalibration (intercept-only and intercept+slope) of predicted probabilities,
(b) re-choose the decision threshold for sensitivity >= 0.90, (c) shift Hb predictions by the mean residual.
Evaluate on the remaining target subjects. 200 random draws per k. Reports mean and 2.5-97.5 percentiles over draws.
Input: results/eda_baselines/preds.csv. Output: results/fewshot/fewshot.csv"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.metrics import ece, threshold_for_sensitivity, sens_spec
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/fewshot"); os.makedirs(OUT, exist_ok=True)
P = pd.read_csv(os.path.join(ROOT, "results/eda_baselines/preds.csv")); P = P[P.source != P.target]
EPS = 1e-6; logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))
def recal(pc, yc, pe, mode):
    if mode == "none": return pe
    x = logit(pc).reshape(-1, 1)
    if mode == "intercept":
        # fit intercept with slope fixed at 1 via offset: grid search on log-likelihood
        grid = np.linspace(-6, 6, 1201); ll = [np.sum(yc * np.log(1 / (1 + np.exp(-(x[:, 0] + g)))) + (1 - yc) * np.log(1 - 1 / (1 + np.exp(-(x[:, 0] + g))) + EPS)) for g in grid]
        g = grid[int(np.argmax(ll))]; return 1 / (1 + np.exp(-(logit(pe) + g)))
    m = LogisticRegression(C=1e2, max_iter=2000).fit(x, yc); return m.predict_proba(logit(pe).reshape(-1, 1))[:, 1]
rows = []
for (f, mdl, s, t), g in P.groupby(["features", "model", "source", "target"]):
    y = g.y_bin.values.astype(int); p = g.pred_prob.values; hb = g.hb.values; ph = g.pred_hb.values
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    for k in (0, 10, 20, 40):
        for d in range(200 if k else 1):
            rng = np.random.default_rng(d)
            if k:
                npos = max(2, min(len(pos) - 2, int(round(k * len(pos) / len(y))))); nneg = k - npos
                if nneg < 2 or nneg > len(neg) - 2: continue
                cal = np.r_[rng.choice(pos, npos, replace=False), rng.choice(neg, nneg, replace=False)]
            else:
                cal = np.array([], int)
            ev = np.setdiff1d(np.arange(len(y)), cal)
            for mode in (["none"] if not k else ["none", "intercept", "intercept+slope"]):
                pe = recal(p[cal], y[cal], p[ev], mode) if k else p[ev]
                thr = threshold_for_sensitivity(y[cal], (recal(p[cal], y[cal], p[cal], mode) if k else p[cal]), 0.90) if k else np.nan
                se, spv = sens_spec(y[ev], pe, thr) if k else (np.nan, np.nan)
                bias = np.mean(hb[cal] - ph[cal]) if k else 0.0
                rows.append(dict(features=f, model=mdl, source=s, target=t, k=k, draw=d, recal=mode, n_eval=len(ev),
                                 ece=ece(y[ev], pe), sensitivity=se, specificity=spv,
                                 mae_raw=np.mean(np.abs(ph[ev] - hb[ev])), mae_bias_corrected=np.mean(np.abs(ph[ev] + bias - hb[ev]))))
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "fewshot_draws.csv"), index=False)
q = lambda a: lambda s: s.quantile(a)
S = R.groupby(["features", "model", "source", "target", "k", "recal"]).agg(
    ece=("ece", "mean"), ece_lo=("ece", q(0.025)), ece_hi=("ece", q(0.975)),
    sens=("sensitivity", "mean"), sens_lo=("sensitivity", q(0.025)), sens_hi=("sensitivity", q(0.975)),
    spec=("specificity", "mean"), spec_lo=("specificity", q(0.025)), spec_hi=("specificity", q(0.975)),
    mae_bc=("mae_bias_corrected", "mean"), mae_bc_lo=("mae_bias_corrected", q(0.025)), mae_bc_hi=("mae_bias_corrected", q(0.975)),
    n_draws=("draw", "size")).reset_index()
S.to_csv(os.path.join(OUT, "fewshot.csv"), index=False)
pd.set_option("display.width", 250)
print(S[(S.model == "logreg") & S.features.isin(["colour", "dinov2"])].round(3).to_string())
