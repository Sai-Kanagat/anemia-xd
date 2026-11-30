"""Evaluation metrics with subject-level bootstrap CIs."""
import numpy as np
from sklearn.metrics import roc_auc_score


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-mass bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p); bins = np.array_split(order, n_bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def calibration_slope_intercept(y, p, eps=1e-6):
    """Logistic recalibration: logit(P(y=1)) = a + b * logit(p). Ideal a=0, b=1."""
    from sklearn.linear_model import LogisticRegression
    p = np.clip(np.asarray(p, float), eps, 1 - eps); lp = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def threshold_for_sensitivity(y, p, target=0.90):
    """Highest threshold whose sensitivity on (y, p) is >= target. Fit on SOURCE data only."""
    y, p = np.asarray(y), np.asarray(p)
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[max(k, 0)])


def sens_spec(y, p, thr):
    y, pred = np.asarray(y), np.asarray(p) >= thr
    return float(pred[y == 1].mean()), float((~pred[y == 0]).mean())


def bland_altman(hb_true, hb_pred):
    d = np.asarray(hb_pred) - np.asarray(hb_true)
    bias, sd = d.mean(), d.std(ddof=1)
    return dict(bias=float(bias), loa_low=float(bias - 1.96 * sd), loa_high=float(bias + 1.96 * sd))


def classification_metrics(y, p, thr=None):
    out = dict(auroc=float(roc_auc_score(y, p)), ece=ece(y, p), brier=float(np.mean((np.asarray(p) - y) ** 2)))
    a, b = calibration_slope_intercept(y, p); out.update(cal_intercept=a, cal_slope=b)
    if thr is not None:
        s, sp_ = sens_spec(y, p, thr); out.update(sensitivity=s, specificity=sp_, threshold=thr)
    return out


def regression_metrics(t, pr):
    t, pr = np.asarray(t, float), np.asarray(pr, float)
    out = dict(mae=float(np.mean(np.abs(pr - t))), within_1gdl=float(np.mean(np.abs(pr - t) <= 1.0)),
               pearson_r=float(np.corrcoef(t, pr)[0, 1]))
    out.update(bland_altman(t, pr)); return out


def bootstrap(fn, *arrays, groups=None, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap over subjects (groups). fn(*arrays) -> dict of floats.
    Returns {metric: (point, lo, hi)}."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    point = fn(*arrays)
    g = np.arange(len(arrays[0])) if groups is None else np.asarray(groups)
    ug = np.unique(g); idx_by_g = {k: np.where(g == k)[0] for k in ug}
    reps = {k: [] for k in point}
    for _ in range(n_boot):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by_g[k] for k in pick])
        sub = [a[idx] for a in arrays]
        try:
            r = fn(*sub)
        except ValueError:  # e.g. single class in resample
            continue
        for k in point:
            if k in r and r[k] is not None: reps[k].append(r[k])
    return {k: (point[k], float(np.quantile(reps[k], alpha / 2)) if reps[k] else np.nan,
                float(np.quantile(reps[k], 1 - alpha / 2)) if reps[k] else np.nan) for k in point}
