"""Eyes-defy baselines: within-site CV and cross-site transfer (Italy <-> India), plan v1.1 sections 5-6.
Features: (a) colour statistics of palpebral conjunctiva pixels; (b) frozen DINOv2 ViT-S/14 embedding of ROI crop;
(c) age + sex only (demographic comparator). Hyperparameters fixed a priori (no tuning anywhere).
Outputs results/eda_baselines/{features_*.npy, preds.csv, metrics.csv, site_prediction.json}"""
import os, sys, json, warnings
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.imio import read_cutout, roi_crop
from conj.features import colour_features
from conj.embed import load_backbone
from conj.metrics import classification_metrics, regression_metrics, threshold_for_sensitivity, sens_spec, bootstrap
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
warnings.filterwarnings("ignore"); torch.set_num_threads(4)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/eda_baselines"); os.makedirs(OUT, exist_ok=True)
NB = int(os.environ.get("NBOOT", 2000)); SEEDS = range(5)
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); M = M[M.analysable].reset_index(drop=True)
y = M.y_bin.values.astype(int); hb = M.hb.values.astype(float); dom = M.domain.values

# ---- features (cached) ----
fc = os.path.join(OUT, "features_colour.npy")
if not os.path.exists(fc):
    Xc = []
    for p in M.path_mask_palp:
        rgb, fg = read_cutout(p); Xc.append(colour_features(arr=rgb, mask=fg))
    np.save(fc, np.array(Xc))
fd = os.path.join(OUT, "features_dinov2.npy")
if not os.path.exists(fd):
    m, tf = load_backbone("vit_small_patch14_dinov2.lvd142m")
    with torch.no_grad():
        Xd = np.concatenate([m(torch.stack([tf(roi_crop(p)) for p in M.path_mask_palp[i:i + 16]])).numpy() for i in range(0, len(M), 16)])
    np.save(fd, Xd)
AS = np.c_[M.age.values.astype(float), (M.sex == "F").astype(float).values]
FEATS = {"colour": np.load(fc), "dinov2": np.load(fd), "age_sex": AS,
         "colour+age_sex": np.c_[np.load(fc), AS], "dinov2+age_sex": np.c_[np.load(fd), AS]}  # combined arms: post hoc (lab log)
CLF = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
       "lightgbm": lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=10, verbose=-1, n_jobs=4)}
REG = {"colour": 1.0, "dinov2": 10.0, "age_sex": 1.0, "colour+age_sex": 1.0, "dinov2+age_sex": 10.0}
COMBOS = [("colour", "logreg"), ("colour", "lightgbm"), ("dinov2", "logreg"), ("age_sex", "logreg"), ("colour+age_sex", "logreg"), ("dinov2+age_sex", "logreg")]

def within_oof(X, yy, hh, mk, ralpha):
    """Mean out-of-fold prediction over 5 seeds of stratified 5-fold CV (1 image per subject)."""
    P, H = np.zeros(len(yy)), np.zeros(len(yy))
    for s in SEEDS:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, yy):
            P[te] += mk().fit(X[tr], yy[tr]).predict_proba(X[te])[:, 1] / len(SEEDS)
            H[te] += make_pipeline(StandardScaler(), Ridge(alpha=ralpha)).fit(X[tr], hh[tr]).predict(X[te]) / len(SEEDS)
    return P, H

def cmet(yy, pp, thr):
    out = classification_metrics(yy, pp)
    s, sp = sens_spec(yy, pp, thr); out.update(sensitivity=s, specificity=sp); return out

rows, preds = [], []
for fname, mname in COMBOS:
    X = FEATS[fname]; oof = {}
    for d in ["EDA-IT", "EDA-IN"]:
        i = dom == d
        oof[d] = within_oof(X[i], y[i], hb[i], CLF[mname], REG[fname])
    for src, tgt in [("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN"), ("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
        i_s, i_t = dom == src, dom == tgt
        thr = threshold_for_sensitivity(y[i_s], oof[src][0], 0.90)   # operating point fixed on SOURCE OOF only
        if src == tgt:
            p, h = oof[tgt]
        else:
            p = CLF[mname]().fit(X[i_s], y[i_s]).predict_proba(X[i_t])[:, 1]
            h = make_pipeline(StandardScaler(), Ridge(alpha=REG[fname])).fit(X[i_s], hb[i_s]).predict(X[i_t])
        yt, ht = y[i_t], hb[i_t]; pw, hw = oof[tgt]
        def f(yy, pp, hh, hp, pw_, hw_):
            a = cmet(yy, pp, thr); r = regression_metrics(hh, hp)
            out = {**a, **r}
            if src != tgt:
                b = classification_metrics(yy, pw_); rw = regression_metrics(hh, hw_)
                out.update(gap_auroc=a["auroc"] - b["auroc"], gap_mae=r["mae"] - rw["mae"])
            return out
        ci = bootstrap(f, yt, p, ht, h, pw, hw, n_boot=NB, seed=0)
        row = dict(features=fname, model=mname, source=src, target=tgt, setting="within" if src == tgt else "transfer",
                   n_target=int(i_t.sum()), n_target_anemic=int(yt.sum()), threshold=thr)
        for k, (pt, lo, hi) in ci.items(): row.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(row)
        preds.append(pd.DataFrame(dict(subject_id=M.subject_id[i_t].values, sex=M.sex[i_t].values, age=M.age[i_t].values,
                                       y_bin=yt, hb=ht, pred_prob=p, pred_hb=h, features=fname, model=mname, source=src, target=tgt)))
    print(fname, mname, "done", flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "metrics.csv"), index=False)
pd.concat(preds).to_csv(os.path.join(OUT, "preds.csv"), index=False)
# ---- site-predictability control ----
site = (dom == "EDA-IN").astype(int); sp = {}
for fname in ["colour", "dinov2", "age_sex"]:
    P = np.zeros(len(site))
    for s in SEEDS:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(FEATS[fname], site):
            P[te] += CLF["logreg"]().fit(FEATS[fname][tr], site[tr]).predict_proba(FEATS[fname][te])[:, 1] / len(SEEDS)
    ci = bootstrap(lambda a, b: {"auroc": roc_auc_score(a, b)}, site, P, n_boot=NB)
    sp[fname] = dict(zip(["auroc", "lo", "hi"], ci["auroc"]))
json.dump(sp, open(os.path.join(OUT, "site_prediction.json"), "w"), indent=1)
mb = []
for src, tgt in [("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
    mu = hb[dom == src].mean(); ht = hb[dom == tgt]
    ci = bootstrap(lambda h: {"mae": float(np.mean(np.abs(h - mu)))}, ht, n_boot=NB)
    mb.append(dict(source=src, target=tgt, predictor="source-mean Hb", mae=ci["mae"][0], mae_lo=ci["mae"][1], mae_hi=ci["mae"][2]))
pd.DataFrame(mb).to_csv(os.path.join(OUT, "mean_predictor_mae.csv"), index=False); print(pd.DataFrame(mb).round(3).to_string())
cols = ["features", "model", "source", "target", "n_target", "n_target_anemic", "auroc", "auroc_lo", "auroc_hi", "sensitivity", "specificity", "ece", "cal_slope", "mae", "mae_lo", "mae_hi", "loa_low", "loa_high", "gap_auroc", "gap_auroc_lo", "gap_auroc_hi"]
pd.set_option("display.width", 250); print(R[[c for c in cols if c in R]].round(3).to_string()); print("site prediction AUROC:", json.dumps(sp))
