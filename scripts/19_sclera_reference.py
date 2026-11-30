"""Sclera-referenced colour normalisation (plan v1.3, post hoc).

Motivation from this study's own results: site is predictable from conjunctiva colour features at AUROC 0.999,
and at 1.000 among non-anaemic subjects only, and neither grey-world nor Reinhard removed it. Those are
statistical normalisations estimated across an image or a cohort. The quantity that relates to haemoglobin is
spectral REFLECTANCE, and measured RGB is reflectance multiplied by illumination, white balance and sensor
response. The sclera is a bright, approximately spectrally flat surface imaged in the SAME photograph, under the
same illumination and the same camera pipeline, as the conjunctiva. Expressing conjunctiva colour relative to
the subject's own sclera is therefore a per-image, physically motivated correction (a von Kries / diagonal
transform with an in-image white reference) rather than a statistical one.

The sclera is not annotated in this dataset. It is estimated from the photograph as the brightest,
least-saturated pixels lying outside the conjunctiva mask. This is an approximation and is reported as such;
subjects whose estimated reference is implausible are flagged, not silently dropped.

Judged on BOTH transfer AUROC and site predictability. A normalisation that does not reduce site predictability
has not removed the site signal.

Outputs results/remediation/{sclera_norm.csv, sclera_site.csv, sclera_reference_quality.csv}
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
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv"))
A = pd.read_csv(os.path.join(ROOT, "results/eda_mask_alignment.csv"))
M = M.merge(A, on="subject_id"); M = M[M.analysable].reset_index(drop=True)
y = M.y_bin.values.astype(int); dom = M.domain.values
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))

CACHE = os.path.join(OUT, "sclera_features.npz")
if os.path.exists(CACHE):
    z = np.load(CACHE); Xs, Xr, Q = z["Xs"], z["Xr"], z["Q"]
    print("cached", Xs.shape, flush=True)
else:
    Xs, Xr, Q = [], [], []
    for r in M.itertuples():
        rgb_cut, fg = read_cutout(r.path_mask_palp)
        img = cv2.rotate(read_rgb(r.path_img), cv2.ROTATE_90_CLOCKWISE)
        img = cv2.resize(img, (fg.shape[1], fg.shape[0]), interpolation=cv2.INTER_AREA)
        aligned = bool(r.align_err < 5)
        # estimate the in-image white reference: bright, low-saturation pixels outside the conjunctiva
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        S, V = hsv[..., 1].astype(float) / 255.0, hsv[..., 2].astype(float) / 255.0
        outside = ~fg if aligned else np.ones(fg.shape, bool)
        cand = outside & (S < 0.35) & (V > np.quantile(V[outside], 0.80)) & (V < 0.99)
        if cand.sum() < 200:                      # fall back to the brightest unsaturated pixels anywhere outside
            cand = outside & (V > np.quantile(V[outside], 0.95)) & (V < 0.99)
        ref = np.median(img[cand].astype(float), axis=0) if cand.sum() >= 50 else np.array([np.nan] * 3)
        ok = bool(np.all(np.isfinite(ref)) and ref.min() > 40)
        Q.append([int(cand.sum()), float(ref[0]) if ok else np.nan, float(ref[1]) if ok else np.nan,
                  float(ref[2]) if ok else np.nan, int(ok), int(aligned)])
        # von Kries diagonal correction of the CUT-OUT using that reference, then the same colour features
        if ok:
            g = ref.mean() / np.clip(ref, 1e-6, None)
            corr = np.clip(rgb_cut.astype(float) * g, 0, 255).astype(np.uint8)
        else:
            corr = rgb_cut
        Xs.append(colour_features(arr=corr, mask=fg))
        # ratio features: conjunctiva channel means divided by the reference, a direct reflectance proxy
        cm = rgb_cut[fg].astype(float).mean(0)
        Xr.append(np.r_[cm / np.clip(ref, 1e-6, None), (cm / np.clip(ref, 1e-6, None))[0] /
                        np.clip((cm / np.clip(ref, 1e-6, None))[1:], 1e-6, None)] if ok else np.full(5, np.nan))
    Xs, Xr, Q = np.array(Xs), np.array(Xr), np.array(Q, float)
    np.savez_compressed(CACHE, Xs=Xs, Xr=Xr, Q=Q)
    print("built", Xs.shape, flush=True)

QD = pd.DataFrame(Q, columns=["n_reference_px", "ref_R", "ref_G", "ref_B", "reference_ok", "mask_aligned"])
QD["subject_id"] = M.subject_id.values; QD["domain"] = dom
QD.to_csv(os.path.join(OUT, "sclera_reference_quality.csv"), index=False)
print("\nreference estimated successfully:", int(QD.reference_ok.sum()), "of", len(QD))
print(QD.groupby("domain")[["n_reference_px", "ref_R", "ref_G", "ref_B", "reference_ok"]].mean().round(1).to_string())

Xc = np.load(os.path.join(ROOT, "results/eda_baselines/features_colour.npy"))
ok = QD.reference_ok.values.astype(bool)
Xr_f = np.where(np.isfinite(Xr), Xr, np.nanmedian(Xr[ok], axis=0))
BANKS = {"colour_uncorrected": Xc, "sclera_von_kries": Xs, "sclera_ratio_only": Xr_f}
IDX = {d: np.where(dom == d)[0] for d in ("EDA-IT", "EDA-IN")}

rows = []
for name, X in BANKS.items():
    for src, tgt in [("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN"), ("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
        i_s, i_t = IDX[src], IDX[tgt]
        P = np.zeros(len(i_s))
        for s in SEEDS:
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[i_s], y[i_s]):
                P[te] += mk().fit(X[i_s][tr], y[i_s][tr]).predict_proba(X[i_s][te])[:, 1] / len(SEEDS)
        thr = threshold_for_sensitivity(y[i_s], P, 0.90)
        p = P if src == tgt else mk().fit(X[i_s], y[i_s]).predict_proba(X[i_t])[:, 1]
        def fn(yy, pp):
            o = classification_metrics(yy, pp); se, sp = sens_spec(yy, pp, thr)
            o.update(sensitivity=se, specificity=sp); return o
        ci = bootstrap(fn, y[i_t], p, n_boot=NB, seed=0)
        r = dict(arm=name, source=src, target=tgt, setting="within" if src == tgt else "transfer",
                 n_features=X.shape[1], n_target=len(i_t))
        for k, (pt, lo, hi) in ci.items(): r.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(r)
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "sclera_norm.csv"), index=False)
pd.set_option("display.width", 250)
print("\n=== C. sclera-referenced colour: anaemia discrimination ===")
print(S[["arm", "source", "target", "setting", "n_features", "auroc", "auroc_lo", "auroc_hi",
         "ece", "cal_slope"]].round(3).to_string(index=False))

site = (dom == "EDA-IN").astype(int); rows = []
for name, X in BANKS.items():
    for subset, m in (("all_subjects", np.ones(len(M), bool)), ("non_anemic_only", y == 0)):
        Xa, sv = X[m], site[m]
        P = np.zeros(len(sv))
        for s in SEEDS:
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xa, sv):
                P[te] += mk().fit(Xa[tr], sv[tr]).predict_proba(Xa[te])[:, 1] / len(SEEDS)
        ci = bootstrap(lambda a, b: {"auroc": roc_auc_score(a, b)}, sv, P, n_boot=NB, seed=0)
        rows.append(dict(arm=name, subset=subset, n=int(m.sum()),
                         auroc=ci["auroc"][0], auroc_lo=ci["auroc"][1], auroc_hi=ci["auroc"][2]))
SS = pd.DataFrame(rows); SS.to_csv(os.path.join(OUT, "sclera_site.csv"), index=False)
print("\n=== C. does it remove the site signal? ===")
print(SS.round(3).to_string(index=False))
