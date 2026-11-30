"""Leave-one-dataset-out evaluation over any number of cohorts (plan v1.3).

Input: a unified manifest CSV (default results/manifests/unified.csv) with columns
  dataset, subject_id, image_path, mask_path (may be empty), hb, sex, age, pregnant (0/1/blank), trimester
For each held-out dataset D: train on every other dataset, freeze, evaluate once on D.
Outcomes: any anaemia (WHO 2024, pregnancy-aware where recorded) and Hb < 10 g/dL.
Region of interest: manual mask when given, else U-Net (models/unet_eda_all.pt).
Abstention fixed on TRAINING out-of-fold data only: confidence band (sens >= 0.95 / spec >= 0.95) plus an
out-of-distribution gate (Mahalanobis in 10-PC space, 95th percentile of training OOF distance).
Outputs results/lodo/{features.npz, lodo.csv, site.csv}
"""
import os, sys, argparse, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.imio import read_cutout, read_rgb
from conj.features import colour_features
from conj.labels import who2024_threshold
from conj.metrics import ece, calibration_slope_intercept, bootstrap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=os.path.join(ROOT, "results/manifests/unified.csv"))
ap.add_argument("--out", default=os.path.join(ROOT, "results/lodo")); ap.add_argument("--nboot", type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
M = pd.read_csv(a.manifest)
preg = M.get("pregnant", pd.Series([np.nan] * len(M)))
thr = np.array([who2024_threshold(float(ag), s, pregnant=(True if p == 1 else None), trimester=t)
                for ag, s, p, t in zip(M.age, M.sex, preg, M.get("trimester", pd.Series([np.nan] * len(M))))])
hb = M.hb.values.astype(float)
OUT = {"any_anaemia_WHO2024": (hb < thr).astype(int), "Hb_lt_10": (hb < 10).astype(int)}
valid = np.isfinite(hb) & np.isfinite(thr)

_unet = None
def unet_mask(path):
    global _unet
    import torch, cv2
    from conj.seg import UNet
    if _unet is None:
        _unet = UNet(); _unet.load_state_dict(torch.load(os.path.join(ROOT, "models/unet_eda_all.pt"), map_location="cpu")); _unet.eval()
    img = cv2.rotate(read_rgb(path), cv2.ROTATE_90_CLOCKWISE); h0, w0 = img.shape[:2]
    x = cv2.resize(img, (240, 320), interpolation=cv2.INTER_AREA)
    t = torch.tensor(((x / 255.0 - [0.485, 0.456, 0.406]) / np.array([0.229, 0.224, 0.225])).transpose(2, 0, 1)[None], dtype=torch.float32)
    with torch.no_grad(): m = (torch.sigmoid(_unet(t))[0, 0].numpy() > 0.5).astype(np.uint8)
    return img, cv2.resize(m, (w0, h0), interpolation=cv2.INTER_NEAREST).astype(bool)

FEAT = os.path.join(a.out, "features.npz")
if os.path.exists(FEAT) and len(np.load(FEAT)["X"]) == len(M):
    z = np.load(FEAT); X, roi_px = z["X"], z["roi_px"]
else:
    X, roi_px = [], []
    for r in M.itertuples():
        if isinstance(r.mask_path, str) and r.mask_path:
            rgb, fg = read_cutout(r.mask_path)
        else:
            rgb, fg = unet_mask(r.image_path)
        roi_px.append(int(fg.sum()))
        X.append(colour_features(arr=rgb, mask=fg) if fg.sum() >= 50 else np.full(47, np.nan))
    X, roi_px = np.array(X), np.array(roi_px); np.savez_compressed(FEAT, X=X, roi_px=roi_px)
valid &= np.all(np.isfinite(X), axis=1)
print("subjects used per dataset:", M[valid].dataset.value_counts().to_dict(), flush=True)

mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
def ood_fit(Xs):
    sc = StandardScaler().fit(Xs); pca = PCA(n_components=min(10, Xs.shape[1]), random_state=0).fit(sc.transform(Xs))
    Z = pca.transform(sc.transform(Xs)); Ci = np.linalg.inv(np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1])); mu = Z.mean(0)
    def d(Xn):
        Q = pca.transform(sc.transform(Xn)) - mu; return np.sqrt(np.einsum("ij,jk,ik->i", Q, Ci, Q))
    return d
def band(yy, pp):
    pos, neg = np.sort(pp[yy == 1]), np.sort(pp[yy == 0])
    return float(pos[int(np.floor(0.05 * len(pos)))]), float(neg[min(int(np.ceil(0.95 * len(neg))), len(neg) - 1)])
def em_prior(p, pi_s, it=500):
    pi = pi_s
    for _ in range(it):
        q = p * (pi / pi_s); q = q / (q + (1 - p) * ((1 - pi) / (1 - pi_s))); new = q.mean()
        if abs(new - pi) < 1e-9: break
        pi = new
    q = p * (pi / pi_s); return pi, q / (q + (1 - p) * ((1 - pi) / (1 - pi_s)))

rows = []
datasets = sorted(M[valid].dataset.unique())
for oname, Y in OUT.items():
    for held in datasets:
        tr = np.where(valid & (M.dataset != held).values)[0]; te = np.where(valid & (M.dataset == held).values)[0]
        if Y[tr].sum() < 5 or Y[te].sum() < 5 or (1 - Y[te]).sum() < 5:
            rows.append(dict(outcome=oname, held_out=held, n_test=len(te), n_events_test=int(Y[te].sum()), note="too few events")); continue
        P, D = np.zeros(len(tr)), np.zeros(len(tr))
        for s in range(5):
            for i, j in StratifiedKFold(5, shuffle=True, random_state=s).split(X[tr], Y[tr]):
                P[j] += mk().fit(X[tr][i], Y[tr][i]).predict_proba(X[tr][j])[:, 1] / 5
                D[j] += ood_fit(X[tr][i])(X[tr][j]) / 5
        t_lo, t_hi = band(Y[tr], P); d95 = np.quantile(D, 0.95)
        p = mk().fit(X[tr], Y[tr]).predict_proba(X[te])[:, 1]; d = ood_fit(X[tr])(X[te]); y = Y[te]
        pi_em, p_em = em_prior(np.clip(p, 1e-6, 1 - 1e-6), Y[tr].mean())
        ci = bootstrap(lambda yy, pp: {"auroc": roc_auc_score(yy, pp)}, y, p, n_boot=a.nboot, seed=0)["auroc"]
        ci_s, ci_i = calibration_slope_intercept(y, p)[1], calibration_slope_intercept(y, p)[0]
        r = dict(outcome=oname, held_out=held, train_on="+".join(d_ for d_ in datasets if d_ != held), n_test=len(te),
                 n_events_test=int(y.sum()), prevalence_test=round(float(y.mean()), 3),
                 auroc=ci[0], auroc_lo=ci[1], auroc_hi=ci[2], cal_intercept=ci_i, cal_slope=ci_s,
                 ece=ece(y, p), ece_after_label_free_prior=ece(y, p_em), prevalence_em=round(float(pi_em), 3),
                 frac_flagged_ood=float(np.mean(d > d95)), note="")
        for gate, keep in (("band", np.ones(len(y), bool)), ("band_plus_ood", d <= d95)):
            ans = keep & ((p < t_lo) | (p >= t_hi)); call = p >= t_hi
            tp = (ans & call & (y == 1)).sum(); fn = (ans & ~call & (y == 1)).sum()
            tn = (ans & ~call & (y == 0)).sum(); fp = (ans & call & (y == 0)).sum()
            r[f"{gate}_coverage"] = ans.mean()
            r[f"{gate}_sens_answered"] = tp / (tp + fn) if tp + fn else np.nan
            r[f"{gate}_spec_answered"] = tn / (tn + fp) if tn + fp else np.nan
            r[f"{gate}_false_reassurance_per_1000"] = 1000 * fn / len(y)
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, "lodo.csv"), index=False)
pd.set_option("display.width", 260)
cols = ["outcome", "held_out", "n_test", "prevalence_test", "auroc", "auroc_lo", "auroc_hi", "cal_slope",
        "ece", "ece_after_label_free_prior", "frac_flagged_ood", "band_plus_ood_coverage",
        "band_plus_ood_sens_answered", "band_plus_ood_spec_answered", "band_plus_ood_false_reassurance_per_1000"]
print(R[[c for c in cols if c in R]].round(3).to_string(index=False))
if len(datasets) > 1:
    v = np.where(valid)[0]; lab = pd.factorize(M.dataset.values[v])[0]; Pm = np.zeros((len(v), len(datasets)))
    for i, j in StratifiedKFold(5, shuffle=True, random_state=0).split(X[v], lab):
        Pm[j] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[v][i], lab[i]).predict_proba(X[v][j])
    acc = float((Pm.argmax(1) == lab).mean())
    pd.DataFrame([dict(n_datasets=len(datasets), dataset_identification_accuracy=acc,
                       chance=float(np.bincount(lab).max() / len(lab)))]).to_csv(os.path.join(a.out, "site.csv"), index=False)
    print(f"\ndataset identifiable from colour features: accuracy {acc:.3f} (chance {np.bincount(lab).max()/len(lab):.3f})")
