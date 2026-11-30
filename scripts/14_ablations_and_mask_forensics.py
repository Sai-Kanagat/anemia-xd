"""RQ3 ablations, refined site-predictability control, quantified mask-convention error, and a ViT-B/14 probe.
Plan v1.2 amendment items 5, 6, 15, 16, 23.

Item 5/6 (pre-specified): ROI-only vs whole image; colour-normalisation arms (none, grey-world, Reinhard to a
  SOURCE-derived reference). Each arm is judged on BOTH transfer AUROC and site predictability: an arm that does
  not reduce site predictability has not removed the site signal.
Item 15 (post hoc): site predictability re-estimated within NON-ANEMIC subjects only, and after normalisation.
Item 16 (post hoc): the naive white-background foreground rule run end to end against the alpha-aware rule.
Item 23: frozen DINOv2 ViT-B/14 linear probe, replacing the dropped full ViT fine-tune.

Outputs results/ablations/{transfer_by_arm.csv, site_predictability.csv, mask_forensics.csv}
"""
import os, sys, warnings
import numpy as np, pandas as pd, cv2, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.imio import read_cutout, read_rgb, roi_crop
from conj.features import colour_features
from conj.colour_norm import grey_world, reinhard
from conj.embed import load_backbone
from conj.metrics import classification_metrics, regression_metrics, threshold_for_sensitivity, sens_spec, bootstrap
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore"); torch.set_num_threads(int(os.environ.get("THREADS", 2)))
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/ablations")
os.makedirs(OUT, exist_ok=True); NB = int(os.environ.get("NBOOT", 2000)); SEEDS = range(5)
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); M = M[M.analysable].reset_index(drop=True)
y = M.y_bin.values.astype(int); hb = M.hb.values.astype(float); dom = M.domain.values
IT, IN = np.where(dom == "EDA-IT")[0], np.where(dom == "EDA-IN")[0]; IDX = {"EDA-IT": IT, "EDA-IN": IN}
mkc = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
mkr = lambda a=1.0: make_pipeline(StandardScaler(), Ridge(alpha=a))

CACHE = os.path.join(OUT, "feature_banks.npz")
if os.path.exists(CACHE):
    z = np.load(CACHE); BANK = {k: z[k] for k in z.files}
    print("feature banks cached:", list(BANK), flush=True)
else:
    cut = [read_cutout(p) for p in M.path_mask_palp]
    def lab_ref(idx):
        px = np.concatenate([cv2.cvtColor(cut[i][0], cv2.COLOR_RGB2LAB).astype(float)[cut[i][1]] for i in idx])
        return px.mean(0), px.std(0)
    REF = {d: lab_ref(IDX[d]) for d in IDX}
    bank = {}
    bank["roi_none"] = np.array([colour_features(arr=r, mask=f) for r, f in cut])
    bank["roi_greyworld"] = np.array([colour_features(arr=grey_world(r, mask=f), mask=f) for r, f in cut])
    for d in IDX:
        mu, sd = REF[d]
        bank[f"roi_reinhard_ref_{d}"] = np.array([colour_features(arr=reinhard(r, mu, sd, mask=f), mask=f) for r, f in cut])
    full = []
    for r in M.itertuples():
        _, fg = read_cutout(r.path_mask_palp)
        img = cv2.resize(cv2.rotate(read_rgb(r.path_img), cv2.ROTATE_90_CLOCKWISE), (fg.shape[1], fg.shape[0]),
                         interpolation=cv2.INTER_AREA)
        full.append(colour_features(arr=img, mask=np.ones(img.shape[:2], bool)))
    bank["whole_image_none"] = np.array(full)
    naive = []
    for p in M.path_mask_palp:
        a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if a.dtype == np.uint16: a = (a // 257).astype(np.uint8)
        if a.ndim == 2: a = np.stack([a] * 3, -1)
        rgb = np.ascontiguousarray(a[..., :3][..., ::-1])
        naive.append(colour_features(arr=rgb, mask=(rgb.min(-1) < 250)))
    bank["roi_naive_white_bg_rule"] = np.array(naive)
    mdl, tf = load_backbone("vit_base_patch14_dinov2.lvd142m")
    with torch.no_grad():
        bank["dinov2_vitb"] = np.concatenate([mdl(torch.stack([tf(roi_crop(p)) for p in M.path_mask_palp[i:i + 8]])).numpy()
                                              for i in range(0, len(M), 8)])
    np.savez_compressed(CACHE, **bank); BANK = bank
    print("feature banks built:", {k: v.shape for k, v in bank.items()}, flush=True)

def arm_features(arm, src):
    return BANK[f"roi_reinhard_ref_{src}"] if arm == "roi_reinhard" else BANK[arm]

ARMS = ["roi_none", "roi_greyworld", "roi_reinhard", "whole_image_none", "roi_naive_white_bg_rule", "dinov2_vitb"]

def oof(X, idx, ralpha=1.0):
    P, H = np.zeros(len(idx)), np.zeros(len(idx))
    for s in SEEDS:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[idx], y[idx]):
            P[te] += mkc().fit(X[idx][tr], y[idx][tr]).predict_proba(X[idx][te])[:, 1] / len(SEEDS)
            H[te] += mkr(ralpha).fit(X[idx][tr], hb[idx][tr]).predict(X[idx][te]) / len(SEEDS)
    return P, H

rows = []
for arm in ARMS:
    ra = 10.0 if arm == "dinov2_vitb" else 1.0
    for src, tgt in [("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN"), ("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
        X = arm_features(arm, src); i_s, i_t = IDX[src], IDX[tgt]
        Po, Ho = oof(X, i_s, ra)
        thr = threshold_for_sensitivity(y[i_s], Po, 0.90)
        if src == tgt:
            p, h = Po, Ho
        else:
            p = mkc().fit(X[i_s], y[i_s]).predict_proba(X[i_t])[:, 1]
            h = mkr(ra).fit(X[i_s], hb[i_s]).predict(X[i_t])
        def fn(yy, pp, hh, hp):
            o = classification_metrics(yy, pp); se, sp = sens_spec(yy, pp, thr)
            o.update(sensitivity=se, specificity=sp)
            return {**o, **{k: v for k, v in regression_metrics(hh, hp).items() if k in ("mae", "within_1gdl", "bias")}}
        ci = bootstrap(fn, y[i_t], p, hb[i_t], h, n_boot=NB, seed=0)
        r = dict(arm=arm, source=src, target=tgt, setting="within" if src == tgt else "transfer",
                 n_target=len(i_t), n_features=X.shape[1], threshold=thr)
        for k, (pt, lo, hi) in ci.items(): r.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(r)
    print("arm done:", arm, flush=True)
A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, "transfer_by_arm.csv"), index=False)
pd.set_option("display.width", 260)
print("\n=== items 5, 16, 23: arms, within site and transfer ===")
print(A[["arm", "source", "target", "setting", "n_features", "auroc", "auroc_lo", "auroc_hi",
         "sensitivity", "specificity", "ece", "cal_slope", "mae"]].round(3).to_string(index=False))

site = (dom == "EDA-IN").astype(int); rows = []
for arm in ARMS:
    for subset, mask in (("all_subjects", np.ones(len(M), bool)), ("non_anemic_only", y == 0)):
        X = arm_features(arm, "EDA-IT")[mask]; sv = site[mask]
        if sv.sum() < 5 or (1 - sv).sum() < 5: continue
        Pp = np.zeros(len(sv))
        for s in SEEDS:
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, sv):
                Pp[te] += mkc().fit(X[tr], sv[tr]).predict_proba(X[te])[:, 1] / len(SEEDS)
        ci = bootstrap(lambda a, b: {"auroc": roc_auc_score(a, b)}, sv, Pp, n_boot=NB, seed=0)
        rows.append(dict(arm=arm, subset=subset, n=int(mask.sum()), n_india=int(sv.sum()),
                         auroc=ci["auroc"][0], auroc_lo=ci["auroc"][1], auroc_hi=ci["auroc"][2]))
SP = pd.DataFrame(rows); SP.to_csv(os.path.join(OUT, "site_predictability.csv"), index=False)
print("\n=== item 15: predicting SITE from the same features ===")
print(SP.round(3).to_string(index=False))

mf = A[A.arm.isin(["roi_none", "roi_naive_white_bg_rule"])].pivot_table(
    index=["source", "target", "setting"], columns="arm", values=["auroc", "mae"]).reset_index()
mf.columns = ["_".join([c for c in col if c]).strip() for col in mf.columns.values]
mf["delta_auroc_naive_minus_correct"] = mf["auroc_roi_naive_white_bg_rule"] - mf["auroc_roi_none"]
mf["delta_mae_naive_minus_correct"] = mf["mae_roi_naive_white_bg_rule"] - mf["mae_roi_none"]
conv = M.palp_bg_mode.value_counts().to_dict()
mf["n_alpha_convention"] = int(conv.get("alpha", 0)); mf["n_white_convention"] = int(conv.get("white", 0))
mf.to_csv(os.path.join(OUT, "mask_forensics.csv"), index=False)
print("\n=== item 16: naive white-background rule vs corrected alpha-aware rule ===")
print("mask conventions among analysable subjects:", conv)
print(mf.round(3).to_string(index=False))
