"""Deployment-realistic region of interest (plan v1.2 amendment item 12, post hoc).

Every executed result so far uses the dataset's MANUAL conjunctiva mask, which does not exist at deployment.
Here the U-Net is trained on the SOURCE cohort only, applied to the TARGET cohort photographs, and the same
colour-feature transfer evaluation is repeated with the predicted region of interest. Manual-mask and
predicted-mask features are both computed at the SAME 320x240 grid, so the comparison isolates the cost of
automatic ROI detection and not a change of resolution.

Outputs results/predicted_roi/{metrics.csv, per_subject.csv, dice_target.csv, pred_masks_<dir>.npz}
"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as F, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.seg import UNet, dice_iou
from conj.features import colour_features
from conj.metrics import classification_metrics, regression_metrics, threshold_for_sensitivity, sens_spec, bootstrap
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
THREADS = int(os.environ.get("THREADS", 6)); torch.set_num_threads(THREADS)
torch.manual_seed(0); np.random.seed(0)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SEG = os.path.join(ROOT, "results/segmentation"); OUT = os.path.join(ROOT, "results/predicted_roi"); os.makedirs(OUT, exist_ok=True)
H, W = 320, 240; EPOCHS = int(os.environ.get("EPOCHS", 25)); NB = int(os.environ.get("NBOOT", 2000))

# Same subject subset as scripts/07: valid palpebral mask and mask/photo alignment error < 5 px
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv"))
A = pd.read_csv(os.path.join(ROOT, "results/eda_mask_alignment.csv"))
M = M.merge(A, on="subject_id"); M = M[M.palp_mask_ok & (M.align_err < 5)].reset_index(drop=True)
z = np.load(os.path.join(SEG, f"cache_{H}x{W}.npz")); X, Y = z["X"], z["Y"]
assert len(X) == len(M), f"cache/manifest mismatch {len(X)} vs {len(M)}"
M = M[M.analysable].copy()
keep = M.index.values; M = M.reset_index(drop=True)
X, Y = X[keep], Y[keep]
y = M.y_bin.values.astype(int); hb = M.hb.values.astype(float); dom = M.domain.values
print("subjects used:", {d: int((dom == d).sum()) for d in ("EDA-IT", "EDA-IN")}, flush=True)

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
def tensor(x): return torch.tensor(((x / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2), dtype=torch.float32)
def augment(x, yy, rng):
    if rng.random() < 0.5: x, yy = x[:, ::-1], yy[:, ::-1]
    g = rng.uniform(0.8, 1.2, 3); b = rng.uniform(-20, 20)
    return np.clip(x.astype(float) * g + b, 0, 255), yy

def train_unet(tr_idx, tag):
    """Train the U-Net on tr_idx only. Identical recipe to scripts/07."""
    t0 = time.time(); m = UNet()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); rng = np.random.default_rng(0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * int(np.ceil(len(tr_idx) / 8)))
    for ep in range(EPOCHS):
        m.train(); perm = rng.permutation(tr_idx)
        for i in range(0, len(perm), 8):
            b = perm[i:i + 8]; xs, ys = zip(*[augment(X[j], Y[j], rng) for j in b])
            x = tensor(np.stack(xs)); t = torch.tensor(np.stack(ys)[:, None].copy(), dtype=torch.float32)
            lo = m(x); p = torch.sigmoid(lo)
            loss = F.binary_cross_entropy_with_logits(lo, t) + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"  unet[{tag}] trained on {len(tr_idx)} in {time.time()-t0:.0f}s", flush=True)
    return m.eval()

@torch.no_grad()
def predict_masks(m, idx):
    out = np.zeros((len(idx), H, W), bool)
    for i in range(0, len(idx), 16):
        b = idx[i:i + 16]
        out[i:i + len(b)] = (torch.sigmoid(m(tensor(X[b].astype(float)))) > 0.5).numpy()[:, 0]
    return out

def feats(idx, masks):
    """Colour features on the 320x240 grid using the given boolean masks (one row per subject)."""
    V = []
    for k, j in enumerate(idx):
        fg = masks[k]
        if fg.sum() < 50:               # degenerate prediction: fall back to whole frame, flagged by roi_px
            fg = np.ones((H, W), bool)
        V.append(colour_features(arr=X[j], mask=fg))
    return np.array(V)

rows, per_subj, dice_rows = [], [], []
for src, tgt in [("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
    i_s, i_t = np.where(dom == src)[0], np.where(dom == tgt)[0]
    tag = f"{src}_to_{tgt}"
    npz = os.path.join(OUT, f"pred_masks_{tag}.npz")
    if os.path.exists(npz):
        Pm = np.load(npz)["masks"]; print(tag, "masks cached", flush=True)
    else:
        m = train_unet(i_s, tag); Pm = predict_masks(m, i_t)
        np.savez_compressed(npz, masks=Pm, subject_id=M.subject_id.values[i_t])
    # segmentation quality on the target, for the record
    for k, j in enumerate(i_t):
        d, iou = dice_iou(Pm[k], Y[j])
        dice_rows.append(dict(direction=tag, subject_id=M.subject_id[j], domain=tgt, dice=d, iou=iou,
                              pred_px=int(Pm[k].sum()), true_px=int(Y[j].sum())))
    # features at matched 320x240 resolution
    Xs = feats(i_s, Y[i_s])                 # source: manual masks (annotations exist for training data)
    Xt_man = feats(i_t, Y[i_t])             # target: manual mask  (idealised)
    Xt_prd = feats(i_t, Pm)                 # target: U-Net mask   (deployment-realistic)
    # source out-of-fold predictions, to fix the operating point on the source only
    oofP = np.zeros(len(i_s)); oofH = np.zeros(len(i_s))
    for s in range(5):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xs, y[i_s]):
            oofP[te] += make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs[tr], y[i_s][tr]).predict_proba(Xs[te])[:, 1] / 5
            oofH[te] += make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xs[tr], hb[i_s][tr]).predict(Xs[te]) / 5
    thr = threshold_for_sensitivity(y[i_s], oofP, 0.90)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(Xs, y[i_s])
    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xs, hb[i_s])
    for roi, Xt in (("manual_mask", Xt_man), ("unet_predicted_mask", Xt_prd)):
        p = clf.predict_proba(Xt)[:, 1]; h = reg.predict(Xt)
        def f(yy, pp, hh, hp):
            o = classification_metrics(yy, pp); r = regression_metrics(hh, hp)
            se, sp = sens_spec(yy, pp, thr); o.update(sensitivity=se, specificity=sp); return {**o, **r}
        ci = bootstrap(f, y[i_t], p, hb[i_t], h, n_boot=NB, seed=0)
        row = dict(source=src, target=tgt, roi=roi, n_target=len(i_t), n_target_anemic=int(y[i_t].sum()), threshold=thr,
                   resolution=f"{H}x{W}")
        for k, (pt, lo, hi) in ci.items(): row.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(row)
        per_subj.append(pd.DataFrame(dict(subject_id=M.subject_id.values[i_t], direction=tag, roi=roi,
                                          y_bin=y[i_t], hb=hb[i_t], pred_prob=p, pred_hb=h)))
    print(tag, "done", flush=True)

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "metrics.csv"), index=False)
pd.concat(per_subj).to_csv(os.path.join(OUT, "per_subject.csv"), index=False)
D = pd.DataFrame(dice_rows); D.to_csv(os.path.join(OUT, "dice_target.csv"), index=False)
print(D.groupby("direction").dice.describe()[["count", "mean", "50%", "min"]].round(3).to_string())
pd.set_option("display.width", 250)
print(R[["source", "target", "roi", "n_target", "auroc", "auroc_lo", "auroc_hi", "sensitivity", "specificity",
         "ece", "cal_slope", "mae", "mae_lo", "mae_hi"]].round(3).to_string(index=False))
