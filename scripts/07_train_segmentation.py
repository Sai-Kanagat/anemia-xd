"""Train/evaluate palpebral conjunctiva segmentation on Eyes-defy (image = full photo rotated 90 deg CW, mask = cut-out alpha/non-white).
Splits: Italy->India, India->Italy (cross-site), and pooled 80/20 by subject (final model saved for SEWA).
Outputs results/segmentation/{metrics.csv, per_image.csv, unet_pooled.pt}"""
import os, sys, time, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as F, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.imio import read_rgb, read_cutout
from conj.seg import UNet, dice_iou
warnings.filterwarnings("ignore"); torch.set_num_threads(int(os.environ.get("THREADS", 6))); torch.manual_seed(0); np.random.seed(0)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/segmentation"); os.makedirs(OUT, exist_ok=True)
H, W = 320, 240; EPOCHS = int(os.environ.get("EPOCHS", 25))
M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); A = pd.read_csv(os.path.join(ROOT, "results/eda_mask_alignment.csv"))
M = M.merge(A, on="subject_id"); M = M[M.palp_mask_ok & (M.align_err < 5)].reset_index(drop=True)
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
cache = os.path.join(OUT, f"cache_{H}x{W}.npz")
if os.path.exists(cache):
    z = np.load(cache); X, Y = z["X"], z["Y"]
else:
    X, Y = [], []
    for r in M.itertuples():
        img = cv2.rotate(read_rgb(r.path_img), cv2.ROTATE_90_CLOCKWISE); _, fg = read_cutout(r.path_mask_palp)
        X.append(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)); Y.append(cv2.resize(fg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST))
    X, Y = np.stack(X), np.stack(Y); np.savez_compressed(cache, X=X, Y=Y)
def tensor(x): return torch.tensor(((x / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2), dtype=torch.float32)
def augment(x, y, rng):
    if rng.random() < 0.5: x, y = x[:, ::-1], y[:, ::-1]
    g = rng.uniform(0.8, 1.2, 3); b = rng.uniform(-20, 20)            # colour/brightness jitter
    x = np.clip(x.astype(float) * g + b, 0, 255)
    return x, y
def train_eval(tr, te, tag, save=None):
    t0 = time.time(); m = UNet(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); rng = np.random.default_rng(0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * int(np.ceil(len(tr) / 8)))
    for ep in range(EPOCHS):
        m.train(); perm = rng.permutation(tr)
        for i in range(0, len(perm), 8):
            b = perm[i:i + 8]; xs, ys = zip(*[augment(X[j], Y[j], rng) for j in b])
            x = tensor(np.stack(xs)); y = torch.tensor(np.stack(ys)[:, None].copy(), dtype=torch.float32)
            lo = m(x); p = torch.sigmoid(lo)
            loss = F.binary_cross_entropy_with_logits(lo, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval(); rows = []
    with torch.no_grad():
        for i in range(0, len(te), 16):
            b = te[i:i + 16]; P = (torch.sigmoid(m(tensor(X[b].astype(float)))) > 0.5).numpy()[:, 0]
            for j, pj in zip(b, P):
                d, iou = dice_iou(pj, Y[j]); rows.append(dict(split=tag, subject_id=M.subject_id[j], domain=M.domain[j], dice=d, iou=iou))
    if save: torch.save(m.state_dict(), save)
    print(tag, f"{time.time()-t0:.0f}s", "median dice", round(np.median([r['dice'] for r in rows]), 3), flush=True)
    return rows
dom = M.domain.values; idx = np.arange(len(M)); rng = np.random.default_rng(0)
te = rng.choice(idx, size=len(idx) // 5, replace=False); tr = np.setdiff1d(idx, te)
SPLITS = [("train Italy, test India", idx[dom == "EDA-IT"], idx[dom == "EDA-IN"], None),
          ("train India, test Italy", idx[dom == "EDA-IN"], idx[dom == "EDA-IT"], None),
          ("pooled 80/20", tr, te, os.path.join(OUT, "unet_pooled.pt"))]
rows = []
for k, (tag, a, b, save) in enumerate(SPLITS):
    part = os.path.join(OUT, f"per_image_split{k}.csv")
    if os.path.exists(part) and (save is None or os.path.exists(save)):
        rows += pd.read_csv(part).to_dict("records"); print(tag, "cached", flush=True); continue
    r = train_eval(a, b, tag, save=save); pd.DataFrame(r).to_csv(part, index=False); rows += r
P = pd.DataFrame(rows); P.to_csv(os.path.join(OUT, "per_image.csv"), index=False)
S = P.groupby("split").agg(n=("dice", "size"), dice_median=("dice", "median"), dice_mean=("dice", "mean"), dice_p10=("dice", lambda s: s.quantile(0.1)),
                           iou_median=("iou", "median"), frac_dice_lt_0p5=("dice", lambda s: (s < 0.5).mean())).reset_index()
S.to_csv(os.path.join(OUT, "metrics.csv"), index=False); print(S.round(3).to_string())
