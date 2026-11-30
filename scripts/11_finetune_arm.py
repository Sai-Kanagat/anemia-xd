"""Fine-tuned CNN arm (plan model M1), reduced per amendment v1.2 item 24.

resnet18.a1_in1k and efficientnet_b0.ra_in1k, full fine-tune at 224 px on the palpebral ROI crop.
ONE fixed recipe, no hyperparameter tuning anywhere: AdamW lr 3e-4, OneCycle, 15 epochs, batch 32,
geometric augmentation, positive-class weighting. Within each site: 5-fold subject-stratified CV, ONE seed.
Each transfer direction: THREE seeds, probabilities averaged over seeds (matching the baseline convention of
averaging out-of-fold predictions over seeds). Classification only; Hb regression is not fine-tuned (compute).

Outputs results/finetune/{metrics.csv, preds.csv, per_seed.csv}
"""
import os, sys, time, warnings
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.imio import roi_crop
from conj.train import build_model, transforms, seed_all
from conj.metrics import classification_metrics, threshold_for_sensitivity, sens_spec, bootstrap
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings("ignore")
THREADS = int(os.environ.get("THREADS", 6)); torch.set_num_threads(THREADS)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/finetune")
os.makedirs(OUT, exist_ok=True)
EPOCHS = int(os.environ.get("EPOCHS", 15)); BS = 32; LR = 3e-4; SIZE = 224; NB = int(os.environ.get("NBOOT", 2000))
ARCHS = ["resnet18.a1_in1k", "efficientnet_b0.ra_in1k"]
TRANSFER_SEEDS = [0, 1, 2]

M = pd.read_csv(os.path.join(ROOT, "results/manifests/EDA.csv")); M = M[M.analysable].reset_index(drop=True)
y = M.y_bin.values.astype(int); dom = M.domain.values
print("n:", {d: int((dom == d).sum()) for d in ("EDA-IT", "EDA-IN")}, "threads", THREADS, flush=True)

class ROIDS(Dataset):
    """ROI crop with the non-conjunctiva background set to black, same input as the frozen DINOv2 arm."""
    def __init__(self, paths, labels, tf): self.paths, self.labels, self.tf = list(paths), list(labels), tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(roi_crop(self.paths[i])), torch.tensor(float(self.labels[i]))

def fit_predict(tr, te, arch, seed):
    seed_all(seed); m = build_model(arch, 1)
    dl = DataLoader(ROIDS(M.path_mask_palp[tr], y[tr], transforms(SIZE, True)), batch_size=BS, shuffle=True,
                    num_workers=0, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(dl))
    pos = float(y[tr].mean()); lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6)))
    for ep in range(EPOCHS):
        m.train()
        for x, t in dl:
            opt.zero_grad(); lossf(m(x).squeeze(1), t).backward(); opt.step(); sched.step()
    m.eval(); out = []
    with torch.no_grad():
        for x, _ in DataLoader(ROIDS(M.path_mask_palp[te], y[te], transforms(SIZE, False)), batch_size=64):
            out.append(torch.sigmoid(m(x).squeeze(1)).numpy())
    return np.concatenate(out)

rows, preds, per_seed = [], [], []
for arch in ARCHS:
    t_arch = time.time(); oof = {}
    for d in ("EDA-IT", "EDA-IN"):                      # within site: 5-fold, ONE seed
        idx = np.where(dom == d)[0]; P = np.zeros(len(idx))
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(idx, y[idx])):
            t0 = time.time(); P[te] = fit_predict(idx[tr], idx[te], arch, seed=0)
            print(f"  {arch} within {d} fold {f} {time.time()-t0:.0f}s", flush=True)
        oof[d] = P
    for src, tgt in [("EDA-IT", "EDA-IT"), ("EDA-IN", "EDA-IN"), ("EDA-IT", "EDA-IN"), ("EDA-IN", "EDA-IT")]:
        i_s, i_t = np.where(dom == src)[0], np.where(dom == tgt)[0]
        thr = threshold_for_sensitivity(y[i_s], oof[src], 0.90)   # operating point from SOURCE out-of-fold only
        if src == tgt:
            p = oof[tgt]
        else:
            ps = []
            for s in TRANSFER_SEEDS:
                t0 = time.time(); pi = fit_predict(i_s, i_t, arch, seed=s); ps.append(pi)
                per_seed.append(dict(arch=arch, source=src, target=tgt, seed=s,
                                     auroc=classification_metrics(y[i_t], pi)["auroc"]))
                print(f"  {arch} {src}->{tgt} seed {s} {time.time()-t0:.0f}s auroc {per_seed[-1]['auroc']:.3f}", flush=True)
            p = np.mean(ps, 0)
        def f(yy, pp, pw_):
            o = classification_metrics(yy, pp); se, sp = sens_spec(yy, pp, thr); o.update(sensitivity=se, specificity=sp)
            if src != tgt: o["gap_auroc"] = o["auroc"] - classification_metrics(yy, pw_)["auroc"]
            return o
        ci = bootstrap(f, y[i_t], p, oof[tgt], n_boot=NB, seed=0)
        row = dict(features=f"finetune_{arch.split('.')[0]}", model="cnn_finetune", source=src, target=tgt,
                   setting="within" if src == tgt else "transfer", n_target=len(i_t),
                   n_target_anemic=int(y[i_t].sum()), threshold=thr)
        for k, (pt, lo, hi) in ci.items(): row.update({k: pt, f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(row)
        preds.append(pd.DataFrame(dict(subject_id=M.subject_id.values[i_t], y_bin=y[i_t], hb=M.hb.values[i_t],
                                       pred_prob=p, features=row["features"], model="cnn_finetune",
                                       source=src, target=tgt)))
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "metrics.csv"), index=False)   # checkpoint each row
        pd.concat(preds).to_csv(os.path.join(OUT, "preds.csv"), index=False)
        pd.DataFrame(per_seed).to_csv(os.path.join(OUT, "per_seed.csv"), index=False)
    print(f"{arch} total {(time.time()-t_arch)/60:.1f} min", flush=True)

R = pd.DataFrame(rows); pd.set_option("display.width", 250)
print(R[["features", "source", "target", "setting", "n_target", "auroc", "auroc_lo", "auroc_hi",
         "sensitivity", "specificity", "ece", "cal_slope", "gap_auroc", "gap_auroc_lo", "gap_auroc_hi"]].round(3).to_string(index=False))
