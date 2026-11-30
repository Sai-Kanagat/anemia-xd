"""Extends the GH leakage audit to frozen DINOv2 / ImageNet-CNN embeddings + linear probe.
Requires results/ghana_audit/file_groups.csv from script 01."""
import argparse, json, os, sys, warnings
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.embed import load_backbone, embed_paths
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore"); torch.set_num_threads(8); torch.manual_seed(0)
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--backbones", default="vit_small_patch14_dinov2.lvd142m,resnet50.a1_in1k"); args = ap.parse_args()
G = pd.read_csv(os.path.join(args.out, "file_groups.csv"))
y = G.label.values; grp = G.source_group.values; res = []
for bb in args.backbones.split(","):
    cache = os.path.join(args.out, f"emb_{bb.replace('/', '_')}.npy")
    if os.path.exists(cache): E = np.load(cache)
    else:
        m, tf = load_backbone(bb); E = embed_paths([os.path.join(args.data, f) for f in G.file], m, tf); np.save(cache, E)
    for seed in range(5):
        for scheme in ["image-level", "source-grouped"]:
            cv = StratifiedKFold(5, shuffle=True, random_state=seed) if scheme == "image-level" else StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            for mn, mk in {"linear_probe": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
                           "1-NN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1))}.items():
                oof = np.zeros(len(y))
                for tr, te in cv.split(E, y, grp):
                    oof[te] = mk().fit(E[tr], y[tr]).predict_proba(E[te])[:, 1]
                res.append(dict(backbone=bb, seed=seed, scheme=scheme, model=mn, auroc=roc_auc_score(y, oof)))
    print(bb, "done", flush=True)
R = pd.DataFrame(res); R.to_csv(os.path.join(args.out, "cv_results_deep.csv"), index=False)
print(R.groupby(["backbone", "model", "scheme"]).auroc.agg(["mean", "min", "max"]).round(4).to_string())
