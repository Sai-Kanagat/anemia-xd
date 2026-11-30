"""Leakage audit of Mendeley Data record nt7r8hv2pz (Ghana conjunctiva, CC BY 4.0).

Usage: python scripts/01_ghana_leakage_audit.py --data <folder of PNGs> --out results/ghana_audit
Outputs: file_groups.csv, audit_summary.json, cv_results.csv
"""
import argparse, json, os, re, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.dedup import fingerprint, near_dup_groups
from conj.features import colour_features
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=5); args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
fs = sorted(f for f in os.listdir(args.data) if f.lower().endswith(".png"))
rows = []
for f in fs:
    fp = fingerprint(os.path.join(args.data, f))
    m = re.match(r"^(?P<cls>[A-Za-z\-]+?)-(?P<id>\d+)(?P<suf>[A-Za-z]*)", f)
    rows.append(dict(file=f, label=0 if f.lower().startswith("non") else 1,
                     filename_id=(re.sub(r"-?con.*", "", m["cls"].lower()) + "-" + m["id"] + m["suf"]) if m else None,
                     **{k: v for k, v in fp.items() if k != "hist"}, _hist=fp["hist"]))
G = pd.DataFrame(rows)
G["exact_group"] = G.groupby("key").ngroup()
G["source_group"] = near_dup_groups(G.key, np.stack(G._hist), G.nfg, l1_thr=0.05)
eg = G.groupby("key").agg(n=("file", "size"), labs=("label", "nunique"), fid=("filename_id", "nunique"))
summary = dict(
    n_files=len(G), n_byte_identical_extra_copies=int(len(G) - G.file_sha.nunique()),
    n_pixel_identical_extra_copies=int(len(G) - G.pix_sha.nunique()),
    n_filename_ids=int(G.filename_id.nunique()), n_dihedral_invariant_sources=int(G.key.nunique()),
    n_near_dup_sources_l1_0p05=int(G.source_group.nunique()),
    copies_per_source_distribution={int(k): int(v) for k, v in eg.n.value_counts().sort_index().items()},
    sources_with_conflicting_labels=int((eg.labs > 1).sum()),
    sources_filed_under_multiple_ids=int((eg.fid > 1).sum()),
    source_label_counts={int(k): int(v) for k, v in G.drop_duplicates("key").label.value_counts().items()},
    file_label_counts={int(k): int(v) for k, v in G.label.value_counts().items()},
)
X = np.stack([colour_features(os.path.join(args.data, f)) for f in G.file]); y = G.label.values; grp = G.source_group.values
models = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
          "1-NN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
          "lightgbm": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=4)}
res, contam = [], []
for seed in range(args.seeds):
    for scheme in ["image-level", "source-grouped"]:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed) if scheme == "image-level" else StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        splits = list(cv.split(X, y, grp))
        if scheme == "image-level":
            contam += [float(np.mean(np.isin(grp[te], grp[tr]))) for tr, te in splits]
        for mn, mk in models.items():
            oof = np.zeros(len(y))
            for tr, te in splits:
                oof[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            res.append(dict(seed=seed, scheme=scheme, model=mn, auroc=roc_auc_score(y, oof)))
R = pd.DataFrame(res); R.to_csv(os.path.join(args.out, "cv_results.csv"), index=False)
summary["image_level_test_files_with_source_in_train_mean"] = float(np.mean(contam))
summary["image_level_test_files_with_source_in_train_min"] = float(np.min(contam))
summary["cv_auroc"] = R.groupby(["model", "scheme"]).auroc.agg(["mean", "min", "max"]).round(4).reset_index().to_dict("records")
G.drop(columns=["_hist"]).to_csv(os.path.join(args.out, "file_groups.csv"), index=False)
json.dump(summary, open(os.path.join(args.out, "audit_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=1))
