"""Residual duplication in the Ghana leakage audit (plan v1.2 amendment item 20, post hoc).

The audit grouped 4,262 files into 514 dihedral-invariant "sources". Those sources may still contain the same
child more than once (both eyes, or a repeat visit), which a file-level audit cannot detect without identifiers.
Two bounds are computed here:
  (a) the dataset's own filename stem (for example "anemic-001") gives 473 identifiers, fewer than 514 sources,
      so grouping by stem is strictly more conservative than grouping by source;
  (b) nearest-neighbour cosine similarity BETWEEN distinct sources in DINOv2 space, to count sources that are
      near-duplicates of each other.
Grouped cross-validated AUROC is then recomputed under each grouping. A lower value under the stricter grouping
means the audit's own grouped estimate is still optimistic.

Outputs results/ghana_audit/residual_duplication.csv and .json
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..")); OUT = os.path.join(ROOT, "results/ghana_audit")
G = pd.read_csv(os.path.join(OUT, "file_groups.csv"))
E = np.load(os.path.join(OUT, "emb_vit_small_patch14_dinov2.lvd142m.npy"))
assert len(E) == len(G), f"embedding/file mismatch {len(E)} vs {len(G)}"
y = G.label.values.astype(int)
print("files", len(G), "filename stems", G.filename_id.nunique(),
      "dihedral sources", G.source_group.nunique(), flush=True)

# (b) between-source nearest neighbours in DINOv2 space, one representative per source
rep = G.groupby("source_group").head(1).index.values
Z = E[rep] / (np.linalg.norm(E[rep], axis=1, keepdims=True) + 1e-9)
S = Z @ Z.T; np.fill_diagonal(S, -1.0)
nn = S.max(1)
pairs = {f"n_source_pairs_cos_ge_{t}": int((np.triu(S, 1) >= t).sum()) for t in (0.99, 0.97, 0.95, 0.90)}
near = {f"n_sources_with_a_neighbour_ge_{t}": int((nn >= t).sum()) for t in (0.99, 0.97, 0.95, 0.90)}
print("between-source NN cosine: median", round(float(np.median(nn)), 3), "max", round(float(nn.max()), 3), flush=True)

# grouped CV AUROC under each grouping
rows = []
for gname, groups in (("file_level_no_grouping", np.arange(len(G))),
                      ("dihedral_source_group", G.source_group.values),
                      ("filename_stem_stricter", pd.factorize(G.filename_id)[0])):
    aus = []
    for seed in range(5):
        P = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(E, y, groups):
            P[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(E[tr], y[tr]).predict_proba(E[te])[:, 1]
        aus.append(roc_auc_score(y, P))
    rows.append(dict(grouping=gname, n_groups=int(pd.Series(groups).nunique()),
                     auroc_mean=float(np.mean(aus)), auroc_sd=float(np.std(aus, ddof=1)),
                     auroc_min=float(np.min(aus)), auroc_max=float(np.max(aus)), n_seeds=5))
    print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "residual_duplication.csv"), index=False)
json.dump({"n_files": int(len(G)), "n_filename_stems": int(G.filename_id.nunique()),
           "n_dihedral_sources": int(G.source_group.nunique()),
           "between_source_nn_cosine_median": float(np.median(nn)),
           "between_source_nn_cosine_max": float(nn.max()), **pairs, **near,
           "model": "frozen DINOv2 ViT-S/14 linear probe, 5 seeds of 5-fold stratified grouped CV"},
          open(os.path.join(OUT, "residual_duplication.json"), "w"), indent=1)
print("\n", R.round(3).to_string(index=False))
print(json.dumps({**pairs, **near}, indent=1))
