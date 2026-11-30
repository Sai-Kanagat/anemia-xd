"""Subject-grouped CV fine-tuning on one domain (within-domain reference) from a manifest.
Usage: python scripts/03_finetune_cv.py --manifest M.csv --model resnet18.a1_in1k --out results/X --seeds 0 --epochs 15"""
import argparse, os, sys, json, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.train import fit_predict
from conj.metrics import classification_metrics, bootstrap
from sklearn.model_selection import StratifiedGroupKFold
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--model", default="resnet18.a1_in1k")
ap.add_argument("--out", required=True); ap.add_argument("--seeds", default="0"); ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--folds", type=int, default=5); ap.add_argument("--colour_jitter", type=float, default=0.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
df = pd.read_csv(a.manifest); rows = []
for seed in [int(s) for s in a.seeds.split(",")]:
    t0 = time.time(); oof = np.zeros(len(df))
    for k, (tr, te) in enumerate(StratifiedGroupKFold(a.folds, shuffle=True, random_state=seed).split(df, df.y_bin, df.subject_id)):
        oof[te], _ = fit_predict(df.iloc[tr], df.iloc[te], a.model, epochs=a.epochs, seed=seed, colour_jitter=a.colour_jitter)
        print(f"seed {seed} fold {k} done {time.time()-t0:.0f}s", flush=True)
    p = df.assign(pred_prob=oof, seed=seed); p.to_csv(os.path.join(a.out, f"oof_{a.model}_seed{seed}.csv"), index=False)
    subj = p.groupby("subject_id").agg(y=("y_bin", "first"), p=("pred_prob", "mean"))
    ci = bootstrap(lambda y, q: {k: v for k, v in classification_metrics(y, q).items()}, subj.y.values, subj.p.values, n_boot=1000, seed=seed)
    rows.append(dict(model=a.model, seed=seed, n_subjects=len(subj), wall_s=round(time.time() - t0), **{f"{k}": v[0] for k, v in ci.items()},
                     **{f"{k}_lo": v[1] for k, v in ci.items()}, **{f"{k}_hi": v[2] for k, v in ci.items()}))
    print(json.dumps(rows[-1], default=float), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(a.out, f"summary_{a.model}.csv"), index=False)
