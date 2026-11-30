"""Build manifest for Eyes-defy-anemia (Kaggle CC BY copy), with integrity scan and WHO 2024 labels.
Outputs results/manifests/EDA.csv, results/eda_integrity.csv, results/label_mapping_EDA.csv"""
import os, sys, hashlib
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.labels import who2024_threshold, anemic
from conj.imio import read_rgb
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = os.path.join(ROOT, "data/raw/eyes_defy_anemia_kaggle/dataset anemia")
rows, integ = [], []
for country, code in [("Italy", "EDA-IT"), ("India", "EDA-IN")]:
    x = pd.read_excel(os.path.join(D, country, f"{country}.xlsx"))
    for _, r in x.iterrows():
        n = int(r.Number); fd = os.path.join(D, country, str(n)); files = sorted(os.listdir(fd))
        def pick(suffix):
            c = [f for f in files if f.endswith(suffix) and "(1)" not in f]
            if suffix == "_palpebral.png": c = [f for f in c if not f.endswith("_forniceal_palpebral.png")]
            return os.path.join(fd, c[0]) if c else None
        paths = dict(img=next((os.path.join(fd, f) for f in files if f.lower().endswith(".jpg")), None),
                     mask_palp=pick("_palpebral.png"), mask_forn_palp=pick("_forniceal_palpebral.png"), mask_forn=pick("_forniceal.png"))
        for k, p in list(paths.items()):
            ok, sha, size = False, None, None
            if p:
                try:
                    a = read_rgb(p); ok = True; size = a.shape[:2]
                    sha = hashlib.sha256(a.tobytes()).hexdigest()
                except Exception:
                    ok = False
            integ.append(dict(domain=code, number=n, kind=k, path=p, readable=ok, pix_sha=sha, size=size))
            if not ok: paths[k] = None
        hb = pd.to_numeric(str(r.Hgb).replace(",", "."), errors="coerce")
        note = " | ".join(str(v) for v in r.iloc[4:].values if pd.notna(v) and str(v).strip())
        rows.append(dict(domain=code, subject_id=f"{code}-{n:03d}", number=n, hb=hb, sex=str(r.Gender).strip(), age=r.Age,
                         note=note, late_forniceal_segmentation=("segmentare" in note), **{f"path_{k}": v for k, v in paths.items()}))
M = pd.DataFrame(rows)
M["who_threshold"] = [who2024_threshold(a, s) for a, s in zip(M.age, M.sex)]
M["y_bin"] = anemic(M.hb.values.astype(float), M.who_threshold.values.astype(float))
M["path"] = M.path_mask_palp
os.makedirs(os.path.join(ROOT, "results/manifests"), exist_ok=True)
M.to_csv(os.path.join(ROOT, "results/manifests/EDA.csv"), index=False)
I = pd.DataFrame(integ); I.to_csv(os.path.join(ROOT, "results/eda_integrity.csv"), index=False)
lm = M.groupby(["domain", "sex", "who_threshold"]).agg(n=("subject_id", "size"), n_anemic=("y_bin", "sum"), n_hb_missing=("hb", lambda s: s.isna().sum())).reset_index()
lm["rule"] = "WHO 2024 non-pregnant adult: Hb < threshold (g/dL); pregnancy unknown"
lm.to_csv(os.path.join(ROOT, "results/label_mapping_EDA.csv"), index=False)
print("unreadable files:"); print(I[~I.readable & I.path.notna()][["domain", "number", "kind"]].to_string())
print("missing files:", I[I.path.isna()].groupby(["domain", "kind"]).size().to_dict())
print(lm.to_string())
print("subjects with Hb:", int(M.hb.notna().sum()), "| palpebral mask usable:", int(M.path_mask_palp.notna().sum()),
      "| analysable (Hb + palp mask):", int((M.hb.notna() & M.path_mask_palp.notna()).sum()))
print(M.groupby("domain").hb.describe().round(2).to_string())
