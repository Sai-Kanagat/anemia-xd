"""Fine-tune a timm backbone for binary anemia classification (and optional Hb regression head).
Data come from a manifest CSV with columns: path, subject_id, domain, y_bin, [hb].
CPU-friendly defaults; all randomness seeded."""
import os, random
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from .embed import WEIGHTS_DIR
from .imio import read_pil


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


class ManifestDS(Dataset):
    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = self.tf(read_pil(r.path))
        hb = float(r.hb) if "hb" in r and pd.notna(r.get("hb", np.nan)) else float("nan")
        return x, torch.tensor(float(r.y_bin)), torch.tensor(hb)


def transforms(size=224, train=True, colour_jitter=0.0):
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        aug = [T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15)]
        if colour_jitter > 0: aug.append(T.ColorJitter(colour_jitter, colour_jitter, colour_jitter, 0.02))
        return T.Compose(aug + [T.ToTensor(), norm])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])


def build_model(name, n_out=1):
    local = os.path.join(WEIGHTS_DIR, name + ".safetensors")
    kw = dict(pretrained=True, num_classes=n_out)
    if os.path.exists(local): kw["pretrained_cfg_overlay"] = dict(file=local)
    return timm.create_model(name, **kw)


def fit_predict(train_df, test_df, model_name="resnet18.a1_in1k", epochs=15, lr=3e-4, bs=32, size=224, seed=0, colour_jitter=0.0, threads=8):
    """Train on train_df, return predicted probabilities for test_df (image level)."""
    torch.set_num_threads(threads); seed_all(seed)
    m = build_model(model_name, 1)
    dl = DataLoader(ManifestDS(train_df, transforms(size, True, colour_jitter)), batch_size=bs, shuffle=True, num_workers=0,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl))
    pos = train_df.y_bin.mean(); lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / max(pos, 1e-6)))
    for ep in range(epochs):
        m.train()
        for x, y, _ in dl:
            opt.zero_grad(); loss = lossf(m(x).squeeze(1), y); loss.backward(); opt.step(); sched.step()
    m.eval(); out = []
    with torch.no_grad():
        for x, _, _ in DataLoader(ManifestDS(test_df, transforms(size, False)), batch_size=64):
            out.append(torch.sigmoid(m(x).squeeze(1)).numpy())
    return np.concatenate(out), m
