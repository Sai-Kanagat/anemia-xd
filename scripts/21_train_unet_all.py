"""Train the conjunctiva U-Net on ALL annotated Eyes-defy subjects (mask/photo aligned) and save weights,
for automatic region-of-interest detection on datasets without manual masks (SEWA Rural and later).
Same recipe as scripts/07 and 10. Output: models/unet_eda_all.pt, models/unet_eda_all.json"""
import os, sys, json, time, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from conj.seg import UNet
warnings.filterwarnings("ignore"); torch.set_num_threads(int(os.environ.get("THREADS", 6))); torch.manual_seed(0)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
z = np.load(os.path.join(ROOT, "results/segmentation/cache_320x240.npz")); X, Y = z["X"], z["Y"]
H, W = 320, 240; EPOCHS = int(os.environ.get("EPOCHS", 25))
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
tensor = lambda x: torch.tensor(((x / 255.0 - MEAN) / STD).transpose(0, 3, 1, 2), dtype=torch.float32)
rng = np.random.default_rng(0)
def augment(x, y):
    if rng.random() < 0.5: x, y = x[:, ::-1], y[:, ::-1]
    # wider photometric jitter than scripts/07: target datasets use other phones and ambient light
    g = rng.uniform(0.7, 1.3, 3); b = rng.uniform(-30, 30)
    return np.clip(x.astype(float) * g + b, 0, 255), y
m = UNet(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
idx = np.arange(len(X)); steps = EPOCHS * int(np.ceil(len(idx) / 8))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps); t0 = time.time()
for ep in range(EPOCHS):
    m.train(); perm = rng.permutation(idx)
    for i in range(0, len(perm), 8):
        xs, ys = zip(*[augment(X[j], Y[j]) for j in perm[i:i + 8]])
        x = tensor(np.stack(xs)); t = torch.tensor(np.stack(ys)[:, None].copy(), dtype=torch.float32)
        lo = m(x); p = torch.sigmoid(lo)
        loss = F.binary_cross_entropy_with_logits(lo, t) + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"epoch {ep+1}/{EPOCHS} {time.time()-t0:.0f}s loss {loss.item():.3f}", flush=True)
torch.save(m.state_dict(), os.path.join(ROOT, "models/unet_eda_all.pt"))
json.dump(dict(n_train=int(len(X)), input_hw=[H, W], epochs=EPOCHS, encoder="resnet18.a1_in1k",
               note="input = full photo rotated 90 deg clockwise, resized to 240x320 (WxH), ImageNet-normalised"),
          open(os.path.join(ROOT, "models/unet_eda_all.json"), "w"), indent=1)
print("saved", flush=True)
