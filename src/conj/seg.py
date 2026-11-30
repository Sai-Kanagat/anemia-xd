"""Small U-Net with a timm ResNet-18 encoder (ImageNet weights from local file) for palpebral conjunctiva segmentation."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from .embed import WEIGHTS_DIR


class UNet(nn.Module):
    def __init__(self, enc="resnet18.a1_in1k"):
        super().__init__()
        local = os.path.join(WEIGHTS_DIR, enc + ".safetensors")
        kw = dict(pretrained=True, features_only=True, out_indices=(0, 1, 2, 3, 4))
        if os.path.exists(local): kw["pretrained_cfg_overlay"] = dict(file=local)
        self.enc = timm.create_model(enc, **kw); ch = self.enc.feature_info.channels()   # [64,64,128,256,512]
        self.dec = nn.ModuleList()
        c_in = ch[-1]
        for c_skip, c_out in zip(ch[-2::-1], (256, 128, 64, 32)):
            self.dec.append(nn.Sequential(nn.Conv2d(c_in + c_skip, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                                          nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)))
            c_in = c_out
        self.head = nn.Conv2d(c_in, 1, 1)

    def forward(self, x):
        f = self.enc(x); y = f[-1]
        for blk, skip in zip(self.dec, f[-2::-1]):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = blk(torch.cat([y, skip], 1))
        return F.interpolate(self.head(y), size=x.shape[-2:], mode="bilinear", align_corners=False)


def dice_iou(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool); inter = (pred & gt).sum()
    return 2 * inter / max(pred.sum() + gt.sum(), 1), inter / max((pred | gt).sum(), 1)
