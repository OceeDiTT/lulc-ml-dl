"""Deep learning for LULC segmentation and bitemporal change detection (PyTorch +
segmentation_models_pytorch). Labels: 0 = unlabelled (ignored), 1..K = classes."""
from __future__ import annotations

import copy
import inspect
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

IGNORE = 255


# --------------------------------------------------------------------------- datasets
def patch_origins(shape, patch, stride, labels=None, min_labelled=0.05, region=None):
    """Top-left corners of patches on a grid. Keep only patches with >= min_labelled labelled
    pixels; `region` is an optional boolean (H, W) mask of allowed patch centres."""
    h, w = shape
    out = []
    for r in range(0, h - patch + 1, stride):
        for c in range(0, w - patch + 1, stride):
            if region is not None and not region[r + patch // 2, c + patch // 2]:
                continue
            if labels is not None and (labels[r:r + patch, c:c + patch] > 0).mean() < min_labelled:
                continue
            out.append((r, c))
    return out


def _augment(arrs, rng):
    k = rng.integers(4)
    flip = rng.random() < 0.5
    res = []
    for a in arrs:
        a = np.rot90(a, k, axes=(-2, -1))
        if flip:
            a = a[..., ::-1]
        res.append(np.ascontiguousarray(a))
    return res


class SegPatchDataset(Dataset):
    """Patches from a (C, H, W) image and (H, W) label raster for semantic segmentation."""

    def __init__(self, image, labels, origins, patch=128, class_values=None, augment=False, seed=0):
        self.image, self.patch, self.origins, self.augment = image, patch, origins, augment
        self.class_values = class_values if class_values is not None else np.unique(labels[labels > 0])
        lut = np.full(max(256, int(labels.max()) + 1), IGNORE, np.int64)
        for i, v in enumerate(self.class_values):
            lut[v] = i
        self.target = lut[labels]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        r, c = self.origins[i]
        p = self.patch
        x = self.image[:, r:r + p, c:c + p]
        y = self.target[r:r + p, c:c + p]
        if self.augment:
            x, y = _augment([x, y], self.rng)
        return torch.from_numpy(x.astype("float32")), torch.from_numpy(y.astype("int64"))


class ChangePatchDataset(Dataset):
    """Bitemporal patches: returns (x_t1, x_t2, y) where y is 0 = no change, 1 = change,
    255 = ignore. `change` raster uses 1 = no change, 2 = change, 0 = unlabelled."""

    def __init__(self, img_t1, img_t2, change, origins, patch=128, augment=False, seed=0):
        self.a, self.b, self.patch, self.origins, self.augment = img_t1, img_t2, patch, origins, augment
        self.target = np.where(change == 0, IGNORE, change.astype(np.int64) - 1)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        r, c = self.origins[i]
        p = self.patch
        a, b, y = (self.a[:, r:r + p, c:c + p], self.b[:, r:r + p, c:c + p], self.target[r:r + p, c:c + p])
        if self.augment:
            a, b, y = _augment([a, b, y], self.rng)
            if self.rng.random() < 0.5:          # temporal swap: change is symmetric
                a, b = b, a
        return (torch.from_numpy(a.astype("float32")), torch.from_numpy(b.astype("float32")),
                torch.from_numpy(y.astype("int64")))


# --------------------------------------------------------------------------- models
def build_seg_model(arch="unet", encoder="resnet34", in_channels=6, n_classes=5, weights="imagenet"):
    """Segmentation model from smp. arch: unet | unetplusplus | deeplabv3plus | fpn | pspnet.
    With in_channels != 3 smp adapts the first conv of pretrained encoders automatically."""
    import segmentation_models_pytorch as smp
    archs = {"unet": smp.Unet, "unetplusplus": smp.UnetPlusPlus, "deeplabv3plus": smp.DeepLabV3Plus,
             "fpn": smp.FPN, "pspnet": smp.PSPNet}
    return archs[arch.lower()](encoder_name=encoder, encoder_weights=weights,
                               in_channels=in_channels, classes=n_classes)


class EarlyFusionCD(nn.Module):
    """FC-EF style (Daudt et al., 2018): concatenate both dates along channels -> U-Net."""

    def __init__(self, encoder="resnet34", in_channels=6, weights="imagenet", arch="unet"):
        super().__init__()
        self.net = build_seg_model(arch, encoder, 2 * in_channels, 2, weights)

    def forward(self, x1, x2):
        return self.net(torch.cat([x1, x2], 1))


class SiamUnetDiff(nn.Module):
    """FC-Siam-diff style (Daudt et al., 2018) with a modern pretrained encoder: a weight-shared
    encoder processes each date, the absolute feature differences feed the U-Net decoder."""

    def __init__(self, encoder="resnet34", in_channels=6, weights="imagenet"):
        super().__init__()
        import segmentation_models_pytorch as smp
        base = smp.Unet(encoder_name=encoder, encoder_weights=weights, in_channels=in_channels, classes=2)
        self.encoder, self.decoder, self.head = base.encoder, base.decoder, base.segmentation_head
        params = inspect.signature(self.decoder.forward).parameters.values()
        self._star = any(p.kind == p.VAR_POSITIONAL for p in params)   # smp <0.4 uses *features

    def forward(self, x1, x2):
        f = [torch.abs(a - b) for a, b in zip(self.encoder(x1), self.encoder(x2))]
        d = self.decoder(*f) if self._star else self.decoder(f)
        return self.head(d)


def build_cd_model(kind="siam_diff", encoder="resnet34", in_channels=6, weights="imagenet"):
    return {"siam_diff": SiamUnetDiff, "early_fusion": EarlyFusionCD}[kind](
        encoder=encoder, in_channels=in_channels, weights=weights)


# --------------------------------------------------------------------------- training
class ComboLoss(nn.Module):
    """Cross-entropy + Dice; robust to class imbalance. `class_weights` optional tensor."""

    def __init__(self, n_classes, class_weights=None, dice_weight=0.5):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE)
        self.dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE)
        self.w = dice_weight

    def forward(self, logits, y):
        return (1 - self.w) * self.ce(logits, y) + self.w * self.dice(logits, y)


def _confusion(pred, y, k):
    m = y != IGNORE
    return torch.bincount(y[m] * k + pred[m], minlength=k * k).reshape(k, k).cpu().numpy()


def _scores(cm):
    tp = np.diag(cm).astype(float)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return {"OA": tp.sum() / max(cm.sum(), 1), "mIoU": iou.mean(), "mF1": f1.mean(), "IoU": iou, "F1": f1}


def _forward(model, batch, device, bitemporal):
    if bitemporal:
        a, b, y = (t.to(device, non_blocking=True) for t in batch)
        return model(a, b), y
    x, y = (t.to(device, non_blocking=True) for t in batch)
    return model(x), y


def train_model(model, train_loader, val_loader, n_classes, epochs=50, lr=1e-3, weight_decay=1e-4,
                device=None, loss_fn=None, bitemporal=False, patience=10, monitor="mIoU",
                save_path=None, amp=True):
    """Generic training loop (AdamW + cosine LR, mixed precision on GPU, early stopping).
    For change detection set bitemporal=True and monitor='F1_change'. Returns (model, history)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    loss_fn = loss_fn or ComboLoss(n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_amp = amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, wait, hist = -1, None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time(); model.train(); tl = 0.0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
                logits, y = _forward(model, batch, device, bitemporal)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * y.shape[0]
        sched.step()
        model.eval(); cm = np.zeros((n_classes, n_classes), np.int64); vl = 0.0
        with torch.no_grad():
            for batch in val_loader:
                logits, y = _forward(model, batch, device, bitemporal)
                vl += loss_fn(logits, y).item() * y.shape[0]
                cm += _confusion(logits.argmax(1), y, n_classes)
        s = _scores(cm)
        s["F1_change"] = s["F1"][1] if n_classes == 2 else np.nan
        row = {"epoch": ep, "train_loss": tl / len(train_loader.dataset), "val_loss": vl / len(val_loader.dataset),
               "val_OA": s["OA"], "val_mIoU": s["mIoU"], "val_mF1": s["mF1"], "val_F1_change": s["F1_change"]}
        hist.append(row)
        score = s[monitor]
        print(f"ep {ep:3d} | train {row['train_loss']:.4f} | val {row['val_loss']:.4f} | "
              f"OA {s['OA']:.3f} | mIoU {s['mIoU']:.3f} | {monitor} {score:.3f} | {time.time()-t0:.0f}s")
        if score > best:
            best, wait, best_state = score, 0, copy.deepcopy(model.state_dict())
            if save_path:
                torch.save(best_state, save_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {ep}; best {monitor} = {best:.3f}")
                break
    model.load_state_dict(best_state)
    import pandas as pd
    return model, pd.DataFrame(hist)


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_tiled(model, images, patch=256, overlap=64, batch_size=8, device=None, n_classes=None):
    """Sliding-window inference with overlapping, distance-weighted blending (removes tile seams).
    `images` is one (C, H, W) array, or a tuple (img_t1, img_t2) for change models.
    Returns per-class probabilities (K, H, W)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    imgs = images if isinstance(images, (tuple, list)) else (images,)
    _, h, w = imgs[0].shape
    stride = patch - overlap
    ph = int(np.ceil(max(h - patch, 0) / stride)) * stride + patch
    pw = int(np.ceil(max(w - patch, 0) / stride)) * stride + patch
    padded = [np.pad(im, ((0, 0), (0, ph - h), (0, pw - w)), mode="reflect") for im in imgs]
    ramp = np.minimum(np.arange(patch) + 1, np.arange(patch)[::-1] + 1).astype("float32")
    wgt = np.minimum.outer(ramp, ramp); wgt /= wgt.max()
    origins = [(r, c) for r in range(0, ph - patch + 1, stride) for c in range(0, pw - patch + 1, stride)]
    acc = None; norm = np.zeros((ph, pw), "float32")
    for i in range(0, len(origins), batch_size):
        chunk = origins[i:i + batch_size]
        xs = [torch.from_numpy(np.stack([p[:, r:r + patch, c:c + patch] for r, c in chunk]).astype("float32")).to(device)
              for p in padded]
        prob = torch.softmax(model(*xs), 1).cpu().numpy()
        if acc is None:
            acc = np.zeros((prob.shape[1], ph, pw), "float32")
        for (r, c), pr in zip(chunk, prob):
            acc[:, r:r + patch, c:c + patch] += pr * wgt
            norm[r:r + patch, c:c + patch] += wgt
    return (acc / np.maximum(norm, 1e-6))[:, :h, :w]


def probs_to_map(prob, class_values, mask=None, nodata=0):
    """Argmax probabilities back to original class codes."""
    out = np.asarray(class_values)[prob.argmax(0)].astype("uint8")
    if mask is not None:
        out[mask] = nodata
    return out
