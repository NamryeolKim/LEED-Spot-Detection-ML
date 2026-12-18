#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LEED ML Learner V4.3 -- KeypointNetV4, canonical 512.

Requires Python 3.10+, PyTorch (CUDA build for GPU), numpy, opencv-python,
scipy, matplotlib and tkinter. Run: python leed_train_spot_keypoint_v4_3_canonical_512_gui.py

V7.2 metadata (or spots CSV) supplies original subpixel x/y and heatmap_sigma.
Training: unit-peak Gaussian targets, valid-mask focal loss, configurable
hard-negative mining. SNR is diagnostic only. No symmetry loss.
Validation: one-to-one spot matching, micro precision/recall/F1, localization
RMSE for matched spots, and SNR-stratified recall. Test split never used.
Each selected dataset trains a new independent model with the same seed.
Last and requested epoch checkpoints support exact epoch-boundary continuation.
Best exports are inference-only, compatible with the unchanged KeypointNetV4.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import queue
import random
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

# Required by deterministic CUDA matrix operations on supported versions.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import cv2
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from scipy.optimize import linear_sum_assignment
except ImportError as exc:
    raise SystemExit(
        f"Required dependency missing: {exc}. Install numpy, opencv-python, "
        "scipy, matplotlib and an appropriate PyTorch build."
    ) from exc

def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
    path = str(path)
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, img):
    path = str(path)
    ext = Path(path).suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except Exception:
        return False


def percentile_normalize(img, mask):
    img = img.astype(np.float32)
    valid = (mask > 0) & np.isfinite(img)
    vals = img[valid]
    if vals.size < 10:
        vals = img[np.isfinite(img)]
    if vals.size < 10:
        return np.zeros_like(img, np.float32)
    lo, hi = np.percentile(vals, [1.0, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((img - lo) / (hi - lo), 0, 1)
    out[mask <= 0] = 0
    return out.astype(np.float32)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


MODEL_INPUT_SIZE = 512


class KeypointNetV4(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = ConvBlock(1, 32)
        self.e2 = ConvBlock(32, 64)
        self.e3 = ConvBlock(64, 96)
        self.pool = nn.MaxPool2d(2)

        self.mid = ConvBlock(96, 128)

        self.u3 = nn.ConvTranspose2d(128, 96, 2, 2)
        self.d3 = ConvBlock(192, 96)

        self.u2 = nn.ConvTranspose2d(96, 64, 2, 2)
        self.d2 = ConvBlock(128, 64)

        self.head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )
        # CenterNet-style prior: start with low positive probability (~0.1)
        nn.init.constant_(self.head[-1].bias, -2.19)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        m = self.mid(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(m), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        out = self.head(d2)
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out



def canonicalize_center_heatmap(hm, mask, threshold=0.18,
                                min_distance=5, sigma=2.5,
                                max_centers=300):
    """
    Convert an existing soft synthetic heatmap into a clean CenterNet target.

    Why:
    The generator may place a Gaussian at a subpixel coordinate, so the maximum
    pixel value is often < 1.0. The previous V4 loss treated only target>=0.99
    as positive, which could produce no positive pixels for many real targets.
    Here we explicitly find each target peak and redraw it at an integer center,
    guaranteeing peak value == 1.0.
    """
    hmap = hm.astype(np.float32)
    valid = mask > 0
    hmap[~valid] = 0

    local = hmap >= cv2.dilate(hmap, np.ones((3, 3), np.uint8))
    cand = local & valid & (hmap >= threshold)

    ys, xs = np.nonzero(cand)
    if len(xs) == 0:
        return np.zeros_like(hmap, np.float32)

    scores = hmap[ys, xs]
    order = np.argsort(scores)[::-1]

    centers = []
    min_d2 = float(min_distance * min_distance)

    for ii in order:
        x = int(xs[ii])
        y = int(ys[ii])
        if any((x-px)**2 + (y-py)**2 < min_d2 for px, py in centers):
            continue
        centers.append((x, y))
        if len(centers) >= max_centers:
            break

    out = np.zeros_like(hmap, np.float32)
    R = int(max(3, math.ceil(4*sigma)))

    for x, y in centers:
        x1, x2 = max(0, x-R), min(out.shape[1], x+R+1)
        y1, y2 = max(0, y-R), min(out.shape[0], y+R+1)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        g = np.exp(-0.5 * (((xx-x)/sigma)**2 + ((yy-y)/sigma)**2)).astype(np.float32)
        out[y1:y2, x1:x2] = np.maximum(out[y1:y2, x1:x2], g)

    out[~valid] = 0
    return out


@torch.no_grad()
def decode_peaks(prob_map, mask_map, threshold=0.35, min_distance=6, max_peaks=1500):
    p = prob_map.copy()
    p[mask_map <= 0] = 0
    local_max = p.astype(np.float32) >= cv2.dilate(p.astype(np.float32), np.ones((3, 3), np.uint8))
    cand = local_max & (p >= threshold) & (mask_map > 0)

    ys, xs = np.nonzero(cand)
    if len(xs) == 0:
        return []

    scores = p[ys, xs]
    order = np.argsort(-scores, kind="stable")
    selected = []
    # Spatial grid makes NMS fast even for low-threshold, noisy maps.
    cell_size = max(1, int(min_distance))
    cells = {}
    min_d2 = float(min_distance * min_distance)

    for ii in order:
        x = float(xs[ii])
        y = float(ys[ii])
        s = float(scores[ii])

        gx, gy = int(x)//cell_size, int(y)//cell_size
        if any((x-px)**2+(y-py)**2 < min_d2
               for a in range(gx-2,gx+3) for b in range(gy-2,gy+3)
               for px,py in cells.get((a,b), ())):
            continue

        x0 = int(round(x))
        y0 = int(round(y))
        x1, x2 = max(0, x0 - 2), min(p.shape[1], x0 + 3)
        y1, y2 = max(0, y0 - 2), min(p.shape[0], y0 + 3)
        patch = p[y1:y2, x1:x2]
        yy, xx = np.mgrid[y1:y2, x1:x2]
        w = np.clip(patch - threshold, 0, None)
        sw = w.sum()
        if sw > 1e-6:
            xr = float((xx * w).sum() / sw)
            yr = float((yy * w).sum() / sw)
        else:
            xr, yr = x, y

        selected.append((xr, yr, s))
        cells.setdefault((int(xr)//cell_size,int(yr)//cell_size),[]).append((xr,yr))
        if len(selected) >= max_peaks:
            break

    return selected



VERSION = "V4.3"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SNR_BINS = ("lt1", "1to3", "3to5", "ge5", "unknown")
DEFAULTS = {
    "epochs": 50, "batch_size": 2, "learning_rate": 2e-4,
    "weight_decay": 1e-4, "focal_alpha": 2.0, "focal_beta": 4.0,
    "neg_pos_ratio": 40, "metric_threshold": 0.30, "match_radius": 6.0,
    "peak_min_distance": 6, "max_peaks": 1500, "workers": 0, "seed": 42,
    "early_stopping": 0, "lr_patience": 3, "min_delta": 1e-4,
    "grad_clip": 5.0, "save_epochs": "10,20,50", "device": "Auto",
    "geometry_augmentation": True, "intensity_augmentation": True,
    "mixed_precision": True, "deterministic": True, "strict_metadata": True,
}
INT_FIELDS = {"epochs","batch_size","neg_pos_ratio","peak_min_distance","max_peaks",
              "workers","seed","early_stopping","lr_patience"}
FLOAT_FIELDS = {"learning_rate","weight_decay","focal_alpha","focal_beta",
                "metric_threshold","match_radius","min_delta","grad_clip"}
BOOL_FIELDS = {"geometry_augmentation","intensity_augmentation","mixed_precision",
               "deterministic","strict_metadata"}


def resolve_dataset_root(selected_path):
    p = Path(selected_path).expanduser().resolve()
    for candidate in (p, *list(p.parents)[:3]):
        if all((candidate / split / sub).is_dir()
               for split in ("train", "val") for sub in ("images", "masks")):
            return candidate
    raise ValueError(f"train/val images 및 masks 폴더가 필요합니다: {p}")


def read_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    if fields is None:
        if not rows:
            return
        fields = list(rows[0])
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def save_torch(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def optional_number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def read_spots(meta_path, csv_path):
    """Prefer generator metadata JSON. CSV is an explicit equivalent fallback."""
    if meta_path.is_file():
        meta = read_json(meta_path)
        rows = meta.get("spots")
        if not isinstance(rows, list):
            raise ValueError(f"metadata spots 목록이 없거나 잘못되었습니다: {meta_path}")
        source = meta_path
    elif csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not {"x", "y", "heatmap_sigma"}.issubset(reader.fieldnames or []):
                raise ValueError(f"x/y/heatmap_sigma 열 누락: {csv_path}")
            rows = list(reader)
        source = csv_path
    else:
        return None
    spots = []
    for i, row in enumerate(rows):
        try:
            x, y, sigma = (float(row[k]) for k in ("x", "y", "heatmap_sigma"))
        except (TypeError, ValueError, KeyError) as e:
            raise ValueError(f"GT #{i}: x/y/heatmap_sigma 파싱 실패: {source}") from e
        if not all(map(math.isfinite, (x, y, sigma))) or not (0 < sigma <= 30):
            raise ValueError(f"GT #{i}: 잘못된 좌표 또는 heatmap_sigma: {source}")
        snr = optional_number(row.get("snr_peak_estimate"))
        if snr < 0:
            snr = float("nan")
        spots.append((x, y, sigma, snr))
    return np.asarray(spots, dtype=np.float64).reshape(-1, 4)


def make_target(spots, mask):
    """Preserve subpixel Gaussian shape and individual sigma, with a unit
    value at the nearest valid grid point for CenterNet's positive criterion.
    Exact floating-point coordinates are retained separately for evaluation.
    """
    h, w = mask.shape
    target = np.zeros((h, w), np.float32)
    for x, y, sigma, _snr in spots:
        ix, iy = int(round(x)), int(round(y))
        if not (0 <= ix < w and 0 <= iy < h and mask[iy, ix] > 0):
            raise ValueError(f"GT center ({x:.3f}, {y:.3f}) outside valid mask")
        r = int(max(4, math.ceil(4 * sigma)))
        x1, x2 = max(0, ix-r), min(w, ix+r+1)
        y1, y2 = max(0, iy-r), min(h, iy+r+1)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        # Subtraction before division avoids underflow for narrow Gaussians.
        d2 = (xx-x)**2 + (yy-y)**2
        center_d2 = (ix-x)**2 + (iy-y)**2
        patch = np.exp(-0.5 * np.maximum(d2-center_d2, 0) / sigma**2).astype(np.float32)
        # Ties at a half pixel must not create extra positives.
        np.minimum(patch, 0.998, out=patch)
        patch[iy-y1, ix-x1] = 1.0
        region = target[y1:y2, x1:x2]
        np.maximum(region, patch, out=region)
    target[mask <= 0] = 0
    return target


def geometry_augment(image, target, mask, spots, rng):
    """Apply exactly the same D4 transform to images, labels and coordinates."""
    spots = spots.copy()
    n = image.shape[0]
    if rng.random() < 0.5:
        image, target, mask = [np.fliplr(a) for a in (image, target, mask)]
        spots[:, 0] = n - 1 - spots[:, 0]
    if rng.random() < 0.5:
        image, target, mask = [np.flipud(a) for a in (image, target, mask)]
        spots[:, 1] = n - 1 - spots[:, 1]
    k = int(rng.integers(0, 4))
    for _ in range(k):
        x, y = spots[:, 0].copy(), spots[:, 1].copy()
        spots[:, 0], spots[:, 1] = y, n - 1 - x
    if k:
        image, target, mask = [np.rot90(a, k) for a in (image, target, mask)]
    return image.copy(), target.copy(), mask.copy(), spots


def intensity_augment(image, mask, rng):
    if rng.random() < 0.7:
        image = np.power(np.clip(image, 0, 1), rng.uniform(0.8, 1.25))
    if rng.random() < 0.7:
        image = np.clip(image * rng.uniform(0.88, 1.15) + rng.uniform(-0.05, 0.05), 0, 1)
    if rng.random() < 0.4:
        image = np.clip(image + rng.normal(0, rng.uniform(0.003, 0.02), image.shape), 0, 1)
    if rng.random() < 0.25:
        image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), float(rng.uniform(0.3, 1.0)))
    image = image.astype(np.float32)
    image[mask <= 0] = 0
    return image


def files_by_stem(folder):
    if not folder.is_dir():
        return {}
    result = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in EXTS and p.is_file():
            if p.stem in result:
                raise ValueError(f"Duplicate stem: {p}")
            result[p.stem] = p
    return result


class LEEDKeypointDataset(Dataset):
    def __init__(self, root, split="train", *, geometry=False, intensity=False,
                 seed=42, strict_metadata=True):
        self.root = resolve_dataset_root(root)
        self.split = split
        self.geometry = bool(geometry and split == "train")
        self.intensity = bool(intensity and split == "train")
        self.seed = int(seed)
        self.epoch = 0
        folder = self.root / split
        images, masks, heatmaps = [files_by_stem(folder / d)
                                  for d in ("images", "masks", "heatmaps")]
        if not images or set(images) != set(masks):
            raise ValueError(f"images/masks 불일치 또는 빈 split: {folder}")
        self.samples = []
        self.legacy_count = 0
        for stem, ip in images.items():
            mp = masks[stem]
            hp = heatmaps.get(stem)
            jp, cp = folder / "metadata" / (stem + ".json"), folder / "spots" / (stem + ".csv")
            # Detect missing metadata up front, even on lazy image loading.
            label_path = jp if jp.is_file() else cp if cp.is_file() else None
            if label_path is None:
                if strict_metadata or hp is None:
                    raise ValueError(f"GT metadata/CSV 누락: {ip}")
                self.legacy_count += 1
                label_path = hp
            self.samples.append((stem, ip, mp, hp, jp, cp, label_path))
        self.samples.sort(key=lambda row: row[0])

    def __len__(self):
        return len(self.samples)

    def fingerprint(self):
        """Hash only actual training/evaluation inputs, independent of location."""
        h = hashlib.sha256()
        for stem, ip, mp, hp, jp, cp, label_path in self.samples:
            h.update((stem + "\n").encode("utf-8"))
            for path in (ip, mp, label_path):
                fh = hashlib.sha256()
                with path.open("rb") as f:
                    while chunk := f.read(1024 * 1024):
                        fh.update(chunk)
                h.update(fh.digest())
        return h.hexdigest()

    def __getitem__(self, idx):
        stem, ip, mp, hp, jp, cp, _ = self.samples[idx]
        image, mask = imread_unicode(ip), imread_unicode(mp)
        if image is None or mask is None or image.shape != mask.shape:
            raise ValueError(f"이미지/마스크 읽기 또는 shape 오류: {ip}")
        spots = read_spots(jp, cp)
        size = MODEL_INPUT_SIZE
        if spots is not None:
            # V7.2 metadata is already in canonical 512x512 coordinates.
            # Reject shape errors rather than silently shifting exact GT.
            if image.shape != (size, size):
                raise ValueError(f"metadata 데이터셋은 512×512여야 합니다: {ip}")
            mask = (mask > 127).astype(np.float32)
            target = make_target(spots, mask)
        else:
            hm = imread_unicode(hp)
            if hm is None or hm.shape != image.shape:
                raise ValueError(f"Legacy heatmap shape 오류: {hp}")
            if image.shape != (size, size):
                image = cv2.resize(image, (size,size), interpolation=cv2.INTER_AREA)
                hm = cv2.resize(hm, (size,size), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (size,size), interpolation=cv2.INTER_NEAREST)
            mask = (mask > 127).astype(np.float32)
            target = canonicalize_center_heatmap(hm.astype(np.float32)/255, mask)
            yy, xx = np.nonzero(target >= 0.999)
            spots = np.column_stack((xx, yy, np.full(len(xx), 2.5),
                                     np.full(len(xx), np.nan))).astype(np.float64)
        if not mask.any():
            raise ValueError(f"빈 usable mask: {mp}")
        image = percentile_normalize(image, mask)
        # Sample-specific, epoch-specific RNG makes augmentation independent of
        # dataloader worker scheduling and reproducible after resume.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, idx]))
        if self.geometry:
            image, target, mask, spots = geometry_augment(image, target, mask, spots, rng)
        if self.intensity:
            image = intensity_augment(image, mask, rng)
        tensors = [torch.from_numpy(np.ascontiguousarray(a[None], dtype=np.float32))
                   for a in (image, target, mask)]
        return (*tensors, stem, spots)


def collate_samples(batch):
    image, target, mask = [torch.stack([b[i] for b in batch]) for i in range(3)]
    return image, target, mask, [b[3] for b in batch], [b[4] for b in batch]


def heatmap_focal_loss(logits, target, mask, alpha=2.0, beta=4.0, neg_pos_ratio=40):
    """Focal loss in float32, including under CUDA AMP."""
    logits = logits.float()
    target = target.float()
    prob = torch.sigmoid(logits)
    valid = mask > 0.5
    pos = (target >= 0.999) & valid
    neg = (target < 0.999) & valid
    # softplus is numerically stable at very large absolute logits.
    pos_term = F.softplus(-logits) * (1 - prob)**alpha
    neg_term = F.softplus(logits) * prob**alpha * (1-target)**beta
    losses = []
    for b in range(logits.shape[0]):
        p = pos_term[b][pos[b]]
        n = neg_term[b][neg[b]]
        np_ = p.numel()
        if np_:
            count = min(n.numel(), neg_pos_ratio * np_)
            hard = torch.topk(n, count).values.sum() if count else logits[b].sum()*0
            losses.append((p.sum() + hard) / np_)
        else:
            count = min(n.numel(), 256)
            losses.append(torch.topk(n, count).values.mean() if count else logits[b].sum()*0)
    return torch.stack(losses).mean()


def snr_bin(value):
    if not math.isfinite(value):
        return "unknown"
    if value < 1: return "lt1"
    if value < 3: return "1to3"
    if value < 5: return "3to5"
    return "ge5"


def match_spots(pred, gt, radius):
    """Maximum-cardinality one-to-one assignment, then minimum distance.
    The penalty for out-of-radius edges exceeds every possible valid total.
    """
    if not len(pred) or not len(gt):
        return []
    pred_xy = np.asarray(pred, dtype=np.float64)[:, :2]
    gt_xy = np.asarray(gt, dtype=np.float64)[:, :2]
    dist = np.linalg.norm(pred_xy[:, None, :] - gt_xy[None, :, :], axis=2)
    penalty = (min(len(pred), len(gt)) + 1) * (radius + 1)
    r, c = linear_sum_assignment(np.where(dist <= radius, dist, penalty))
    return [(int(i), int(j), float(dist[i, j])) for i,j in zip(r,c) if dist[i,j] <= radius]


class SpotMetrics:
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.sum_d2 = 0.
        self.snr = {b: [0,0] for b in SNR_BINS}

    def add(self, pred, gt, radius):
        matches = match_spots(pred, gt, radius)
        self.tp += len(matches)
        self.fp += len(pred) - len(matches)
        self.fn += len(gt) - len(matches)
        self.sum_d2 += sum(d*d for _,_,d in matches)
        hit = {j for _,j,_ in matches}
        for i, spot in enumerate(gt):
            b = snr_bin(float(spot[3]))
            self.snr[b][0] += int(i in hit)
            self.snr[b][1] += 1

    def result(self):
        p = self.tp / max(self.tp+self.fp, 1)
        r = self.tp / max(self.tp+self.fn, 1)
        f = 2*p*r/(p+r) if p+r else 0.
        # None means not defined; CSV leaves it blank instead of false zero.
        return {"val_precision": p, "val_recall": r, "val_f1": f,
                "val_tp": self.tp, "val_fp": self.fp, "val_fn": self.fn,
                "val_localization_rmse_px": math.sqrt(self.sum_d2/self.tp) if self.tp else None}

    def snr_result(self, epoch):
        return [{"epoch": epoch, "snr_bin": b, "matched_gt": hit, "total_gt": total,
                 "recall": hit/total if total else None}
                for b, (hit,total) in self.snr.items()]


def validate_config(raw):
    cfg = dict(DEFAULTS)
    cfg.update({k: raw[k] for k in DEFAULTS if k in raw})
    for k in INT_FIELDS:
        v = cfg[k]
        if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()):
            raise ValueError(f"{k}: integer required")
        cfg[k] = int(v)
    for k in FLOAT_FIELDS:
        cfg[k] = float(cfg[k])
        if not math.isfinite(cfg[k]):
            raise ValueError(f"{k}: finite value required")
    for k in BOOL_FIELDS:
        if not isinstance(cfg[k], bool):
            raise ValueError(f"{k}: boolean required")
    for k in ("epochs","batch_size","neg_pos_ratio","peak_min_distance","max_peaks"):
        if cfg[k] < 1:
            raise ValueError(f"{k} must be >= 1")
    for k in ("workers","early_stopping","lr_patience","weight_decay","focal_alpha",
              "focal_beta","grad_clip","min_delta"):
        if cfg[k] < 0:
            raise ValueError(f"{k} must be >= 0")
    if cfg["learning_rate"] <= 0 or cfg["match_radius"] <= 0:
        raise ValueError("Learning rate / match radius must be positive")
    if not 0 < cfg["metric_threshold"] <= 1 or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("Threshold: (0,1]; Seed: 0~4294967295")
    if cfg["device"] not in ("Auto","CUDA","CPU"):
        raise ValueError("Invalid device")
    raw_epochs = cfg["save_epochs"]
    if isinstance(raw_epochs, list):
        raw_epochs = ",".join(map(str, raw_epochs))
    epochs = sorted({int(x.strip()) for x in str(raw_epochs).replace(";",",").split(",") if x.strip()})
    if any(x < 1 or x > cfg["epochs"] for x in epochs):
        raise ValueError("저장 Epoch는 1~총 Epoch 범위여야 합니다.")
    cfg["save_epochs"] = ",".join(map(str, epochs))
    return cfg


def select_device(name):
    if name == "CUDA" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU/PyTorch를 확인하세요.")
    return torch.device("cuda" if name=="CUDA" or (name=="Auto" and torch.cuda.is_available()) else "cpu")


def configure_determinism(flag):
    # Some CUDA operators (e.g. certain bilinear backward implementations)
    # lack a deterministic kernel. Warn instead of aborting the experiment.
    # This is best-effort determinism, not a cross-platform bitwise guarantee.
    torch.use_deterministic_algorithms(flag, warn_only=True)
    torch.backends.cudnn.deterministic = flag
    torch.backends.cudnn.benchmark = not flag
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = not flag
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = not flag


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    # All augmentation is sample-based, but other RNG consumers are also seeded.
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
    cv2.setNumThreads(0)


def epoch_loader(ds, cfg, device, epoch, shuffle):
    ds.epoch = epoch if shuffle else 0
    generator = torch.Generator().manual_seed(
        (cfg["seed"] + epoch * 1000003 + (0 if shuffle else 999983)) % (2**63))
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=shuffle,
                      num_workers=cfg["workers"], pin_memory=device.type=="cuda",
                      drop_last=False, collate_fn=collate_samples,
                      worker_init_fn=worker_init, generator=generator)


def environment_info(device):
    return {"python": sys.version.split()[0], "torch": str(torch.__version__),
            "numpy": np.__version__, "opencv": cv2.__version__,
            "device": str(device), "gpu": torch.cuda.get_device_name(device)
            if device.type=="cuda" else None, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version()}


def state_cpu(model):
    return {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}


def make_inference_export(record, cfg):
    return {"trainer_version": VERSION, "checkpoint_kind": "inference",
            "model_state_dict": record["weights"], "model_name": "KeypointNetV4",
            "model_input_size": MODEL_INPUT_SIZE,
            "coordinate_system": "screen-square canonical crop",
            "compatible_with": "leed_auto_single_image_analyzer_v4_keypoint.py",
            "epoch": record["epoch"], "val_loss": record["val_loss"],
            "val_f1": record["val_f1"], "config": cfg}


def save_best_exports(out, best, cfg, changed):
    for key in changed:
        record = best[key]
        obj = make_inference_export(record, cfg)
        if key == "loss":
            save_torch(out / "best_val_loss.pt", obj)
            save_torch(out / "best_model.pt", obj)  # original detector filename
        else:
            save_torch(out / "best_f1.pt", obj)


def save_plot(path, history):
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError:
        return
    fig = Figure(figsize=(10, 6), layout="tight")
    FigureCanvasAgg(fig)
    axs = fig.subplots(2, 2)
    e = [r["epoch"] for r in history]
    axs[0,0].plot(e, [r["train_loss"] for r in history], label="Train")
    axs[0,0].plot(e, [r["val_loss"] for r in history], label="Validation")
    axs[0,0].set_ylabel("Focal loss")
    axs[0,0].legend()
    for metric, label in [("val_precision","Precision"),("val_recall","Recall"),("val_f1","F1")]:
        axs[0,1].plot(e, [r[metric] for r in history], label=label)
    axs[0,1].set_ylim(0,1.02)
    axs[0,1].legend()
    axs[1,0].plot(e, [float("nan") if r["val_localization_rmse_px"] is None
                        else r["val_localization_rmse_px"] for r in history])
    axs[1,0].set_ylabel("Matched localization RMSE (px)")
    axs[1,1].plot(e, [r["learning_rate"] for r in history])
    axs[1,1].set_ylabel("Learning rate (next epoch)")
    axs[1,1].set_yscale("log")
    for ax in axs.flat:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
    fig.savefig(path, dpi=140)


@torch.no_grad()
def save_preview(model, dataset, device, path, cfg):
    rows = []
    model.eval()
    for idx in np.linspace(0, len(dataset)-1, min(4,len(dataset)), dtype=int):
        image, target, mask, _, spots = dataset[int(idx)]
        prob = torch.sigmoid(model(image[None].to(device)))[0,0].cpu().numpy()
        pred = decode_peaks(prob, mask[0].numpy(), cfg["metric_threshold"],
                            cfg["peak_min_distance"], cfg["max_peaks"])
        a = cv2.cvtColor((image[0].numpy()*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        b = cv2.cvtColor((target[0].numpy()*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        c = cv2.cvtColor((np.clip(prob,0,1)*mask[0].numpy()*255).astype(np.uint8),
                         cv2.COLOR_GRAY2BGR)
        for x,y,_,_ in spots:
            cv2.circle(a,(round(x),round(y)),5,(0,255,0),1)
        for x,y,_ in pred:
            cv2.circle(a,(round(x),round(y)),3,(0,0,255),1)
        for panel, label in [(a,"GT green / Pred red"),(b,"Target"),(c,"Prediction")]:
            cv2.putText(panel,label,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
        rows.append(np.hstack([a,b,c]))
    if not imwrite_unicode(path,np.vstack(rows)):
        raise IOError(f"Preview save failed: {path}")

class Trainer:
    def __init__(self, cfg, datasets, output_root, events):
        self.cfg = validate_config(cfg)
        self.datasets = datasets
        self.output_root = Path(output_root)
        self.events = events
        self.stop = threading.Event()

    def log(self, text):
        self.events.put(("log", str(text)))

    def request_stop(self):
        self.stop.set()

    def run(self):
        cfg = self.cfg
        device = select_device(cfg["device"])
        configure_determinism(cfg["deterministic"])
        env = environment_info(device)
        self.log(f"Device: {device} | torch={env['torch']} | GPU={env['gpu']}")
        if cfg["deterministic"]:
            self.log("Deterministic best-effort: 미지원 CUDA 연산은 경고가 발생할 수 있습니다.")
        if cfg["mixed_precision"] and device.type != "cuda":
            self.log("Mixed precision은 CUDA에서만 적용합니다.")
        run_id = datetime.now().strftime("learner_v4_3_%Y%m%d_%H%M%S_%f")
        run_dir = self.output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        self.log(f"Output: {run_dir}")
        full_settings = {"trainer_version": VERSION, "config": cfg,
                         "datasets": self.datasets, "output_root": str(self.output_root)}
        write_json(run_dir / "training_settings.json", full_settings)
        write_json(run_dir / "environment.json", env)
        summary = []
        status = "failed"
        try:
            prepared = []
            val_hash0 = None
            for i, row in enumerate(self.datasets, 1):
                if self.stop.is_set():
                    break
                root = resolve_dataset_root(row["root"])
                tr = LEEDKeypointDataset(root, "train", geometry=cfg["geometry_augmentation"],
                    intensity=cfg["intensity_augmentation"], seed=cfg["seed"],
                    strict_metadata=cfg["strict_metadata"])
                va = LEEDKeypointDataset(root, "val", seed=cfg["seed"],
                    strict_metadata=cfg["strict_metadata"])
                self.log(f"[{i}] {root} | train={len(tr):,}, val={len(va):,}")
                if tr.legacy_count or va.legacy_count:
                    self.log(f"  Legacy GT fallback: train={tr.legacy_count}, val={va.legacy_count}; 좌표는 근사값입니다.")
                self.log("  학습/검증 입력 fingerprint 계산 중...")
                hashes = {"train":tr.fingerprint(), "val":va.fingerprint()}
                self.log(f"  val SHA256: {hashes['val'][:16]}...")
                if val_hash0 is None:
                    val_hash0 = hashes["val"]
                elif hashes["val"] != val_hash0:
                    self.log("  주의: 첫 번째 데이터셋과 validation 내용이 다릅니다. 공정한 데이터 크기 비교인지 확인하세요.")
                # Quick data/metadata sanity check before allocating GPU.
                for d in (tr,va):
                    d[0]
                name = f"{i:02d}_{root.name}_train_{len(tr)}"
                prepared.append((i,row,root,tr,va,hashes,name))
            for i,row,root,tr,va,hashes,name in prepared:
                if self.stop.is_set():
                    break
                out = run_dir / name
                out.mkdir()
                self.log(f"===== Dataset {i}/{len(self.datasets)}: {name} =====")
                result = self.train_one(i, row, root, tr, va, hashes, out, device, env)
                summary.append(result)
                write_csv(run_dir / "dataset_summary.csv", summary)
                # Free GPU memory before starting an independent next experiment.
                if device.type=="cuda":
                    torch.cuda.empty_cache()
            status = "stopped" if self.stop.is_set() else "complete"
            return run_dir, status
        finally:
            write_json(run_dir / "run_status.json", {"status": status,
                       "finished_datasets": len(summary), "total_datasets":len(self.datasets)})

    def train_one(self, slot, row, root, train_ds, val_ds, hashes, out, device, env):
        cfg = self.cfg.copy()
        model_cfg = dict(cfg, dataset_root=str(root), output_dir=str(out))
        write_json(out / "training_settings.json", {"trainer_version":VERSION, "config":cfg,
                   "datasets":[row], "output_root":str(self.output_root)})
        write_json(out / "dataset_provenance.json", {"dataset_root":str(root),
                   "train_samples":len(train_ds), "val_samples":len(val_ds),
                   "fingerprints":hashes,
                   "dataset_config":read_json(root/"dataset_config.json") if (root/"dataset_config.json").is_file() else None,
                   "generation_settings":read_json(root.parent/"generation_settings.json")
                      if (root.parent/"generation_settings.json").is_file() else None,
                   "environment":env, "target":"metadata x/y/heatmap_sigma; unit discretized peak",
                   "metrics":"micro, one-to-one maximum cardinality within match_radius; RMSE on matched GT only",
                   "snr_policy":"diagnostic only; no SNR label filtering or loss weighting"})
        seed_all(cfg["seed"])  # Reset initialization for every dataset.
        model = KeypointNetV4().to(device)
        self.log(f"  Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                      weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=cfg["lr_patience"], min_lr=1e-7)
        use_amp = cfg["mixed_precision"] and device.type=="cuda"
        # PyTorch 2.x API; fallback for earlier CUDA AMP interface.
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        history, snr_history = [], []
        best = {"loss":None, "f1":None}
        start_epoch = 1
        early_anchor, stale = float("inf"), 0
        resume = row.get("resume", "").strip()
        if resume:
            ckpt = torch.load(resume, map_location="cpu", weights_only=True)
            if ckpt.get("trainer_version") != VERSION or ckpt.get("checkpoint_kind") != "resume":
                raise ValueError("이어 학습은 V4.3 last_model.pt 또는 epoch_####.pt를 선택하세요. best는 추론용입니다.")
            if ckpt.get("fingerprints") != hashes:
                raise ValueError(f"Checkpoint와 train/val 데이터 내용이 다릅니다: {resume}")
            old = ckpt["config"]
            # Only total target epochs, snapshot list and actual device may change.
            # Device change is supported, but bitwise continuation is not guaranteed.
            allowed = {"epochs","save_epochs","device"}
            changed = [k for k in DEFAULTS if k not in allowed and old.get(k)!=cfg[k]]
            if changed:
                raise ValueError("이어 학습 설정 불일치: "+", ".join(changed))
            start_epoch = int(ckpt["epoch"])+1
            if start_epoch > cfg["epochs"]:
                raise ValueError(f"총 Epoch ({cfg['epochs']})를 checkpoint Epoch ({start_epoch-1})보다 크게 설정하세요.")
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            old_amp = bool(ckpt.get("use_amp"))
            if old_amp and use_amp:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            if old_amp != use_amp or ckpt.get("environment") != env:
                self.log("  주의: 하드웨어/소프트웨어/AMP 환경 변경. 수치적으로 동일한 재현은 보장되지 않습니다.")
            history = ckpt["history"]
            snr_history = ckpt["snr_history"]
            best, early_anchor, stale = ckpt["best_records"], ckpt["early_anchor"], ckpt["stale_epochs"]
            del ckpt
            # Restored historic best weights are carried into the resumed run.
            save_best_exports(out, best, model_cfg, [k for k in best if best[k] is not None])
            write_csv(out/"training_history.csv",history)
            write_csv(out/"validation_snr_recall.csv",snr_history)
            self.log(f"  Resume: Epoch {start_epoch-1} 완료 → {start_epoch}부터 이어서 학습")
            # A finished early-stop run can be resumed intentionally; stopping
            # state is preserved rather than reset, so it must improve again.
        snapshots = {int(x) for x in cfg["save_epochs"].split(",") if x}
        saved = set()
        status = "complete"
        for epoch in range(start_epoch, cfg["epochs"]+1):
            if self.stop.is_set():
                status="stopped"
                break
            # Epoch-based seed means replay after interruption does not require
            # serializing global RNG state; optimizer/scheduler/scaler do resume.
            seed_all((cfg["seed"] + epoch*1000003) % (2**63))
            train_loader = epoch_loader(train_ds,cfg,device,epoch,True)
            val_loader = epoch_loader(val_ds,cfg,device,epoch,False)
            model.train()
            train_sum = 0.
            train_n = 0
            for b, (image,target,mask,_,_) in enumerate(train_loader,1):
                # Stop intentionally takes effect at an epoch boundary only.
                image,target,mask = [a.to(device,non_blocking=True) for a in (image,target,mask)]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=use_amp):
                    logits = model(image)
                loss = heatmap_focal_loss(logits,target,mask,cfg["focal_alpha"],
                                          cfg["focal_beta"],cfg["neg_pos_ratio"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {b}")
                scaler.scale(loss).backward()
                if cfg["grad_clip"]>0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                train_sum += loss.item()*len(image)
                train_n += len(image)
                self.events.put(("progress",slot,len(self.datasets),epoch,cfg["epochs"],b,len(train_loader),"Train"))
            model.eval()
            va_sum = 0.
            va_n = 0
            metrics = SpotMetrics()
            with torch.no_grad():
                for b,(image,target,mask,_,spots) in enumerate(val_loader,1):
                    image,target,mask = [a.to(device,non_blocking=True) for a in (image,target,mask)]
                    logits = model(image)  # Full precision validation
                    loss = heatmap_focal_loss(logits,target,mask,cfg["focal_alpha"],
                                              cfg["focal_beta"],cfg["neg_pos_ratio"])
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
                    va_sum += loss.item()*len(image)
                    va_n += len(image)
                    probs = torch.sigmoid(logits).cpu().numpy()
                    masks = mask.cpu().numpy()
                    for j,gt in enumerate(spots):
                        pred = decode_peaks(probs[j,0],masks[j,0],cfg["metric_threshold"],
                                            cfg["peak_min_distance"],cfg["max_peaks"])
                        metrics.add(pred,gt,cfg["match_radius"])
                    self.events.put(("progress",slot,len(self.datasets),epoch,cfg["epochs"],b,len(val_loader),"Validation"))
            train_loss, val_loss = train_sum/train_n, va_sum/va_n
            scheduler.step(val_loss)
            result = {"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,
                      **metrics.result(),"learning_rate":optimizer.param_groups[0]["lr"]}
            history.append(result)
            snr_history.extend(metrics.snr_result(epoch))
            f1 = result["val_f1"]
            changed = []
            if best["loss"] is None or val_loss < best["loss"]["val_loss"]:
                changed.append("loss")
            if best["f1"] is None or (f1,-val_loss) > (best["f1"]["val_f1"],-best["f1"]["val_loss"]):
                changed.append("f1")
            if changed:
                record = {"epoch":epoch, "val_loss":val_loss, "val_f1":f1, "weights":state_cpu(model)}
                for key in changed:
                    best[key] = record
                save_best_exports(out,best,model_cfg,changed)
            if val_loss < early_anchor - cfg["min_delta"]:
                early_anchor, stale = val_loss, 0
            else:
                stale += 1
            obj = {"trainer_version":VERSION,"checkpoint_kind":"resume",
                   "model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),
                   "scheduler_state_dict":scheduler.state_dict(),"scaler_state_dict":scaler.state_dict(),
                   "model_name":"KeypointNetV4","model_input_size":MODEL_INPUT_SIZE,
                   "coordinate_system":"screen-square canonical crop",
                   "compatible_with":"leed_auto_single_image_analyzer_v4_keypoint.py",
                   "epoch":epoch,"val_loss":val_loss,"val_f1":f1,
                   "config":model_cfg,"history":history,"snr_history":snr_history,
                   "best_records":best,"early_anchor":early_anchor,"stale_epochs":stale,
                   "fingerprints":hashes,"environment":env,"use_amp":use_amp}
            save_torch(out/"last_model.pt",obj)
            if epoch in snapshots:
                name = f"epoch_{epoch:04d}.pt"
                save_torch(out/name,obj)
                saved.add(epoch)
                self.log(f"  Snapshot: {name}")
            write_csv(out/"training_history.csv",history)
            write_csv(out/"validation_snr_recall.csv",snr_history)
            rmse = result["val_localization_rmse_px"]
            rmse_txt = f"{rmse:.3f}px" if rmse is not None else "N/A"
            self.log(f"Epoch {epoch:03d}/{cfg['epochs']} | train={train_loss:.5f} | val={val_loss:.5f} | "
                     f"P={result['val_precision']:.3f} R={result['val_recall']:.3f} F1={f1:.3f} | "
                     f"RMSE={rmse_txt} | lr={result['learning_rate']:.2e}"
                     + (f" | best {','.join(changed)}" if changed else ""))
            if "loss" in changed:
                save_preview(model,val_ds,device,out/"best_prediction_preview.png",cfg)
            if "f1" in changed:
                save_preview(model,val_ds,device,out/"best_f1_prediction_preview.png",cfg)
            save_plot(out/"training_curve.png",history)
            del obj
            if self.stop.is_set():
                status="stopped"
                break
            if cfg["early_stopping"] and stale>=cfg["early_stopping"]:
                self.log(f"  Early stopping: {stale} epochs without min_delta improvement.")
                status="early_stopped"
                break
        missed = sorted(x for x in snapshots if x>=start_epoch and x not in saved)
        if missed:
            self.log(f"  요청 Epoch 미도달(저장되지 않음): {missed}")
        if not history:
            self.log("  완료된 Epoch 없음. Checkpoint 없음.")
        # When resuming, previous best weights are available, even if no new best.
        if best["loss"] is not None:
            if not (out/"best_prediction_preview.png").exists():
                model.load_state_dict(best["loss"]["weights"])
                save_preview(model,val_ds,device,out/"best_prediction_preview.png",cfg)
            if not (out/"best_f1_prediction_preview.png").exists():
                model.load_state_dict(best["f1"]["weights"])
                save_preview(model,val_ds,device,out/"best_f1_prediction_preview.png",cfg)
        last_epoch=history[-1]["epoch"] if history else 0
        record = {"dataset":str(root),"train_count":len(train_ds),"val_count":len(val_ds),
                  "validation_sha256":hashes["val"],"status":status,
                  "last_epoch":last_epoch,
                  "best_loss_epoch":best["loss"]["epoch"] if best["loss"] else None,
                  "best_val_loss":best["loss"]["val_loss"] if best["loss"] else None,
                  "best_f1_epoch":best["f1"]["epoch"] if best["f1"] else None,
                  "best_val_f1":best["f1"]["val_f1"] if best["f1"] else None,
                  "output_dir":str(out)}
        self.log(f"  종료: {status} | {out}")
        return record


# -----------------------------------------------------------------------------
# GUI: up to four independent datasets, per-dataset resume path, settings JSON.
# -----------------------------------------------------------------------------
DISPLAY_FIELDS = [
    ("Epochs (총 Epoch)", "epochs"), ("Batch size", "batch_size"),
    ("Learning rate", "learning_rate"), ("Weight decay", "weight_decay"),
    ("Focal alpha", "focal_alpha"), ("Focal beta", "focal_beta"),
    ("Hard-neg / positive", "neg_pos_ratio"), ("Metric threshold", "metric_threshold"),
    ("Match radius (px)", "match_radius"), ("Peak min distance (px)", "peak_min_distance"),
    ("Max peaks / image", "max_peaks"), ("Workers", "workers"),
    ("Random seed", "seed"), ("Early stopping (0=off)", "early_stopping"),
    ("LR patience", "lr_patience"), ("Min delta", "min_delta"),
    ("Gradient clip", "grad_clip"), ("저장 Epoch (쉼표)", "save_epochs")
]


class TrainingGUI:
    def __init__(self, root):
        self.root = root
        root.title("LEED ML Learner V4.3 | KeypointNetV4 (512 × 512)")
        root.geometry("1150x870")
        root.minsize(850,650)
        self.vars = {k: tk.BooleanVar(value=v) if isinstance(v,bool)
                     else tk.StringVar(value=str(v)) for k,v in DEFAULTS.items()}
        self.roots = [tk.StringVar() for _ in range(4)]
        self.resumes = [tk.StringVar() for _ in range(4)]
        self.output = tk.StringVar()
        self.status = tk.StringVar(value="대기 중")
        self.events = queue.Queue()
        self.trainer = None
        self.thread = None
        self.build()
        root.after(100,self.poll)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.log(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            self.log(torch.cuda.get_device_name(0))
        self.log("V4.3: V7.2 metadata GT | SNR 평가 전용 | 독립 순차 학습")

    def path_input(self,parent,var,label,cmd):
        row=ttk.Frame(parent)
        row.pack(fill="x",padx=6,pady=3)
        ttk.Label(row,text=label,width=16).pack(side="left")
        ttk.Entry(row,textvariable=var).pack(side="left",fill="x",expand=True,padx=4)
        ttk.Button(row,text="선택",command=cmd).pack(side="left")
        return row

    def build(self):
        outer=ttk.Frame(self.root,padding=10)
        outer.pack(fill="both",expand=True)
        ttk.Label(outer,text="LEED ML Learner V4.3",
                  font=("Arial",16,"bold")).pack(anchor="w")
        paths=ttk.LabelFrame(outer,text="Dataset 선택 (1~4개, 각각 새 모델로 독립 학습)")
        paths.pack(fill="x",pady=4)
        tt=ttk.Frame(paths)
        tt.pack(fill="x",padx=6,pady=4)
        ttk.Button(tt,text="V7.2 생성 결과 폴더 일괄 선택",command=self.pick_run_root).pack(side="left")
        ttk.Label(tt,text="  Resume: last_model.pt 또는 epoch_####.pt (선택 사항)").pack(side="left")
        grid=ttk.Frame(paths)
        grid.pack(fill="x",padx=6,pady=(0,3))
        grid.columnconfigure(1,weight=3)
        grid.columnconfigure(3,weight=2)
        for i in range(4):
            ttk.Label(grid,text=f"{i+1}").grid(row=i,column=0,padx=4)
            ttk.Entry(grid,textvariable=self.roots[i]).grid(row=i,column=1,sticky="ew",pady=2)
            ttk.Button(grid,text="Dataset",command=lambda j=i:self.pick_dataset(j)).grid(row=i,column=2,padx=4)
            ttk.Entry(grid,textvariable=self.resumes[i]).grid(row=i,column=3,sticky="ew")
            ttk.Button(grid,text="Resume",command=lambda j=i:self.pick_resume(j)).grid(row=i,column=4,padx=4)
        self.path_input(paths,self.output,"Output root",self.pick_output)
        settings=ttk.LabelFrame(outer,text="학습 설정 (모든 데이터셋 공통)")
        settings.pack(fill="x",pady=4)
        fields=ttk.Frame(settings)
        fields.pack(fill="x",padx=6,pady=4)
        for i,(label,key) in enumerate(DISPLAY_FIELDS):
            cell=ttk.Frame(fields)
            cell.grid(row=i//6,column=i%6,padx=5,pady=3,sticky="ew")
            fields.columnconfigure(i%6,weight=1)
            ttk.Label(cell,text=label).pack(anchor="w")
            ttk.Entry(cell,textvariable=self.vars[key],width=14).pack(fill="x")
        options=ttk.Frame(settings)
        options.pack(fill="x",padx=6,pady=3)
        ttk.Label(options,text="Device").pack(side="left")
        ttk.Combobox(options,textvariable=self.vars["device"],values=("Auto","CUDA","CPU"),
                     width=7,state="readonly").pack(side="left",padx=4)
        for key,label in (("geometry_augmentation","Geometry aug"),
                          ("intensity_augmentation","Intensity aug"),
                          ("mixed_precision","CUDA AMP"),("deterministic","Deterministic*"),
                          ("strict_metadata","Strict metadata GT")):
            ttk.Checkbutton(options,text=label,variable=self.vars[key]).pack(side="left",padx=5)
        controls=ttk.Frame(outer)
        controls.pack(fill="x",pady=5)
        self.start_btn=ttk.Button(controls,text="학습 시작",command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn=ttk.Button(controls,text="현재 Epoch 후 중지",command=self.stop_training,state="disabled")
        self.stop_btn.pack(side="left",padx=5)
        ttk.Button(controls,text="학습 설정 저장",command=self.save_settings).pack(side="left",padx=5)
        ttk.Button(controls,text="학습 설정 불러오기",command=self.load_settings).pack(side="left")
        ttk.Button(controls,text="Output 폴더 열기",command=self.open_output).pack(side="left",padx=5)
        self.progress=ttk.Progressbar(outer,maximum=100)
        self.progress.pack(fill="x",pady=3)
        ttk.Label(outer,textvariable=self.status).pack(anchor="w")
        logframe=ttk.Frame(outer)
        logframe.pack(fill="both",expand=True,pady=4)
        self.text=tk.Text(logframe,wrap="word",height=12)
        bar=ttk.Scrollbar(logframe,orient="vertical",command=self.text.yview)
        self.text.configure(yscrollcommand=bar.set)
        bar.pack(side="right",fill="y")
        self.text.pack(side="left",fill="both",expand=True)

    def log(self,msg):
        self.text.insert("end",str(msg)+"\n")
        self.text.see("end")

    def pick_dataset(self,i):
        p=filedialog.askdirectory(title=f"Dataset {i+1} root")
        if p:
            try:
                root=resolve_dataset_root(p)
                self.roots[i].set(str(root))
                self.resumes[i].set("")
                if not self.output.get():
                    self.output.set(str(root.parent/"trained_models_v4_3"))
            except Exception as e:
                messagebox.showerror("Dataset 오류",str(e))

    def pick_run_root(self):
        p=filedialog.askdirectory(title="dataset_train_N 폴더들을 포함한 V7.2 결과 폴더")
        if not p: return
        try:
            base=Path(p)
            candidates=[d for d in base.glob("dataset_train_*")
                        if d.is_dir() and d.name.removeprefix("dataset_train_").isdigit()]
            candidates.sort(key=lambda d:int(d.name.removeprefix("dataset_train_")))
            if not 1<=len(candidates)<=4:
                raise ValueError("dataset_train_N 폴더가 1~4개 있어야 합니다.")
            for i in range(4):
                self.roots[i].set(str(resolve_dataset_root(candidates[i])) if i<len(candidates) else "")
                self.resumes[i].set("")
            if not self.output.get():
                self.output.set(str(base/"trained_models_v4_3"))
        except Exception as e:
            messagebox.showerror("Dataset 오류",str(e))

    def pick_resume(self,i):
        p=filedialog.askopenfilename(title="V4.3 resume checkpoint",
                                     filetypes=[("PyTorch checkpoint","*.pt"),("All files","*.*")])
        if p:
            self.resumes[i].set(p)

    def pick_output(self):
        p=filedialog.askdirectory(title="모델 저장 상위 폴더")
        if p: self.output.set(p)

    def collect(self,require_paths=True):
        cfg=validate_config({k:v.get() for k,v in self.vars.items()})
        datasets=[]
        for root,resume in zip(self.roots,self.resumes):
            p,r=root.get().strip(),resume.get().strip()
            if not p:
                if r: raise ValueError("Resume checkpoint에 해당하는 Dataset root가 필요합니다.")
                continue
            if require_paths:
                p=str(resolve_dataset_root(p))
                if r and not Path(r).is_file():
                    raise FileNotFoundError(r)
            datasets.append({"root":p,"resume":r})
        out=self.output.get().strip()
        if require_paths and (not datasets or not out):
            raise ValueError("Dataset 1개 이상과 Output root를 지정하세요.")
        if require_paths and len({os.path.normcase(d["root"]) for d in datasets}) != len(datasets):
            raise ValueError("동일 데이터셋을 중복 선택했습니다.")
        return {"trainer_version":VERSION,"config":cfg,"datasets":datasets,"output_root":out}

    def save_settings(self):
        try:
            settings=self.collect(False)
            p=filedialog.asksaveasfilename(defaultextension=".json",
                initialfile="training_settings.json",filetypes=[("JSON","*.json")])
            if p:
                write_json(p,settings)
                self.log(f"설정 저장: {p}")
        except Exception as e:
            messagebox.showerror("설정 저장 오류",str(e))

    def load_settings(self):
        if self.thread and self.thread.is_alive():
            messagebox.showwarning("학습 중","학습이 종료된 후 불러오세요.")
            return
        p=filedialog.askopenfilename(filetypes=[("JSON","*.json")],title="학습 설정 JSON 선택")
        if not p: return
        try:
            data=read_json(p)
            if data.get("trainer_version")!=VERSION:
                raise ValueError("V4.3 training_settings.json을 선택하세요.")
            cfg=validate_config(data["config"])
            datasets=data.get("datasets",[])
            if not isinstance(datasets,list) or len(datasets)>4:
                raise ValueError("잘못된 dataset 목록")
            for row in datasets:
                if not isinstance(row,dict) or not isinstance(row.get("root"),str):
                    raise ValueError("잘못된 dataset 설정")
            for k,v in cfg.items(): self.vars[k].set(v)
            for i in range(4):
                self.roots[i].set(datasets[i]["root"] if i<len(datasets) else "")
                self.resumes[i].set(datasets[i].get("resume","") if i<len(datasets) else "")
            self.output.set(data.get("output_root",""))
            self.log(f"설정 불러오기: {p}")
        except Exception as e:
            messagebox.showerror("설정 불러오기 오류",str(e))

    def start(self):
        if self.thread and self.thread.is_alive(): return
        try:
            settings=self.collect()
            self.trainer=Trainer(settings["config"],settings["datasets"],settings["output_root"],self.events)
        except Exception as e:
            messagebox.showerror("설정 오류",str(e)); return
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.progress["value"]=0
        self.status.set("학습 준비 중...")
        def work():
            try:
                run,status=self.trainer.run()
                self.events.put(("done",str(run),status))
            except Exception:
                self.events.put(("error",traceback.format_exc()))
        self.thread=threading.Thread(target=work,daemon=True)
        self.thread.start()

    def stop_training(self):
        if self.trainer:
            self.trainer.request_stop()
            self.stop_btn.configure(state="disabled")
            self.log("중지 요청: 현재 Epoch의 검증과 checkpoint 저장까지 완료합니다.")

    def poll(self):
        # Cap each polling cycle; large jobs must not overwhelm Tk's event loop.
        progress=None
        for _ in range(300):
            try: event=self.events.get_nowait()
            except queue.Empty: break
            kind,*args=event
            if kind=="log": self.log(args[0])
            elif kind=="progress": progress=args
            elif kind in ("done","error"):
                progress=None
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                if kind=="done":
                    path,status=args
                    self.status.set("학습 완료" if status=="complete" else "학습 중지")
                    if status=="complete": self.progress["value"]=100
                    self.log(f"{status}: {path}")
                    messagebox.showinfo("학습 결과",f"{status}\n{path}")
                else:
                    self.status.set("학습 오류")
                    self.log(args[0])
                    messagebox.showerror("학습 오류",args[0].splitlines()[-1])
        if progress:
            slot,total,e,es,b,bs,phase=progress
            frac=(0 if phase=="Train" else .8)+(b/max(bs,1))*(.8 if phase=="Train" else .2)
            self.progress["value"]=100*((slot-1)+(e-1+frac)/es)/total
            self.status.set(f"Dataset {slot}/{total} | Epoch {e}/{es} | {phase} {b}/{bs}")
        self.root.after(100,self.poll)

    def open_output(self):
        p=self.output.get().strip()
        if not p: return
        try:
            Path(p).mkdir(parents=True,exist_ok=True)
            if os.name=="nt": os.startfile(p)
            else:
                import subprocess
                subprocess.Popen(["open" if sys.platform=="darwin" else "xdg-open",p])
        except Exception as e: messagebox.showerror("Output 오류",str(e))

    def close(self):
        if self.thread and self.thread.is_alive():
            if messagebox.askyesno("학습 중","현재 Epoch 후 안전하게 중지하시겠습니까?\n완료된 후 다시 창을 닫으세요."):
                self.stop_training()
            return
        self.root.destroy()


def main():
    # Windows DataLoader workers can import this module without launching Tk.
    import multiprocessing
    multiprocessing.freeze_support()
    root=tk.Tk()
    TrainingGUI(root)
    root.mainloop()


if __name__=="__main__":
    main()
