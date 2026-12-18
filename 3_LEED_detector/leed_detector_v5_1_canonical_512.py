#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LEED Detector V5.1 — V7.2 dataset / V4.3 learner compatible.

Follows the learner's inference pipeline exactly:
screen-square (512 x 512), valid-region percentile normalization (1, 99.5),
Encoder–Decoder CNN, sigmoid, masked local-maxima / NMS / subpixel centroid.
No classical spot candidates, SNR filtering, lattice fit or symmetry filter.

GUI: python leed_detector_v5_1_canonical_512.py
CLI: python leed_detector_v5_1_canonical_512.py --model best_f1.pt --image raw.png --output results
Dependencies: numpy, opencv-python, scipy, pillow, torch, Python 3.10+, tkinter.
Only load checkpoints produced by the V4.3 learner (best_f1.pt recommended).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import queue
import sys
import threading
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
try:
    import cv2
    import numpy as np
    from scipy.ndimage import gaussian_filter, label, binary_dilation, binary_closing, binary_fill_holes
    from PIL import Image, ImageTk
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:
    raise SystemExit(f"필요한 패키지가 없습니다: {exc}\n"
                     "pip install numpy opencv-python scipy pillow\n"
                     "PyTorch도 학습 환경과 동일하게 설치하세요.") from exc

VERSION = "V5.1"
MODEL_INPUT_SIZE = 512
SCREEN_MARGIN = 1.08
GEOMETRY_SEED = 42


# V4.3 learner: exact image I/O, normalization, architecture, peak decoding.
# KeypointNetV4 is retained internally solely for checkpoint compatibility.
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


# V7.2 generator: mask geometry and canonical crop only.
# The illumination-corrected image is used for screen fitting ONLY.
# It is never supplied to the CNN.
def normalize_percentile(gray, low=2.0, high=98.0):
    gray_f = gray.astype(np.float32)
    p_low, p_high = np.percentile(gray_f, [low, high])
    out = (gray_f - p_low) / max(p_high - p_low, 1e-6)
    return (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)


def make_normalized_gray_from_input(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return normalize_percentile(gray, 2.0, 98.0)


def illumination_correction_from_normalized(gray_norm, sigma=40):
    bg = cv2.GaussianBlur(gray_norm, (0, 0), sigmaX=sigma, sigmaY=sigma)
    hp = cv2.subtract(gray_norm, bg)
    hp = cv2.normalize(hp, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.addWeighted(gray_norm, 0.55, hp, 0.45, 0)


def preprocess_from_normalized(gray_norm):
    corr = illumination_correction_from_normalized(gray_norm, sigma=40)
    smooth = cv2.GaussianBlur(corr, (5, 5), 0)
    return {'gray_norm': gray_norm, 'corr': corr, 'smooth': smooth}


def estimate_initial_center(shape_hw):
    h, w = shape_hw[:2]
    return (w/2.0, h/2.0)


def ellipse_to_dict(ellipse):
    if ellipse is None:
        return None
    (cx, cy), (w, h), angle = ellipse
    if h > w:
        major, minor, theta = h, w, angle
    else:
        major, minor, theta = w, h, angle + 90.0
    return {'cx':float(cx),'cy':float(cy),'major':float(major),'minor':float(minor),'angle':float(theta%180.0),'raw':ellipse}


def is_reasonable_ellipse(ellipse, shape):
    if ellipse is None:
        return False
    h,w = shape[:2]
    d=ellipse_to_dict(ellipse)
    if not (-0.15*w <= d['cx'] <= 1.15*w and -0.15*h <= d['cy'] <= 1.15*h):
        return False
    mn=min(h,w); mx=max(h,w)
    if d['major'] < 0.30*mn or d['minor'] < 0.22*mn:
        return False
    if d['major'] > 2.2*mx or d['minor'] > 2.2*mx:
        return False
    if d['major']/max(d['minor'],1e-6) > 3.2:
        return False
    return True


def ellipse_axes(ellipse):
    (cx,cy),(w,h),a=ellipse
    return float(cx),float(cy),float(w/2),float(h/2),float(a)


def ellipse_radius_at_angle(ellipse, phi):
    cx,cy,a,b,ang=ellipse_axes(ellipse)
    alpha=phi-math.radians(ang)
    denom=math.sqrt((math.cos(alpha)**2)/max(a*a,1e-12)+(math.sin(alpha)**2)/max(b*b,1e-12))
    return None if denom<=1e-12 else 1.0/denom


def sample_bilinear(img,x,y):
    h,w=img.shape[:2]
    x=np.asarray(x,np.float32); y=np.asarray(y,np.float32)
    x0=np.floor(x).astype(np.int32); y0=np.floor(y).astype(np.int32)
    x1=x0+1; y1=y0+1
    x0c=np.clip(x0,0,w-1); x1c=np.clip(x1,0,w-1); y0c=np.clip(y0,0,h-1); y1c=np.clip(y1,0,h-1)
    Ia=img[y0c,x0c].astype(np.float32); Ib=img[y0c,x1c].astype(np.float32)
    Ic=img[y1c,x0c].astype(np.float32); Id=img[y1c,x1c].astype(np.float32)
    wa=(x1-x)*(y1-y); wb=(x-x0)*(y1-y); wc=(x1-x)*(y-y0); wd=(x-x0)*(y-y0)
    return wa*Ia+wb*Ib+wc*Ic+wd*Id


def local_peak_indices(signal, min_distance=6):
    s=np.asarray(signal,np.float32)
    if len(s)<3: return np.array([],np.int32)
    peaks=np.where((s[1:-1]>s[:-2])&(s[1:-1]>=s[2:]))[0]+1
    order=peaks[np.argsort(s[peaks])[::-1]] if len(peaks) else []
    sel=[]
    for idx in order:
        if all(abs(int(idx)-int(j))>=min_distance for j in sel): sel.append(int(idx))
    return np.array(sorted(sel),np.int32)


def ray_frame_limit(cx,cy,ca,sa,w,h):
    ts=[]
    if abs(ca)>1e-9: ts.append(((w-1-cx) if ca>0 else (0-cx))/ca)
    if abs(sa)>1e-9: ts.append(((h-1-cy) if sa>0 else (0-cy))/sa)
    ts=[t for t in ts if t>0]
    return min(ts) if ts else 0.0


def radial_multipeak_candidates(prep, init_center=None, n_angles=480, top_k=4,
                                r_min_frac=0.18, r_max_frac=0.98, min_peak_distance=7,
                                score_percentile=55, local_ellipse=None, local_band_px=None):
    smooth=prep['smooth']; gray_norm=prep['gray_norm']
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3)
    mag=cv2.magnitude(gx,gy); h,w=smooth.shape
    cx,cy=estimate_initial_center(smooth.shape) if init_center is None else init_center
    base=min(w,h); thr=max(5.0,float(np.percentile(mag,score_percentile)))
    points=[]; scores=[]
    for a in np.linspace(0,2*np.pi,n_angles,endpoint=False):
        ca,sa=math.cos(a),math.sin(a); lim=ray_frame_limit(cx,cy,ca,sa,w,h)
        if lim<=8: continue
        if local_ellipse is not None and local_band_px is not None:
            er=ellipse_radius_at_angle(local_ellipse,a)
            if er is None: continue
            r0=max(2,er-local_band_px); r1=min(lim-2,er+local_band_px)
        else:
            r0=max(2,r_min_frac*base); r1=min(lim-2,r_max_frac*base)
        if r1<=r0+6: continue
        rs=np.linspace(r0,r1,int(max(60,r1-r0)))
        xs=cx+rs*ca; ys=cy+rs*sa
        mags=sample_bilinear(mag,xs,ys); gxs=sample_bilinear(gx,xs,ys); gys=sample_bilinear(gy,xs,ys)
        den=np.sqrt(gxs*gxs+gys*gys)+1e-6; align=np.abs((gxs*ca+gys*sa)/den)
        score=mags*(0.30+0.70*align)
        if len(score)>14: score[:6]=0; score[-6:]=0
        pks=local_peak_indices(score,min_peak_distance)
        if len(pks)==0: continue
        pks=pks[np.argsort(score[pks])[::-1]]; nsel=0
        for idx in pks:
            if float(score[idx])<thr: continue
            points.append([float(xs[idx]),float(ys[idx])]); scores.append(float(score[idx])); nsel+=1
            if nsel>=top_k: break
    if not points:
        return None,None,{'gradient':mag,'gray_norm':gray_norm}
    pts=np.asarray(points,np.float32); sc=np.asarray(scores,np.float32)
    if len(sc)>=30:
        keep=sc>=np.percentile(sc,10); pts=pts[keep]; sc=sc[keep]
    return pts,sc,{'gradient':mag,'gray_norm':gray_norm}


def ellipse_point_error(ellipse, pts):
    (cx,cy),(w,h),ang=ellipse; a=max(w/2,1e-6); b=max(h/2,1e-6)
    th=np.deg2rad(ang); ct=np.cos(th); st=np.sin(th)
    x=pts[:,0]-cx; y=pts[:,1]-cy
    xr=x*ct+y*st; yr=-x*st+y*ct
    return np.abs(np.sqrt((xr/a)**2+(yr/b)**2)-1.0)*0.5*(a+b)


def angular_coverage(ellipse, pts, n_bins=72):
    if pts is None or len(pts)==0: return 0.0
    (cx,cy),_,_=ellipse
    ang=(np.arctan2(pts[:,1]-cy,pts[:,0]-cx)+2*np.pi)%(2*np.pi)
    bins=np.clip(np.floor(ang/(2*np.pi/n_bins)).astype(int),0,n_bins-1)
    return len(np.unique(bins))/n_bins


def ransac_fit_ellipse(pts,image_shape,scores=None,iterations=1800,sample_size=6,inlier_threshold=None,min_inlier_ratio=0.10,min_inliers=35):
    if pts is None or len(pts)<max(5,sample_size): return None,None
    if inlier_threshold is None: inlier_threshold=float(np.clip(0.006*min(image_shape[:2]),5,18))
    n=len(pts); best=None; best_in=None; best_score=-1e18
    rng = np.random.RandomState(GEOMETRY_SEED)
    for _ in range(iterations):
        sample=pts[rng.choice(n,min(sample_size,n),replace=False)]
        try: ell=cv2.fitEllipse(sample.reshape(-1,1,2))
        except cv2.error: continue
        if not is_reasonable_ellipse(ell,image_shape): continue
        err=ellipse_point_error(ell,pts); ins=err<inlier_threshold; nin=int(ins.sum())
        if nin<max(min_inliers,int(min_inlier_ratio*n)): continue
        cov=angular_coverage(ell,pts[ins])
        if cov<0.25: continue
        support=float(nin)+35*cov-1.8*float(np.median(err[ins]))
        if support>best_score: best_score=support; best=ell; best_in=ins.copy()
    if best is not None and best_in is not None and best_in.sum()>=5:
        try:
            ref=cv2.fitEllipse(pts[best_in].reshape(-1,1,2))
            if is_reasonable_ellipse(ref,image_shape): best=ref; best_in=ellipse_point_error(best,pts)<inlier_threshold
        except cv2.error: pass
    return best,best_in


def fallback_fit_ellipse(pts,scores,image_shape):
    if pts is None or len(pts)<5: return None
    order=np.argsort(scores)[::-1]; keep=pts[order[:min(len(pts),max(20,int(0.35*len(pts))))]]
    try: ell=cv2.fitEllipse(keep.reshape(-1,1,2))
    except cv2.error: return None
    return ell if is_reasonable_ellipse(ell,image_shape) else None


def detect_screen_v2_on_normalized(gray_norm):
    prep=preprocess_from_normalized(gray_norm); init=estimate_initial_center(gray_norm.shape)
    pts1,sc1,_=radial_multipeak_candidates(prep,init_center=init,n_angles=480,top_k=4,score_percentile=52)
    if pts1 is None or len(pts1)<10: return None
    thr1=float(np.clip(0.009*min(gray_norm.shape[:2]),7,22))
    e1,in1=ransac_fit_ellipse(pts1,gray_norm.shape,sc1,2200,6,thr1,0.08,30)
    if e1 is None: e1=fallback_fit_ellipse(pts1,sc1,gray_norm.shape)
    if e1 is None: return None
    d=ellipse_to_dict(e1); center2=(d['cx'],d['cy']); band=min(max(14.0,0.020*min(gray_norm.shape[:2])),45.0)
    pts2,sc2,_=radial_multipeak_candidates(prep,init_center=center2,n_angles=540,top_k=3,min_peak_distance=5,score_percentile=45,local_ellipse=e1,local_band_px=band)
    if pts2 is None or len(pts2)<10: return e1
    thr2=float(np.clip(0.005*min(gray_norm.shape[:2]),4,14))
    e2,in2=ransac_fit_ellipse(pts2,gray_norm.shape,sc2,1400,6,thr2,0.14,40)
    if e2 is None: e2=fallback_fit_ellipse(pts2,sc2,gray_norm.shape)
    return e2 if e2 is not None else e1


def equipment_mask_legacy(g):
    h,w=g.shape; Y,X=np.ogrid[:h,:w]
    bg=gaussian_filter(g,35); ratio=g/(bg+1.0)
    roi=(X>0.313*w)&(X<0.760*w)&(Y>0.267*h)
    cand=(g<62)&(ratio<0.58)&roi
    cand=binary_closing(cand,iterations=5); cand=binary_fill_holes(cand)
    labs,_=label(cand); sizes=np.bincount(labs.ravel())
    best=None; best_score=-np.inf; ex=0.58*w; ey=0.537*h; min_size=max(800,int(0.0011*w*h))
    for lab_id in range(1,len(sizes)):
        if sizes[lab_id]<min_size: continue
        yy,xx=np.nonzero(labs==lab_id)
        if len(xx)==0: continue
        score=float(sizes[lab_id])-12.0*float(np.hypot(xx.mean()-ex,yy.mean()-ey))
        if score>best_score: best_score=score; best=lab_id
    mask=(labs==best) if best is not None else np.zeros((h,w),bool)
    mask=binary_dilation(mask,iterations=max(4,int(round(min(h,w)/188))))
    return mask


def screen_square_roi_from_ellipse(ellipse, image_shape, margin=1.08):
    (cx, cy), (w, h), angle = ellipse
    side = float(max(w, h)) * float(margin)
    return (float(cx - side/2.0), float(cy - side/2.0), side)


def crop_square_with_padding(arr, roi, interpolation=cv2.INTER_LINEAR,
                             output_size=512, fill_value=0):
    x0, y0, side = roi
    H, W = arr.shape[:2]
    ix0 = int(math.floor(x0))
    iy0 = int(math.floor(y0))
    ix1 = int(math.ceil(x0 + side))
    iy1 = int(math.ceil(y0 + side))
    patch_side = max(ix1-ix0, iy1-iy0)

    if arr.ndim == 2:
        patch = np.full((patch_side, patch_side), fill_value, dtype=arr.dtype)
    else:
        patch = np.full((patch_side, patch_side, arr.shape[2]),
                        fill_value, dtype=arr.dtype)

    sx0, sy0 = max(0, ix0), max(0, iy0)
    sx1, sy1 = min(W, ix1), min(H, iy1)

    if sx1 > sx0 and sy1 > sy0:
        dx0, dy0 = sx0-ix0, sy0-iy0
        patch[dy0:dy0+(sy1-sy0), dx0:dx0+(sx1-sx0)] = arr[sy0:sy1, sx0:sx1]

    return cv2.resize(patch, (int(output_size), int(output_size)),
                      interpolation=interpolation)

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_image(path, img):
    if img is None or img.size == 0:
        raise ValueError(f"이미지를 읽을 수 없습니다: {path}")
    return img


def write_image(path, img):
    if not imwrite_unicode(path, img):
        raise IOError(f"이미지 저장 실패: {path}")


def crop_geometry(roi):
    """Exact integer patch used by V7.2's crop_square_with_padding."""
    x, y, side = roi
    x0, y0 = math.floor(x), math.floor(y)
    patch_side = max(math.ceil(x+side) - x0, math.ceil(y+side) - y0)
    return int(x0), int(y0), int(patch_side)


def canonical_to_original(x, y, geometry):
    x0, y0, side = geometry
    scale = side / MODEL_INPUT_SIZE
    return x0+(x+0.5)*scale-0.5, y0+(y+0.5)*scale-0.5


def prepare_image(image_path):
    """Use official V7.2 masks for paired synthetic data, otherwise auto-fit."""
    path = Path(image_path)
    bgr = require_image(path, imread_unicode(path, cv2.IMREAD_COLOR))
    gray = require_image(path, imread_unicode(path, cv2.IMREAD_GRAYSCALE))
    if gray.shape != bgr.shape[:2]:
        raise ValueError("원본 grayscale/color 이미지 크기가 다릅니다.")
    if min(gray.shape) < 64:
        raise ValueError("LEED 이미지 크기가 너무 작습니다 (최소 64×64).")

    # Standard generator layout: split/images/<stem>.png, split/masks/<stem>.png.
    # Don't crop twice or replace the known mask in an already canonical sample.
    mask_path = path.parent.parent / "masks" / (path.stem + ".png")
    has_paired_mask = path.parent.name.lower() == "images" and mask_path.is_file()
    notes = []
    if has_paired_mask:
        raw_mask = require_image(mask_path, imread_unicode(mask_path))
        if gray.shape != (512, 512) or raw_mask.shape != gray.shape:
            raise ValueError("V7.2 paired image와 mask는 모두 512×512여야 합니다.")
        mask = (raw_mask > 127).astype(np.uint8) * 255
        canonical_gray = gray.copy()
        geometry = (0, 0, MODEL_INPUT_SIZE)
        roi = (0., 0., float(MODEL_INPUT_SIZE))
        screen = None
        gun = None
        native_mask = mask
        mode = "V7.2 paired canonical mask"
        ellipse = None
    else:
        # These functions are extracted from the actual V7.2 generator.
        gray_norm = make_normalized_gray_from_input(bgr)
        ellipse = detect_screen_v2_on_normalized(gray_norm)
        if ellipse is None:
            raise ValueError("Screen ellipse 자동 검출 실패. 스크린 경계가 보이는 원본 LEED 이미지를 사용하세요.")
        screen = np.zeros_like(gray, dtype=np.uint8)
        cv2.ellipse(screen, ellipse, 255, -1)
        gun = equipment_mask_legacy(bgr[:, :, 1].astype(np.float32))
        native_mask = screen.copy()
        native_mask[gun] = 0
        if not np.any(gun & (screen > 0)):
            notes.append("전자총 마스크가 검출되지 않았습니다. mask_overlay.png를 확인하세요.")
        roi = screen_square_roi_from_ellipse(ellipse, gray.shape, margin=SCREEN_MARGIN)
        geometry = crop_geometry(roi)
        canonical_gray = crop_square_with_padding(gray, roi, cv2.INTER_LINEAR, MODEL_INPUT_SIZE)
        mask = crop_square_with_padding(native_mask, roi, cv2.INTER_NEAREST, MODEL_INPUT_SIZE)
        mask = (mask > 127).astype(np.uint8) * 255
        mode = "V7.2 automatic screen/electron-gun geometry"
    if np.count_nonzero(mask) < 10:
        raise ValueError("Usable mask가 비어 있거나 지나치게 작습니다.")
    mask_f = (mask > 127).astype(np.float32)
    normalized = percentile_normalize(canonical_gray, mask_f)
    if not np.any(normalized):
        raise ValueError("유효 영역 내 이미지 명암 대비가 없습니다.")
    return dict(bgr=bgr, gray=gray, normalized=normalized, canonical_gray=canonical_gray,
                mask=mask, mask_f=mask_f, native_mask=native_mask,
                roi=roi, geometry=geometry, ellipse=ellipse, mode=mode, notes=notes,
                paired_mask=str(mask_path.resolve()) if has_paired_mask else None)


def load_model(model_path, device):
    # weights_only=True avoids arbitrary code execution by untrusted pickle files.
    # The V4.3 inference exports store plain metadata and tensors.
    checkpoint = torch.load(str(model_path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("V4.3 학습기에서 저장한 .pt 파일을 선택하세요 (best_f1.pt 권장).")
    if checkpoint.get("trainer_version") != "V4.3":
        raise ValueError("현재 Detector는 V4.3 학습기 체크포인트 전용입니다.")
    if checkpoint.get("model_name") != "KeypointNetV4" or checkpoint.get("model_input_size") != 512:
        raise ValueError("지원하지 않는 모델 구조/입력 크기입니다.")
    if checkpoint.get("coordinate_system") != "screen-square canonical crop":
        raise ValueError("체크포인트 좌표계가 V4.3 canonical crop과 다릅니다.")
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("체크포인트에 학습/평가 config가 없습니다.")
    try:
        settings = {
            "metric_threshold": float(config["metric_threshold"]),
            "peak_min_distance": int(config["peak_min_distance"]),
            "max_peaks": int(config["max_peaks"])
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("체크포인트에서 V4.3 검출 설정을 읽지 못했습니다.") from exc
    if not (0 < settings["metric_threshold"] <= 1
            and settings["peak_min_distance"] >= 1 and settings["max_peaks"] >= 1):
        raise ValueError("체크포인트 검출 설정이 유효하지 않습니다.")
    model = KeypointNetV4()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    model.to(device)
    meta = {key: checkpoint.get(key) for key in
            ("trainer_version", "checkpoint_kind", "model_name", "model_input_size",
             "coordinate_system", "epoch", "val_loss", "val_f1")}
    return model, settings, meta


def infer(model, normalized, mask_f, settings, device):
    # Same float32 input, sigmoid and decode_peaks as V4.3 validation.
    with torch.inference_mode():
        tensor = torch.from_numpy(np.ascontiguousarray(normalized[None, None], dtype=np.float32)).to(device)
        prob = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    if prob.shape != (512, 512) or not np.isfinite(prob).all():
        raise RuntimeError("CNN 출력에 비정상적인 값 또는 크기가 있습니다.")
    spots = decode_peaks(prob, mask_f,
                         settings["metric_threshold"], settings["peak_min_distance"],
                         settings["max_peaks"])
    return prob * mask_f, spots


def to_u8(array):
    return np.clip(array * 255, 0, 255).astype(np.uint8)


def draw_spots(bgr, spots, radius):
    overlay = bgr.copy()
    radius = max(3, int(round(radius)))
    thickness = max(1, min(3, int(round(radius/4))))
    for x, y in spots:
        cv2.circle(overlay, (int(round(x)), int(round(y))),
                   radius, (0, 0, 255), thickness, cv2.LINE_AA)
    return overlay


def make_mask_overlay(bgr, mask):
    # Outline usable area and lightly darken excluded regions.
    overlay = bgr.copy()
    overlay[mask == 0] = (overlay[mask == 0].astype(np.float32) * 0.50).astype(np.uint8)
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255),
                     max(1, round(min(mask.shape)/450)), cv2.LINE_AA)
    return overlay


def resolve_output_root(image_path, output_root=None):
    """Return the explicitly selected base or the default beside the input."""
    if output_root:
        return Path(output_root).expanduser().resolve()
    return Path(image_path).resolve().parent / "LEED_detector_results"


def analyze(image_path, model_path, output_root=None, status=print):
    image_path, model_path = Path(image_path).resolve(), Path(model_path).resolve()
    if not image_path.is_file() or not model_path.is_file():
        raise FileNotFoundError("LEED 이미지와 V4.3 체크포인트 파일을 확인하세요.")
    # Validate the destination before spending time on model inference.
    base = resolve_output_root(image_path, output_root)
    base.mkdir(parents=True, exist_ok=True)
    status("1/4  이미지 및 usable mask 준비 중...")
    data = prepare_image(image_path)
    status("2/4  V4.3 CNN 체크포인트 로딩 중...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Fixed inference settings and deterministic geometry; CPU/GPU may still
    # differ slightly due to floating-point arithmetic.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        model, settings, model_meta = load_model(model_path, device)
        status(f"3/4  {device.type.upper()} · CNN heatmap 및 peak 검출 중...")
        prob, pred = infer(model, data["normalized"], data["mask_f"], settings, device)
    except RuntimeError as exc:
        if device.type != "cuda":
            raise
        # GPU environment issues (e.g. unsupported CUDA build) are reported.
        data["notes"].append(f"CUDA 실행 실패 → CPU 재시도: {exc}")
        status("CUDA 실행 실패 — CPU로 재시도합니다.")
        device = torch.device("cpu")
        model, settings, model_meta = load_model(model_path, device)
        prob, pred = infer(model, data["normalized"], data["mask_f"], settings, device)
    if len(pred) == settings["max_peaks"]:
        data["notes"].append("max_peaks 제한에 도달했습니다.")
    rows = []
    for i, (x, y, score) in enumerate(pred, 1):
        xo, yo = canonical_to_original(x, y, data["geometry"])
        rows.append(dict(spot_id=i, x_original_px=xo, y_original_px=yo,
                         x_canonical_px=x, y_canonical_px=y, heatmap_score=score))
    original_overlay = draw_spots(data["bgr"],
                                  [(r["x_original_px"], r["y_original_px"]) for r in rows],
                                  4 * data["geometry"][2]/MODEL_INPUT_SIZE)
    norm_u8 = to_u8(data["normalized"])
    canonical_overlay = draw_spots(cv2.cvtColor(norm_u8, cv2.COLOR_GRAY2BGR),
                                   [(x, y) for x, y, _ in pred], 4)
    heatmap_u8 = to_u8(prob)
    heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_TURBO)
    heatmap_color[data["mask"] == 0] = 0
    mask_overlay = make_mask_overlay(data["bgr"], data["native_mask"])

    status("4/4  검출 좌표 및 분석 결과 저장 중...")
    out = base / f"{image_path.stem}_{model_path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    write_image(out/"detection_original.png", original_overlay)
    write_image(out/"detection_canonical.png", canonical_overlay)
    write_image(out/"canonical_input.png", norm_u8)
    write_image(out/"canonical_raw.png", data["canonical_gray"])
    write_image(out/"usable_mask.png", data["mask"])
    write_image(out/"mask_overlay.png", mask_overlay)
    write_image(out/"predicted_heatmap.png", heatmap_u8)
    write_image(out/"predicted_heatmap_color.png", heatmap_color)
    np.save(out/"predicted_heatmap.npy", prob.astype(np.float32), allow_pickle=False)
    fields = ["spot_id", "x_original_px", "y_original_px", "x_canonical_px",
              "y_canonical_px", "heatmap_score"]
    with (out/"detected_spots.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                             for k, v in row.items()})
    x0, y0, side = data["geometry"]
    metadata = {
        "detector_version": VERSION,
        "output_root": str(base), "result_dir": str(out),
        "image_path": str(image_path), "image_sha256": sha256_file(image_path),
        "model_path": str(model_path), "model_sha256": sha256_file(model_path),
        "checkpoint": model_meta, "detection_settings": settings,
        "input_size": MODEL_INPUT_SIZE, "normalization_percentiles": [1.0, 99.5],
        "mask_mode": data["mode"], "paired_mask_path": data["paired_mask"],
        "paired_mask_sha256": sha256_file(data["paired_mask"]) if data["paired_mask"] else None,
        "screen_ellipse_opencv": data["ellipse"],
        "screen_crop_margin": SCREEN_MARGIN, "geometry_seed": GEOMETRY_SEED,
        "original_size_wh": [data["gray"].shape[1], data["gray"].shape[0]],
        "float_roi_xy_side": data["roi"],
        "actual_integer_patch_xy_side": [x0, y0, side],
        "original_px_per_canonical_px": side/MODEL_INPUT_SIZE,
        "coordinate_convention": "zero-based pixel centers, x right, y down; cv2 resize half-pixel inverse",
        "score_definition": "sigmoid heatmap value at local maximum; not calibrated confidence",
        "heatmap_file_definition": "masked sigmoid probability map in canonical coordinates, float32",
        "spot_count": len(rows),
        "device": str(device), "torch_version": str(torch.__version__),
        "opencv_version": cv2.__version__, "numpy_version": np.__version__,
        "software_filtering": "V4.3 local maxima, threshold, NMS, 5x5 subpixel centroid only",
        "notes": data["notes"],
    }
    with (out/"run.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2, allow_nan=False)
    status(f"완료: {len(rows)} spots | {out}")
    return out, metadata, (data["bgr"], mask_overlay, norm_u8, heatmap_color, original_overlay, canonical_overlay)


class DetectorApp:
    """One-click detector: select image + trained model, run, inspect, save."""
    def __init__(self, root):
        self.root = root
        root.title(f"LEED Spot Detector {VERSION} | Encoder–Decoder CNN")
        root.geometry("1180x850")
        root.minsize(820, 650)
        self.model_path = tk.StringVar()
        self.image_path = tk.StringVar()
        self.output_root = tk.StringVar()
        self.custom_output = False
        self.status = tk.StringVar(value="V4.3 모델(best_f1.pt)과 LEED 이미지를 선택하세요.")
        self.summary = tk.StringVar(value="")
        self.events = queue.Queue()
        self.busy = False
        self.results = None
        self.output = None
        self.photos = []
        self.resize_after = None

        controls = ttk.Frame(root, padding=12)
        controls.pack(fill="x")
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="V4.3 model (.pt)").grid(row=0, column=0, sticky="w", pady=4)
        self.model_entry = ttk.Entry(controls, textvariable=self.model_path, state="readonly")
        self.model_entry.grid(row=0, column=1, sticky="ew", padx=10)
        self.model_button = ttk.Button(controls, text="모델 선택", command=self.pick_model)
        self.model_button.grid(row=0, column=2, sticky="ew")
        ttk.Label(controls, text="LEED image").grid(row=1, column=0, sticky="w", pady=4)
        self.image_entry = ttk.Entry(controls, textvariable=self.image_path, state="readonly")
        self.image_entry.grid(row=1, column=1, sticky="ew", padx=10)
        self.image_button = ttk.Button(controls, text="이미지 선택", command=self.pick_image)
        self.image_button.grid(row=1, column=2, sticky="ew")
        ttk.Label(controls, text="결과 저장 경로").grid(row=2, column=0, sticky="w", pady=4)
        self.output_entry = ttk.Entry(controls, textvariable=self.output_root, state="readonly")
        self.output_entry.grid(row=2, column=1, sticky="ew", padx=10)
        output_controls = ttk.Frame(controls)
        output_controls.grid(row=2, column=2, sticky="ew")
        self.output_button = ttk.Button(output_controls, text="폴더 선택", command=self.pick_output)
        self.output_button.pack(side="left", fill="x", expand=True)
        self.default_output_button = ttk.Button(output_controls, text="기본값", command=self.reset_output)
        self.default_output_button.pack(side="left", padx=(4, 0))
        self.run_button = ttk.Button(controls, text="자동 Spot 검출", command=self.start)
        self.run_button.grid(row=3, column=1, sticky="ew", pady=(10, 4), padx=10)
        self.open_button = ttk.Button(controls, text="결과 폴더 열기", state="disabled", command=self.open_output)
        self.open_button.grid(row=3, column=2, sticky="ew", pady=(10, 4))

        self.grid = ttk.Frame(root, padding=(12, 0, 12, 0))
        self.grid.pack(fill="both", expand=True)
        self.panels = []
        captions = ["Original LEED", "Usable mask (yellow boundary)", "CNN input · 512×512",
                    "Predicted heatmap", "Detected spots · original coordinates",
                    "Detected spots · canonical 512×512"]
        for col in range(3):
            self.grid.columnconfigure(col, weight=1, uniform="panel")
        for row in range(2):
            self.grid.rowconfigure(row, weight=1, uniform="panel")
        for i, caption in enumerate(captions):
            box = ttk.LabelFrame(self.grid, text=caption, padding=3)
            box.grid(row=i//3, column=i%3, sticky="nsew", padx=3, pady=3)
            label_view = ttk.Label(box, anchor="center")
            label_view.place(relx=0.5, rely=0.5, relwidth=1, relheight=1, anchor="center")
            self.panels.append(label_view)
        self.grid.bind("<Configure>", self.on_resize)

        footer = ttk.Frame(root, padding=12)
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.summary, wraplength=1050).pack(anchor="w")
        ttk.Label(footer, textvariable=self.status, wraplength=1050).pack(anchor="w", pady=(5, 0))
        self.root.after(100, self.poll)

    def pick_model(self):
        p = filedialog.askopenfilename(title="V4.3 모델 선택 (best_f1.pt 권장)",
                                       filetypes=[("PyTorch checkpoints", "*.pt *.pth"), ("All files", "*.*")])
        if p:
            self.model_path.set(p)

    def pick_image(self):
        p = filedialog.askopenfilename(title="LEED 이미지 선택",
                                       filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                                                  ("All files", "*.*")])
        if p:
            self.image_path.set(p)
            if not self.custom_output:
                self.reset_output()
            self.results = None
            self.output = None
            self.open_button.configure(state="disabled")
            self.summary.set("")
            for panel in self.panels:
                panel.configure(image="")
            try:
                arr = require_image(p, imread_unicode(p, cv2.IMREAD_COLOR))
                self.results = (arr, None, None, None, None, None)
                self.refresh()
            except Exception as exc:
                messagebox.showerror("이미지 오류", str(exc))

    def pick_output(self):
        if self.busy:
            return
        current = self.output_root.get()
        image = self.image_path.get()
        initial = Path(current) if current else (Path(image).parent if image else Path.home())
        while not initial.is_dir() and initial != initial.parent:
            initial = initial.parent
        p = filedialog.askdirectory(parent=self.root, title="분석 결과 저장 폴더 선택",
                                    initialdir=str(initial), mustexist=True)
        if p:
            self.output_root.set(str(Path(p).resolve()))
            self.custom_output = True

    def reset_output(self):
        if self.busy:
            return
        self.custom_output = False
        image = self.image_path.get()
        self.output_root.set(str(resolve_output_root(image)) if image else "")

    def start(self):
        if self.busy:
            return
        image, model = self.image_path.get(), self.model_path.get()
        if not image or not model:
            messagebox.showwarning("선택 필요", "LEED 이미지와 V4.3 모델을 선택하세요.")
            return
        # Snapshot the destination on the Tk thread; the worker never accesses StringVar.
        destination = str(resolve_output_root(image, self.output_root.get()))
        self.output_root.set(destination)
        self.busy = True
        self.summary.set("")
        self.output = None
        self.open_button.configure(state="disabled")
        if self.results:
            self.results = (self.results[0], None, None, None, None, None)
            self.refresh()
        for button in (self.model_button, self.image_button, self.output_button,
                       self.default_output_button, self.run_button):
            button.configure(state="disabled")

        def worker():
            try:
                result = analyze(image, model, output_root=destination,
                                 status=lambda msg: self.events.put(("status", msg)))
                self.events.put(("done", result))
            except Exception as exc:
                self.events.put(("error", f"{type(exc).__name__}: {exc}"))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "status":
                    self.status.set(value)
                elif kind == "done":
                    self.output, meta, self.results = value
                    self.refresh()
                    s = meta["detection_settings"]
                    self.summary.set(
                        f"Detected spots: {meta['spot_count']} | "
                        f"threshold: {s['metric_threshold']:.3g} | "
                        f"min distance: {s['peak_min_distance']} px (512 grid) | "
                        f"Device: {meta['device']}"
                        + ("\n" + " / ".join(meta["notes"]) if meta["notes"] else ""))
                    self.open_button.configure(state="normal")
                    self.finish()
                elif kind == "error":
                    self.status.set("분석 실패")
                    self.finish()
                    messagebox.showerror("Detector 오류", value)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def finish(self):
        self.busy = False
        for button in (self.model_button, self.image_button, self.output_button,
                       self.default_output_button, self.run_button):
            button.configure(state="normal")

    def on_resize(self, _event):
        if self.resize_after is not None:
            self.root.after_cancel(self.resize_after)
        self.resize_after = self.root.after(100, self.refresh)

    def refresh(self):
        self.resize_after = None
        if not self.results:
            return
        self.photos = []
        for panel, arr in zip(self.panels, self.results):
            if arr is None:
                panel.configure(image="")
                continue
            if arr.ndim == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(arr)
            img.thumbnail((max(30, panel.winfo_width()-8), max(30, panel.winfo_height()-8)),
                          Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            panel.configure(image=photo)
            self.photos.append(photo)

    def open_output(self):
        if not self.output:
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(self.output))
            else:
                import subprocess
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.output)])
        except OSError:
            messagebox.showinfo("결과 폴더", str(self.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Input LEED image")
    parser.add_argument("--model", type=Path, help="V4.3 checkpoint (best_f1.pt)")
    parser.add_argument("--output", type=Path, help="Parent folder for results")
    args = parser.parse_args()
    if args.image or args.model or args.output:
        if not (args.image and args.model):
            parser.error("--image and --model are required together")
        analyze(args.image, args.model, args.output)
    else:
        root = tk.Tk()
        DetectorApp(root)
        root.mainloop()


if __name__ == "__main__":
    main()
