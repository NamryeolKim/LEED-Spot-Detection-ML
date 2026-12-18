#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LEED dataset generator V7.2 (all-spot GT, deterministic nested datasets, synthetic radial background only, settings save/load).

V6-compatible 512 x 512 image / heatmap / mask / metadata / spots layout.
All valid lattice positions are rendered and labelled; no random removal,
no SNR threshold. Empirical gun-centred radial background plus sensor noise.
SNR is an approximate peak statistic for analysis only.

Up to four nested training sets, with fixed independent validation and test
sets. The same seed, ordered mask references and rendering parameters produce
the same sample for each (split, index), independent of dataset sizes.

Windows: pip install numpy opencv-python scipy
Run: python leed_dataset_generator_v7_2_canonical_512.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
import threading
import shutil
import queue
import hashlib
import tempfile
from datetime import datetime
import scipy
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label, binary_dilation, binary_closing, binary_fill_holes

import tkinter as tk
from tkinter import filedialog, messagebox, ttk


# =============================================================================
# Unicode-safe image I/O
# =============================================================================

def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
    path = str(path)
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, img):
    path = str(path)
    ext = Path(path).suffix
    if not ext:
        ext = ".png"
        path += ext

    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False

    try:
        buf.tofile(path)
        return True
    except Exception:
        return False


# =============================================================================
# Helpers
# =============================================================================

def ensure_dirs(root: Path, split: str):
    for sub in ["images", "heatmaps", "masks", "metadata", "spots"]:
        (root / split / sub).mkdir(parents=True, exist_ok=True)


def normalize01(x):
    x = np.asarray(x, np.float32)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros_like(x, np.float32)

    lo, hi = np.percentile(finite, [1, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)


# =============================================================================
# Physics-inspired synthetic generator
# =============================================================================

def random_lattice():
    kind = random.choice(["hexagonal", "square", "rectangular", "oblique"])
    base = random.uniform(28, 72)
    rot = math.radians(random.uniform(0, 180))

    if kind == "hexagonal":
        ratio = random.uniform(0.95, 1.05)
        angle = math.radians(random.choice([60, 120]) + random.uniform(-3, 3))
    elif kind == "square":
        ratio = random.uniform(0.95, 1.05)
        angle = math.radians(90 + random.uniform(-3, 3))
    elif kind == "rectangular":
        ratio = random.uniform(1.15, 1.9)
        angle = math.radians(90 + random.uniform(-4, 4))
    else:
        ratio = random.uniform(0.75, 1.5)
        angle = math.radians(random.uniform(50, 130))

    b1 = np.array([base, 0.0], np.float32)
    b2 = np.array([
        base * ratio * math.cos(angle),
        base * ratio * math.sin(angle)
    ], np.float32)

    R = np.array([
        [math.cos(rot), -math.sin(rot)],
        [math.sin(rot),  math.cos(rot)]
    ], np.float32)

    b1 = R @ b1
    b2 = R @ b2
    return kind, b1, b2


def apply_distortion(xy, center, strength, size):
    p = np.asarray(xy, np.float32) - center
    x = p[:, 0] / size
    y = p[:, 1] / size

    a1, a2, a3, a4 = [random.uniform(-strength, strength) for _ in range(4)]
    dx = size * (a1 * x * y + a2 * x * x)
    dy = size * (a3 * x * y + a4 * y * y)

    q = np.column_stack([p[:, 0] + dx, p[:, 1] + dy]) + center
    return q, [a1, a2, a3, a4]


def add_gaussian(img, x, y, amp, sx, sy, angle):
    h, w = img.shape
    R = int(max(5, math.ceil(4 * max(sx, sy))))
    x1, x2 = max(0, int(x) - R), min(w, int(x) + R + 1)
    y1, y2 = max(0, int(y) - R), min(h, int(y) + R + 1)
    if x2 <= x1 or y2 <= y1:
        return

    yy, xx = np.mgrid[y1:y2, x1:x2]
    ct, st = math.cos(angle), math.sin(angle)
    dx, dy = xx - x, yy - y
    xr = ct * dx + st * dy
    yr = -st * dx + ct * dy
    g = amp * np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
    img[y1:y2, x1:x2] += g.astype(np.float32)


def add_heatmap_peak(hm, x, y, sigma=3.0):
    h, w = hm.shape
    R = int(max(4, math.ceil(4 * sigma)))
    x1, x2 = max(0, int(x) - R), min(w, int(x) + R + 1)
    y1, y2 = max(0, int(y) - R), min(h, int(y) + R + 1)
    if x2 <= x1 or y2 <= y1:
        return

    yy, xx = np.mgrid[y1:y2, x1:x2]
    g = np.exp(-0.5 * (((xx - x) / sigma) ** 2 + ((yy - y) / sigma) ** 2))
    hm[y1:y2, x1:x2] = np.maximum(hm[y1:y2, x1:x2], g.astype(np.float32))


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
    for _ in range(iterations):
        sample=pts[np.random.choice(n,min(sample_size,n),replace=False)]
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


def extract_reference_mask(image_path):
    img=imread_unicode(image_path,cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f'이미지를 읽을 수 없습니다: {image_path}')
    gray_norm=make_normalized_gray_from_input(img)
    ellipse=detect_screen_v2_on_normalized(gray_norm)
    if ellipse is None:
        raise RuntimeError(f'Screen ellipse 검출 실패: {Path(image_path).name}')
    h,w=gray_norm.shape
    screen=np.zeros((h,w),np.uint8)
    cv2.ellipse(screen,ellipse,255,-1)
    green=img[:,:,1].astype(np.float32)
    gun_bool=equipment_mask_legacy(green)
    gun=(gun_bool.astype(np.uint8)*255)
    usable=screen.copy(); usable[gun>0]=0
    return {'path':str(image_path),'screen':screen,'gun':gun,'usable':usable,'ellipse':ellipse,'shape':(h,w)}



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


def canonicalize_reference_record(record, size=512, margin=1.08):
    roi = screen_square_roi_from_ellipse(record['ellipse'], record['shape'], margin=margin)

    screen = crop_square_with_padding(record['screen'], roi,
                                      interpolation=cv2.INTER_NEAREST,
                                      output_size=size)
    gun = crop_square_with_padding(record['gun'], roi,
                                   interpolation=cv2.INTER_NEAREST,
                                   output_size=size)
    usable = crop_square_with_padding(record['usable'], roi,
                                      interpolation=cv2.INTER_NEAREST,
                                      output_size=size)

    screen = ((screen > 127).astype(np.uint8) * 255)
    gun = ((gun > 127).astype(np.uint8) * 255)
    usable = ((usable > 127).astype(np.uint8) * 255)
    return usable, screen, gun, roi


def resize_reference_mask(record, size):
    usable, screen, gun, roi = canonicalize_reference_record(record, size=size, margin=1.08)
    return usable, screen, gun


def save_reference_preview(record,out_dir,index):
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    img=imread_unicode(record['path'],cv2.IMREAD_COLOR)
    overlay=img.copy()
    cnts,_=cv2.findContours(record['screen'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if cnts: cv2.drawContours(overlay,[max(cnts,key=cv2.contourArea)],-1,(0,255,255),3)
    gcnts,_=cv2.findContours(record['gun'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if gcnts: cv2.drawContours(overlay,[max(gcnts,key=cv2.contourArea)],-1,(0,255,0),3)
    stem=Path(record['path']).stem
    imwrite_unicode(out_dir/f'{index:03d}_{stem}_screen.png',record['screen'])
    imwrite_unicode(out_dir/f'{index:03d}_{stem}_gun.png',record['gun'])
    imwrite_unicode(out_dir/f'{index:03d}_{stem}_usable.png',record['usable'])
    imwrite_unicode(out_dir/f'{index:03d}_{stem}_overlay.png',overlay)

    can_usable, can_screen, can_gun, roi = canonicalize_reference_record(record, size=512, margin=1.08)
    can_img = crop_square_with_padding(img, roi, interpolation=cv2.INTER_AREA,
                                       output_size=512)
    can_overlay = can_img.copy()

    cc,_ = cv2.findContours(can_screen, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cc:
        cv2.drawContours(can_overlay,[max(cc,key=cv2.contourArea)],-1,(0,255,255),2)

    gg,_ = cv2.findContours(can_gun, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if gg:
        cv2.drawContours(can_overlay,[max(gg,key=cv2.contourArea)],-1,(0,255,0),2)

    imwrite_unicode(out_dir/f'{index:03d}_{stem}_canonical_input.png', can_img)
    imwrite_unicode(out_dir/f'{index:03d}_{stem}_canonical_mask.png', can_usable)
    imwrite_unicode(out_dir/f'{index:03d}_{stem}_canonical_overlay.png', can_overlay)


def gun_background_center(screen_mask, gun_mask):
    """Estimate the gun head near the screen centre, not the stem centroid."""
    ys, xs = np.nonzero(screen_mask)
    size = screen_mask.shape[0]
    if not len(xs):
        raise ValueError("Screen mask is empty.")
    cx, cy = float(xs.mean()), float(ys.mean())
    gun = ((gun_mask > 0) & (screen_mask > 0)).astype(np.uint8)
    yy, xx = np.ogrid[:size, :size]
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    # Prioritize interior pixels near the screen centre, where the gun head
    # normally lies. If the gun cannot be found, fall back explicitly.
    distance = cv2.distanceTransform(gun, cv2.DIST_L2, 5)
    score = distance / (1.0 + r2 / (0.12 * size) ** 2)
    score[r2 > (0.30 * size) ** 2] = 0
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    if score[iy, ix] <= 0:
        return cx, cy, "screen_center_fallback"
    return float(ix), float(iy), "gun_mask_interior_near_screen_center"


def radial_background(size, screen_mask, gun_mask, strength_min, strength_max):
    # Independent from reciprocal-lattice origin. A broad diffuse tail and
    # narrow core model empirical illumination, not a scattering calculation.
    xg, yg, method = gun_background_center(screen_mask, gun_mask)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    scale = size / 512.0
    phi = random.uniform(0, math.pi)
    ct, st = math.cos(phi), math.sin(phi)
    dx, dy = xx - xg, yy - yg
    aspect = random.uniform(0.85, 1.15)
    xr = ct * dx + st * dy
    yr = -st * dx + ct * dy
    rho2 = xr * xr + (yr / aspect) ** 2
    floor = random.uniform(0.035, 0.10)
    amplitude = random.uniform(strength_min, strength_max)
    core_fraction = random.uniform(0.30, 0.65)
    sigma = random.uniform(30, 85) * scale
    tail_radius = random.uniform(75, 160) * scale
    exponent = random.uniform(1.0, 2.1)
    core = amplitude * core_fraction
    tail = amplitude * (1 - core_fraction)
    background = floor + core * np.exp(-rho2 / (2 * sigma ** 2))
    background += tail * (1 + rho2 / tail_radius ** 2) ** (-exponent)
    meta = {
        "model": "gaussian_plus_power_law",
        "center_px": [xg, yg], "center_method": method,
        "floor": floor, "core_amplitude": core, "core_sigma_px": sigma,
        "tail_amplitude": tail, "tail_radius_px": tail_radius,
        "tail_exponent": exponent, "aspect_ratio": aspect,
        "rotation_rad": phi,
    }
    return background.astype(np.float32), meta


def generate_sample(size=512,
                    mask_library=None,
                    spot_sigma_min=3.0,
                    spot_sigma_max=7.0,
                    heatmap_sigma_min=2.5,
                    heatmap_sigma_max=4.0,
                    hkmax_min=3,
                    hkmax_max=5,
                    intensity_min=0.05,
                    intensity_max=1.0,
                    radial_strength_min=0.25,
                    radial_strength_max=0.75,
                    order_decay=0.0):
    if not mask_library:
        raise RuntimeError("실제 reference mask library가 비어 있습니다.")
    ref = random.choice(mask_library)
    if "_canonical" in ref and ref["_canonical"][0] == size:
        usable, screen_mask, gun_mask, canonical_roi = ref["_canonical"][1]
    else:
        usable, screen_mask, gun_mask, canonical_roi = canonicalize_reference_record(ref, size=size, margin=1.08)
    geom = {
        "mask_reference": Path(ref["path"]).name,
        "canonical_size": int(size),
        "canonical_margin": 1.08,
        "source_shape": [int(ref["shape"][0]), int(ref["shape"][1])],
        "screen_square_roi_original": [float(x) for x in canonical_roi],
    }
    background, bg_meta = radial_background(
        size, screen_mask, gun_mask, radial_strength_min, radial_strength_max
    )
    img = background.copy()

    lattice_type, b1, b2 = random_lattice()
    # Preserve V6 lattice geometry (small variations + polynomial distortion).
    center = np.array([size * random.uniform(0.44, 0.56),
                       size * random.uniform(0.44, 0.56)], np.float32)
    raw_pts, meta_idx = [], []
    hkmax = random.randint(int(hkmax_min), int(hkmax_max))
    for h in range(-hkmax, hkmax + 1):
        for k in range(-hkmax, hkmax + 1):
            raw_pts.append(center + h * b1 + k * b2)
            meta_idx.append((h, k))
    raw_pts = np.asarray(raw_pts, np.float32)
    warped, distortion = apply_distortion(raw_pts, center,
        strength=random.uniform(0.0, 0.045), size=size)
    heatmap = np.zeros((size, size), np.float32)
    spots = []
    base_amp = random.uniform(0.75, 1.9)
    gref = math.sqrt(float(np.linalg.norm(b1)) * float(np.linalg.norm(b2)))

    for (h, k), p0, p in zip(meta_idx, raw_pts, warped):
        x, y = float(p[0]), float(p[1])
        ix, iy = int(round(x)), int(round(y))
        if not (0 <= ix < size and 0 <= iy < size):
            continue
        if usable[iy, ix] == 0:
            continue

        # No Bernoulli missing-spot selection. Intensity is continuous;
        # no SNR-dependent deletion in the image or the GT.
        relative = 10 ** random.uniform(math.log10(intensity_min),
                                         math.log10(intensity_max))
        rr = float(np.linalg.norm(h * b1 + k * b2)) / gref
        amp = base_amp * relative * math.exp(-order_decay * rr * rr)
        sx = random.uniform(spot_sigma_min, spot_sigma_max) * (1 + 0.020 * rr)
        sy = sx * random.uniform(0.72, 1.40)
        ang = random.uniform(0, math.pi)
        add_gaussian(img, x, y, amp, sx, sy, ang)
        hm_sigma = random.uniform(heatmap_sigma_min, heatmap_sigma_max)
        add_heatmap_peak(heatmap, x, y, sigma=hm_sigma)
        spots.append({
            "h": int(h), "k": int(k), "x": x, "y": y,
            "amplitude": float(amp), "sigma_x": float(sx), "sigma_y": float(sy),
            "angle_rad": float(ang), "heatmap_sigma": float(hm_sigma),
            "relative_intensity": float(relative),
            "ideal_x": float(p0[0]), "ideal_y": float(p0[1]),
            "g_over_gref": rr,
        })

    screen_f = (screen_mask > 0).astype(np.float32)
    gun_f = (gun_mask > 0).astype(np.float32)

    texture = cv2.GaussianBlur(
        np.random.normal(0, 1, (size, size)).astype(np.float32),
        (0, 0), sigmaX=random.uniform(8, 25))
    texture = normalize01(texture) - 0.5
    texture_amp = random.uniform(0.02, 0.12)
    img += texture_amp * texture
    img *= screen_f
    gun_transmission = random.uniform(0.02, 0.20)
    img[gun_f > 0] *= gun_transmission

    sigma_blur = random.uniform(0.25, 1.6)
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma_blur)
    img = np.clip(img, 0, None)

    shot_scale = random.uniform(0.01, 0.035)
    read_scale = random.uniform(0.005, 0.025)
    # Peak SNR estimate in linear units before percentile normalization/gamma.
    # Approximate attenuation of an isolated Gaussian under optical blur.
    # Mask-edge and overlap effects are not modelled in the numerator.
    for s in spots:
        ix, iy = int(round(s["x"])), int(round(s["y"]))
        sx, sy = s["sigma_x"], s["sigma_y"]
        peak = s["amplitude"] * sx * sy / math.sqrt(
            (sx * sx + sigma_blur ** 2) * (sy * sy + sigma_blur ** 2))
        noise_sd = math.sqrt(shot_scale ** 2 * (float(img[iy, ix]) + 0.03)
                             + read_scale ** 2)
        s["snr_peak_estimate"] = float(peak / noise_sd)
        s["background_linear"] = float(background[iy, ix])
    shot = np.random.normal(0, shot_scale, img.shape).astype(np.float32) * np.sqrt(img + 0.03)
    read = np.random.normal(0, read_scale, img.shape).astype(np.float32)
    img = normalize01(img + shot + read)
    gamma = random.uniform(0.75, 1.35)
    img = np.power(np.clip(img, 0, 1), gamma)
    heatmap *= (usable > 0).astype(np.float32)

    gv1, gv2 = float(np.linalg.norm(b1)), float(np.linalg.norm(b2))
    angle = math.degrees(math.acos(float(np.clip(np.dot(b1, b2) / (gv1 * gv2), -1, 1))))
    meta = {
        "lattice_type": lattice_type, "center_px": center.tolist(),
        "b1_px": b1.tolist(), "b2_px": b2.tolist(),
        "distortion_coefficients": distortion, "geometry": geom,
        "symmetry": {"nominal_rotation_order": {"hexagonal": 6, "square": 4,
                     "rectangular": 2, "oblique": 2}[lattice_type],
                     "basis_angle_deg": angle, "basis_length_ratio": gv2 / gv1,
                     "note": "Nominal Bravais symmetry; variations, masking and distortion apply. Intensities are not symmetry-constrained."},
        "background_model": bg_meta,
        "noise_model": {"shot_scale": shot_scale, "read_std": read_scale,
                        "texture_amplitude": texture_amp, "blur_sigma_px": sigma_blur,
                        "gun_transmission": gun_transmission, "gamma": gamma,
                        "snr_definition": "isolated blurred peak / expected local shot+read noise std before normalization; diagnostic only"},
        "generator_config": {
            "spot_sigma_min": float(spot_sigma_min), "spot_sigma_max": float(spot_sigma_max),
            "heatmap_sigma_min": float(heatmap_sigma_min), "heatmap_sigma_max": float(heatmap_sigma_max),
            "hkmax_min": int(hkmax_min), "hkmax_max": int(hkmax_max),
            "hkmax_selected": hkmax, "intensity_min": intensity_min, "intensity_max": intensity_max,
            "base_amplitude": base_amp, "order_decay": order_decay,
            "radial_strength_min": radial_strength_min, "radial_strength_max": radial_strength_max,
            "ground_truth_policy": "all_valid_lattice_spots",
            "snr_filtering": False,
        },
        "spots": spots,
    }
    return ((img * 255).astype(np.uint8), (heatmap * 255).astype(np.uint8),
            usable.astype(np.uint8), meta)


# =============================================================================
# Reproducible nested dataset generation
# =============================================================================
SPLIT_CODE = {"train": 0, "val": 1, "test": 2}
SPOT_FIELDS = ["h", "k", "x", "y", "amplitude", "sigma_x", "sigma_y",
               "angle_rad", "heatmap_sigma", "relative_intensity", "ideal_x",
               "ideal_y", "g_over_gref", "snr_peak_estimate", "background_linear"]
MANIFEST_FIELDS = ["id", "split", "n_spots", "lattice_type"]


def seed_sample(master_seed, split_code, index):
    # Reference segmentation has a separate domain (split_code=3).
    # Separate random streams per split/index guarantee independence from N.
    state = np.random.SeedSequence([int(master_seed), int(split_code), int(index)])
    py_seed, np_seed = [int(x) for x in state.generate_state(2)]
    random.seed(py_seed)
    np.random.seed(np_seed)
    return py_seed, np_seed


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def sample_paths(root, split, stem):
    return [root / split / sub / (stem + ext) for sub, ext in
            [("images", ".png"), ("heatmaps", ".png"), ("masks", ".png"),
             ("metadata", ".json"), ("spots", ".csv")]]


def validate_counts(train_counts, n_val, n_test, seed):
    if not 1 <= len(train_counts) <= 4 or any(n < 1 for n in train_counts):
        raise ValueError("학습 이미지 개수는 1~4개 세트, 각 1 이상이어야 합니다.")
    if len(set(train_counts)) != len(train_counts):
        raise ValueError("학습 이미지 개수는 서로 다르게 설정하세요.")
    if n_val < 1 or n_test < 1:
        raise ValueError("공통 Validation / Test는 각각 1장 이상이어야 합니다.")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed는 0~4294967295 사이 정수로 설정하세요.")


def validate_render(params):
    for key in ("spot_sigma", "heatmap_sigma"):
        lo, hi = params[key + "_min"], params[key + "_max"]
        if not (0 < lo <= hi <= 30):
            raise ValueError(f"{key}: 0 < min <= max <= 30")
    if not 1 <= params["hkmax_min"] <= params["hkmax_max"] <= 20:
        raise ValueError("hkmax: 1 <= min <= max <= 20")
    if not 0 < params["intensity_min"] <= params["intensity_max"] <= 10:
        raise ValueError("Intensity: 0 < min <= max <= 10")
    if not 0 <= params["radial_strength_min"] <= params["radial_strength_max"] <= 5:
        raise ValueError("Radial amplitude: 0 <= min <= max <= 5")
    if not 0 <= params["order_decay"] <= 1:
        raise ValueError("Order decay: 0~1")


def generate_datasets(run_root, train_counts, n_val, n_test, seed,
                      mask_library, params,
                      provenance=None, progress=None, settings=None):
    """Render each unique sample once; copy exact files into nested datasets."""
    validate_counts(train_counts, n_val, n_test, seed)
    validate_render(params)
    counts = sorted(train_counts)
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    if not mask_library:
        raise ValueError("유효한 reference mask가 없습니다.")
    if (run_root / "generation_status.json").exists():
        raise FileExistsError(f"기존 작업 폴더입니다: {run_root}")
    roots = {n: run_root / f"dataset_train_{n}" for n in counts}
    if any(p.exists() for p in roots.values()):
        raise FileExistsError("기존 데이터셋 폴더가 있습니다. 새 저장 폴더를 선택하세요.")
    write_json(run_root / "generation_status.json", {"status": "incomplete"})
    for ref in mask_library:
        ref["_canonical"] = (512, canonicalize_reference_record(ref, size=512, margin=1.08))
    for n, folder in roots.items():
        for split in SPLIT_CODE:
            ensure_dirs(folder, split)
        write_json(folder / "dataset_config.json", {
            "version": "V7.2-all-GT", "master_seed": seed, "train_count": n,
            "background_mode": "synthetic_radial_only",
            "validation_count": n_val, "test_count": n_test, "image_size": 512,
            "shared_split_policy": "fixed val/test and nested train prefixes",
            "sample_id": "3*split_index + split_code (train=0, val=1, test=2)",
            "render_parameters": params, "provenance": provenance or {},
            "numpy_version": np.__version__, "opencv_version": cv2.__version__,
            "scipy_version": scipy.__version__, "python_version": sys.version.split()[0],
            "settings": settings,
        })

    max_n = counts[-1]
    largest = roots[max_n]
    manifests = {n: [] for n in counts}
    total = max_n + n_val + n_test
    done = 0
    # Val/test and train use independent RNG streams.
    for split, n_split in [("val", n_val), ("test", n_test), ("train", max_n)]:
        code = SPLIT_CODE[split]
        for index in range(n_split):
            seeds = seed_sample(seed, code, index)
            image, heatmap, mask, meta = generate_sample(
                size=512, mask_library=mask_library, **params)
            stem = f"leed_{3 * index + code:06d}"
            meta["sample"] = {"id": stem, "split": split, "split_index": index,
                              "master_seed": seed, "python_seed": seeds[0],
                              "numpy_seed": seeds[1]}
            paths = sample_paths(largest, split, stem)
            for path, arr in zip(paths[:3], (image, heatmap, mask)):
                if not imwrite_unicode(path, arr):
                    raise RuntimeError(f"이미지 저장 실패: {path}")
            write_json(paths[3], meta)
            write_csv(paths[4], SPOT_FIELDS, meta["spots"])
            row = {"id": stem, "split": split, "n_spots": len(meta["spots"]),
                   "lattice_type": meta["lattice_type"]}
            manifests[max_n].append(row)
            for n in counts[:-1]:
                if split == "train" and index >= n:
                    continue
                for src, dst in zip(paths, sample_paths(roots[n], split, stem)):
                    shutil.copyfile(src, dst)
                manifests[n].append(row)
            done += 1
            if progress and (done == 1 or done % max(1, total // 1000) == 0 or done == total):
                progress(done, total, split)
    for n, folder in roots.items():
        write_csv(folder / "manifest.csv", MANIFEST_FIELDS, manifests[n])
    write_json(run_root / "generation_status.json", {
        "status": "complete", "master_seed": seed,
        "train_counts": counts, "validation_count": n_val, "test_count": n_test,
        "unique_images": total, "dataset_folders": [p.name for p in roots.values()],
    })
    return roots


# =============================================================================
# GUI
# =============================================================================

DEFAULT_RENDER = {
    "spot_sigma_min": 3.0, "spot_sigma_max": 7.0,
    "heatmap_sigma_min": 2.5, "heatmap_sigma_max": 4.0,
    "hkmax_min": 3, "hkmax_max": 5,
    "intensity_min": 0.05, "intensity_max": 1.0,
    "radial_strength_min": 0.25, "radial_strength_max": 0.75,
    "order_decay": 0.0,
}


def file_identity(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return {"name": Path(path).name, "sha256": h.hexdigest()}


SETTINGS_FORMAT = "LEED-generator-settings"
SETTINGS_SCHEMA = 2


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def environment_info():
    return {
        "generator_version": "V7.2-all-GT",
        "generator_sha256": file_identity(Path(__file__))["sha256"],
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "opencv_version": cv2.__version__,
        "scipy_version": scipy.__version__,
    }


def exact_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label}: 정수여야 합니다.")
    return value


def normalize_settings(raw, *, allow_legacy=True):
    """Validate all fields before changing GUI state; accept V7 dataset_config."""
    if not isinstance(raw, dict):
        raise ValueError("JSON 설정은 객체여야 합니다.")
    if isinstance(raw.get("settings"), dict):
        raw = raw["settings"]   # auto-generated dataset_config.json (V7.1+)
    legacy = raw.get("format") != SETTINGS_FORMAT
    if legacy:
        if not allow_legacy or not all(k in raw for k in
                ("train_count", "master_seed", "validation_count",
                 "test_count", "render_parameters")):
            raise ValueError("지원되지 않는 설정 파일 형식입니다.")
        if raw.get("version") not in ("V7-all-GT", "V7.1-all-GT", "V7.2-all-GT"):
            raise ValueError("지원되지 않는 데이터 생성기 버전입니다.")
        slots = [exact_int(raw["train_count"], "Train"), 0, 0, 0]
    else:
        if raw.get("schema_version") not in (1, SETTINGS_SCHEMA):
            raise ValueError("지원되지 않는 설정 파일 schema 버전입니다.")
        slots = raw.get("train_slots")
        if not isinstance(slots, list) or len(slots) != 4:
            raise ValueError("Train set 1~4 설정이 필요합니다.")
        slots = [exact_int(v, "Train set") for v in slots]
    if any(v < 0 for v in slots):
        raise ValueError("Train set에는 음수를 입력할 수 없습니다.")
    seed = exact_int(raw["master_seed"], "Seed")
    n_val = exact_int(raw["validation_count"], "Validation")
    n_test = exact_int(raw["test_count"], "Test")
    validate_counts([v for v in slots if v > 0], n_val, n_test, seed)
    if raw.get("image_size", 512) != 512:
        raise ValueError("이 프로그램은 512×512 설정만 지원합니다.")
    source_params = raw["render_parameters"]
    if not isinstance(source_params, dict) or set(source_params) != set(DEFAULT_RENDER):
        raise ValueError("생성 파라미터 항목이 현재 버전과 일치하지 않습니다.")
    params = {}
    for key in DEFAULT_RENDER:
        val = source_params[key]
        if key.startswith("hkmax"):
            params[key] = exact_int(val, key)
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{key}: 숫자여야 합니다.")
            if not math.isfinite(val):
                raise ValueError(f"{key}: 유한한 값이어야 합니다.")
            params[key] = float(val)
    validate_render(params)
    result = {
        "format": SETTINGS_FORMAT, "schema_version": SETTINGS_SCHEMA,
        "train_slots": slots, "master_seed": seed,
        "validation_count": n_val, "test_count": n_test, "image_size": 512,
        "render_parameters": params, "background_mode": "synthetic_radial_only",
    }
    if not legacy:
        if not isinstance(raw.get("output_dir"), str):
            raise ValueError("output_dir: 경로 문자열이 필요합니다.")
        result["output_dir"] = raw["output_dir"]
        refs = raw.get("reference_images")
        if not isinstance(refs, list) or not all(isinstance(v, str) and v for v in refs):
            raise ValueError("Reference 이미지 경로 목록이 잘못되었습니다.")
        result["reference_images"] = list(refs)
        for key in ("environment", "saved_at"):
            if key in raw:
                result[key] = raw[key]
        manifest = raw.get("input_manifest")
        if isinstance(manifest, dict):
            result["input_manifest"] = {
                "reference_files": manifest.get("reference_files", [])
            }
    # Compatibility only: older JSON may contain the now-removed feature.
    # Never load the old background files or their directory.
    manifest = raw.get("input_manifest")
    provenance = raw.get("provenance")
    if (raw.get("background_dir")
            or (isinstance(manifest, dict) and manifest.get("background_files"))
            or (isinstance(provenance, dict) and provenance.get("clean_backgrounds"))):
        result["legacy_background_removed"] = True
    return result, legacy


def write_settings(path, data):
    """Atomic JSON write; preserve original file if encoding/writing fails."""
    path = Path(path)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                dir=path.parent, prefix=".leed_settings_", suffix=".tmp",
                delete=False) as f:
            temp = Path(f.name)
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def read_settings(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return normalize_settings(json.load(f))


def input_manifest(refs):
    return {"reference_files": [
        {"path": str(p), **file_identity(p)} for p in refs
    ]}


def settings_warnings(settings):
    """Warn on missing paths, changed reference files or environment differences."""
    warnings = []
    if settings.get("legacy_background_removed"):
        warnings.append("이전 설정의 실제 배경 이미지 기능은 V7.2에서 삭제되었습니다. 이전에 해당 배경을 사용한 데이터는 동일하게 재생성되지 않습니다.")
    for path in settings.get("reference_images", []):
        if not Path(path).is_file():
            warnings.append(f"Reference 파일 없음: {path}")
    path = settings.get("output_dir", "")
    if path and not Path(path).is_dir():
        warnings.append(f"저장 폴더 없음: {path}")
    manifest = settings.get("input_manifest")
    if isinstance(manifest, dict):
        records = manifest.get("reference_files", [])
        if isinstance(records, list):
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                path = rec.get("path", "")
                if isinstance(path, str) and path and Path(path).is_file():
                    try:
                        if file_identity(path)["sha256"] != rec.get("sha256"):
                            warnings.append(f"입력 파일 내용 변경: {path}")
                    except OSError as exc:
                        warnings.append(f"입력 파일 확인 실패: {path} ({exc})")
    old_env = settings.get("environment")
    if isinstance(old_env, dict):
        current = environment_info()
        for key in current:
            if key in old_env and current[key] != old_env[key]:
                warnings.append(f"실행 환경 차이: {key}")
    return warnings


def next_run_folder(out, seed):
    base = Path(out) / f"LEED_V7_seed{seed}"
    if not base.exists():
        return base
    i = 2
    while True:
        candidate = Path(out) / f"{base.name}_run{i:02d}"
        if not candidate.exists():
            return candidate
        i += 1


class DatasetGeneratorGUI:
    def __init__(self, root):
        self.root = root
        root.title("LEED Dataset Generator V7.2 - All Spot GT")
        root.geometry("1000x830")
        root.minsize(820, 680)
        self.output_dir = tk.StringVar()
        self.reference_image_paths = []
        self.reference_summary = tk.StringVar(value="Reference 이미지: 0개")
        self.train_vars = [tk.StringVar(value=str(v)) for v in (1000, 2500, 5000, 0)]
        self.seed = tk.StringVar(value="42")
        self.n_val = tk.StringVar(value="500")
        self.n_test = tk.StringVar(value="500")
        self.render_vars = {key: tk.StringVar(value=str(value))
                            for key, value in DEFAULT_RENDER.items()}
        self.status = tk.StringVar(value="대기 중")
        self.events = queue.Queue()
        self.running = False
        self._build_ui()
        root.after(100, self._poll_events)
        root.protocol("WM_DELETE_WINDOW", self._close)

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="LEED Synthetic Dataset Generator V7.2",
                  font=("Arial", 15, "bold")).pack(anchor="w", pady=(0, 4))
        ttk.Label(main, text="512×512 · 모든 유효 회절점 GT · 전자총 중심 방사형 배경 · SNR은 기록만").pack(anchor="w")

        settings_frame = ttk.LabelFrame(main, text="데이터셋 생성 조건 (JSON)")
        settings_frame.pack(fill="x", pady=(8, 5))
        settings_row = ttk.Frame(settings_frame)
        settings_row.pack(fill="x", padx=8, pady=6)
        self.load_settings_btn = ttk.Button(
            settings_row, text="데이터셋 생성 조건 불러오기",
            command=self.load_settings)
        self.load_settings_btn.pack(side="left")
        self.save_settings_btn = ttk.Button(
            settings_row, text="데이터셋 생성 조건 저장",
            command=self.save_settings)
        self.save_settings_btn.pack(side="left", padx=8)
        ttk.Label(settings_frame, text="재생성: 이전 결과 폴더의 generation_settings.json 선택",
                  justify="left").pack(anchor="w", padx=8, pady=(0, 5))

        outfrm = ttk.LabelFrame(main, text="저장 폴더 / 실제 LEED 장비 마스크")
        outfrm.pack(fill="x", pady=5)
        row = ttk.Frame(outfrm); row.pack(fill="x", padx=8, pady=5)
        ttk.Entry(row, textvariable=self.output_dir).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="저장 폴더 선택", command=self.choose_output_dir).pack(side="left", padx=5)
        ttk.Button(row, text="폴더 열기", command=self.open_output_folder).pack(side="left")
        row = ttk.Frame(outfrm); row.pack(fill="x", padx=8, pady=5)
        ttk.Button(row, text="실제 Reference 이미지 선택", command=self.choose_reference_images).pack(side="left")
        ttk.Button(row, text="선택 비우기", command=self.clear_reference_images).pack(side="left", padx=6)
        ttk.Label(row, textvariable=self.reference_summary).pack(side="left", padx=6)

        basic = ttk.LabelFrame(main, text="비교 데이터셋 설정 (학습 이미지 수, 최대 4개 / 0은 사용 안 함)")
        basic.pack(fill="x", pady=5)
        grid = ttk.Frame(basic); grid.pack(fill="x", padx=8, pady=4)
        fields = [(f"Train set {i+1}", v) for i, v in enumerate(self.train_vars)]
        fields += [("공통 Validation 수", self.n_val), ("공통 Test 수", self.n_test),
                   ("Random seed", self.seed)]
        self._field_grid(grid, fields, 4)
        ttk.Label(basic, text="작은 train ⊂ 큰 train / 모든 세트의 val·test는 동일 / 서로 다른 split은 독립 생성").pack(anchor="w", padx=8, pady=(0, 5))

        render = ttk.LabelFrame(main, text="Spot / Heatmap / 방사형 Background 설정")
        render.pack(fill="x", pady=5)
        grid = ttk.Frame(render); grid.pack(fill="x", padx=8, pady=4)
        labels = {
            "spot_sigma_min": "Spot sigma min (px)", "spot_sigma_max": "Spot sigma max (px)",
            "heatmap_sigma_min": "GT sigma min (px)", "heatmap_sigma_max": "GT sigma max (px)",
            "hkmax_min": "hkmax min", "hkmax_max": "hkmax max",
            "intensity_min": "상대 intensity min", "intensity_max": "상대 intensity max",
            "radial_strength_min": "Radial amplitude min", "radial_strength_max": "Radial amplitude max",
            "order_decay": "회절 차수 감쇠 (0=OFF)",
        }
        self._field_grid(grid, [(labels[k], v) for k, v in self.render_vars.items()], 4)

        ttk.Label(main, text="권장: 먼저 Train 20 / Val 5 / Test 5로 이미지와 마스크를 확인하세요.\n"
                             "SNR / symmetry 정보는 CSV·JSON 기록용이며 정답 제거에는 사용하지 않습니다.",
                  justify="left").pack(anchor="w", pady=5)
        prog = ttk.Frame(main); prog.pack(fill="x", pady=5)
        self.progress = ttk.Progressbar(prog, maximum=100, mode="determinate")
        self.progress.pack(fill="x")
        ttk.Label(prog, textvariable=self.status).pack(anchor="w")
        self.start_btn = ttk.Button(main, text="데이터셋 생성 시작", command=self.start_generation)
        self.start_btn.pack(anchor="w", pady=4)
        self.log = tk.Text(main, height=8, wrap="word")
        self.log.pack(fill="both", expand=True)

    @staticmethod
    def _field_grid(grid, fields, columns):
        for i, (label_text, var) in enumerate(fields):
            cell = ttk.Frame(grid)
            cell.grid(row=i // columns, column=i % columns, sticky="w", padx=8, pady=3)
            ttk.Label(cell, text=label_text).pack(anchor="w")
            ttk.Entry(cell, textvariable=var, width=18).pack(anchor="w")

    def choose_output_dir(self):
        path = filedialog.askdirectory(title="데이터셋 저장 폴더 선택")
        if path:
            self.output_dir.set(path)

    def choose_reference_images(self):
        files = filedialog.askopenfilenames(
            title="Screen/electron-gun mask 추출용 실제 LEED 이미지 선택",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if files:
            self.reference_image_paths = sorted(set(files), key=lambda p: (Path(p).name.casefold(), p))
            self.reference_summary.set(f"Reference 이미지: {len(self.reference_image_paths)}개")

    def clear_reference_images(self):
        self.reference_image_paths = []
        self.reference_summary.set("Reference 이미지: 0개")

    def open_output_folder(self):
        path = self.output_dir.get().strip()
        if not path or not Path(path).is_dir():
            messagebox.showwarning("알림", "기존 저장 폴더를 먼저 선택하세요.")
            return
        try:
            if os.name == "nt":
                os.startfile(path)
            else:
                import subprocess
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])
        except Exception as exc:
            messagebox.showerror("오류", str(exc))

    def write_log(self, msg):
        self.log.insert("end", str(msg) + "\n")
        self.log.see("end")

    def capture_settings(self):
        # No folders need to exist to save a reusable parameter preset.
        raw = {
            "format": SETTINGS_FORMAT, "schema_version": SETTINGS_SCHEMA,
            "train_slots": [int(v.get()) for v in self.train_vars],
            "master_seed": int(self.seed.get()),
            "validation_count": int(self.n_val.get()),
            "test_count": int(self.n_test.get()),
            "image_size": 512,
            "render_parameters": {k: (int(v.get()) if k.startswith("hkmax") else float(v.get()))
                                  for k, v in self.render_vars.items()},
            "output_dir": self.output_dir.get().strip(),
            "background_mode": "synthetic_radial_only",
            "reference_images": list(self.reference_image_paths),
            "saved_at": now_iso(), "environment": environment_info(),
        }
        return normalize_settings(raw)[0]

    def save_settings(self):
        if self.running:
            return
        try:
            data = self.capture_settings()
            path = filedialog.asksaveasfilename(
                title="데이터셋 생성 조건 저장", defaultextension=".json",
                initialfile="leed_v7_2_settings.json",
                filetypes=[("JSON settings", "*.json"), ("All files", "*.*")])
            if not path:
                return
            # If current inputs are available, record their exact file hashes.
            if all(Path(p).is_file() for p in data["reference_images"]):
                data["input_manifest"] = input_manifest(data["reference_images"])
            write_settings(path, data)
            self.write_log(f"설정 저장 완료: {path}")
            messagebox.showinfo("설정 저장", f"설정을 저장했습니다.\n{path}")
        except Exception as exc:
            messagebox.showerror("설정 저장 오류", str(exc))

    def load_settings(self):
        if self.running:
            return
        path = filedialog.askopenfilename(
            title="데이터셋 생성 조건 불러오기 (generation_settings.json)",
            filetypes=[("JSON settings", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            data, legacy = read_settings(path)
            warnings = settings_warnings(data)
            # Apply only after all numerical fields and schema have validated.
            for var, count in zip(self.train_vars, data["train_slots"]):
                var.set(str(count))
            self.seed.set(str(data["master_seed"]))
            self.n_val.set(str(data["validation_count"]))
            self.n_test.set(str(data["test_count"]))
            for key, value in data["render_parameters"].items():
                self.render_vars[key].set(str(value))
            if legacy:
                warnings.append("기존 V7 dataset_config.json: 해당 Train 수와 숫자 설정만 복원했습니다. Reference/저장 경로는 직접 선택하세요.")
            else:
                self.output_dir.set(data["output_dir"])
                # Preserve the order saved in JSON, for deterministic reference selection.
                self.reference_image_paths = list(data["reference_images"])
                self.reference_summary.set(f"Reference 이미지: {len(self.reference_image_paths)}개")
            self.write_log(f"설정 불러오기 완료: {path}")
            if warnings:
                for warning in warnings:
                    self.write_log(f"주의: {warning}")
                messagebox.showwarning("설정 복원 - 확인 필요",
                    "설정이 복원되었지만 아래 차이를 확인하세요.\n동일 데이터 재생성을 보장하지 않습니다.\n\n"
                    + "\n".join(warnings[:8]) + ("\n(나머지는 로그 참고)" if len(warnings) > 8 else ""))
            else:
                messagebox.showinfo("설정 복원", "저장된 설정을 불러왔습니다. 생성 시작을 누르면 새 결과 폴더에 생성합니다.")
        except Exception as exc:
            messagebox.showerror("설정 불러오기 오류", str(exc))

    def start_generation(self):
        if self.running:
            return
        try:
            settings = self.capture_settings()
            out = settings["output_dir"]
            if not out or not Path(out).is_dir():
                raise ValueError("저장 폴더를 선택하세요.")
            refs = tuple(settings["reference_images"])
            if not refs:
                raise ValueError("실제 LEED reference 이미지를 1개 이상 선택하세요.")
            missing = [p for p in refs if not Path(p).is_file()]
            if missing:
                raise ValueError("존재하지 않는 Reference 파일이 있습니다. 다시 선택하세요.\n" + "\n".join(missing[:5]))
            counts = [v for v in settings["train_slots"] if v > 0]
            n_val, n_test, seed = settings["validation_count"], settings["test_count"], settings["master_seed"]
            params = settings["render_parameters"]
            run_root = next_run_folder(out, seed)
        except Exception as exc:
            messagebox.showerror("설정 오류", str(exc))
            return

        self.running = True
        self.start_btn.config(state="disabled")
        self.save_settings_btn.config(state="disabled")
        self.load_settings_btn.config(state="disabled")
        self.progress["value"] = 0
        self.log.delete("1.0", "end")
        self.status.set("마스크 추출 준비 중...")
        self.write_log(f"저장 위치: {run_root}")
        self.write_log(f"Train: {sorted(counts)} / 공통 Val: {n_val} / Test: {n_test} / Seed: {seed}")
        self.write_log(f"고유 이미지 {max(counts)+n_val+n_test}장 생성, 총 {sum(counts)+len(counts)*(n_val+n_test)}장 저장")
        threading.Thread(target=self._worker,
            args=(run_root, counts, n_val, n_test, seed, params, refs, settings),
            daemon=True).start()

    def _worker(self, run_root, counts, n_val, n_test, seed, params, refs, settings):
        try:
            run_root.mkdir(parents=True, exist_ok=False)
            settings["input_manifest"] = input_manifest(refs)
            settings["saved_at"] = now_iso()
            write_settings(run_root / "generation_settings.json", settings)
            self.events.put(("log", "생성 조건 자동 저장: generation_settings.json"))
            masks = []
            ref_info = []
            for i, path in enumerate(refs):
                seed_sample(seed, 3, i)
                try:
                    rec = extract_reference_mask(path)
                    if not np.any(rec["usable"]):
                        raise ValueError("유효 영역 없음")
                    save_reference_preview(rec, run_root / "reference_masks", i)
                    ref_info.append(file_identity(path))
                    masks.append(rec)
                    self.events.put(("log", f"Mask 성공: {Path(path).name}"))
                except Exception as exc:
                    self.events.put(("log", f"Mask 실패: {Path(path).name} | {exc}"))
            if not masks:
                raise RuntimeError("모든 reference mask 추출 실패")
            self.events.put(("log", f"유효 마스크 {len(masks)}개 | 방사형 합성 배경만 사용"))
            generate_datasets(run_root, counts, n_val, n_test, seed,
                masks, params,
                provenance={"reference_masks": ref_info},
                settings=settings,
                progress=lambda c, t, s: self.events.put(("progress", (c, t, s))))
            self.events.put(("success", str(run_root.resolve())))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.events.put(("error", str(exc)))

    def _poll_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self.write_log(payload)
                elif kind == "progress":
                    cur, total, split = payload
                    self.progress["value"] = 100 * cur / total
                    self.status.set(f"{split}: 고유 이미지 {cur}/{total} ({100*cur/total:.1f}%)")
                elif kind in ("success", "error"):
                    self.running = False
                    self.start_btn.config(state="normal")
                    self.save_settings_btn.config(state="normal")
                    self.load_settings_btn.config(state="normal")
                    if kind == "success":
                        self.progress["value"] = 100
                        self.status.set("생성 완료")
                        self.write_log(f"완료: {payload}")
                        messagebox.showinfo("완료", f"데이터셋 생성 완료\n{payload}")
                    else:
                        self.status.set("오류 발생 (부분 결과는 학습에 사용하지 마세요)")
                        self.write_log(f"ERROR: {payload}")
                        messagebox.showerror("오류", payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _close(self):
        if self.running:
            messagebox.showwarning("생성 중", "데이터가 생성 중입니다. 완료 후 종료하세요.")
        else:
            self.root.destroy()


def main():
    root = tk.Tk()
    DatasetGeneratorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
