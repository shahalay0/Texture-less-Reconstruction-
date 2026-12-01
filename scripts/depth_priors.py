#!/usr/bin/env python3
"""Depth Anything V2 (Large) relative depth for DTU scans, at the 2DGS training size (777x581).
Usage: python scripts/depth_priors.py 69 65 97 ...   (run in the depthenv environment)"""
import os, sys, glob, time
import numpy as np, torch
from PIL import Image
from transformers import pipeline
PROJ = os.path.expanduser("~/textureless-recon")
W, H = 777, 581
pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Large-hf", device=0)
for s in sys.argv[1:]:
    imgs = sorted(glob.glob(f"{PROJ}/data/dtu/DTU/scan{s}/images/*.png"))
    out = f"{PROJ}/priors/depth/scan{s}"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    for path in imgs:
        img = Image.open(path).convert("RGB").resize((W, H), Image.BICUBIC)
        with torch.no_grad():
            pred = pipe(img)["predicted_depth"]
        pred = pred.squeeze().float().cpu().numpy()
        pred = np.asarray(Image.fromarray(pred).resize((W, H), Image.BILINEAR), dtype=np.float32)
        np.save(f"{out}/{os.path.splitext(os.path.basename(path))[0]}.npy", pred.astype(np.float16))
    print(f"scan{s}: {len(imgs)} images in {time.time() - t0:.0f}s -> {out}", flush=True)
