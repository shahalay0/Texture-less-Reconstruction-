#!/usr/bin/env python3
"""StableNormal-turbo normal priors for a folder of images (laptop version of the Colab step).
Saves one float16 (3, H, W) .npy per image, named after the image, in the model's raw convention.
Usage: python scripts/normal_priors.py <images_dir> <out_dir> [<images_dir> <out_dir> ...]  (depthenv)"""
import sys, os, glob, time, importlib
import numpy as np, torch
import diffusers
if importlib.util.find_spec("diffusers.models.controlnet") is None:
    sys.modules["diffusers.models.controlnet"] = importlib.import_module("diffusers.models.controlnets.controlnet")
from PIL import Image
predictor = torch.hub.load("Stable-X/StableNormal", "StableNormal_turbo", trust_repo=True)
args = sys.argv[1:]
for src, out in zip(args[0::2], args[1::2]):
    os.makedirs(out, exist_ok=True)
    imgs = sorted(glob.glob(f"{src}/*.png"))
    t0 = time.time()
    for path in imgs:
        img = Image.open(path).convert("RGB")
        with torch.no_grad():
            pred = predictor(img)
        pred = pred.convert("RGB").resize(img.size, Image.BILINEAR)
        n = np.asarray(pred).astype(np.float32) / 255.0 * 2.0 - 1.0
        n /= np.linalg.norm(n, axis=2, keepdims=True).clip(min=1e-6)
        np.save(f"{out}/{os.path.splitext(os.path.basename(path))[0]}.npy", n.transpose(2, 0, 1).astype(np.float16))
    print(f"{src}: {len(imgs)} images in {time.time() - t0:.0f}s -> {out}", flush=True)
