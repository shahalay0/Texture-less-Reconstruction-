#!/usr/bin/env python3
"""Find the axis convention that maps monocular prior normals onto 2DGS view-space normals.

Renders normals from a trained 2DGS model for a few views, then tries all 48 signed axis
permutations of the prior normals and reports the mean cosine agreement inside the object mask.
The winner is the value to pass as --prior_flip during training.
Usage (from anywhere):
  python scripts/check_normal_convention.py -s <scene> -m <trained model> --prior_dir <folder of .npy>
"""
import sys, os, itertools
GS = os.path.expanduser("~/textureless-recon/third_party/2d-gaussian-splatting")
sys.path.insert(0, GS)
import numpy as np, torch
import torch.nn.functional as F
from argparse import ArgumentParser
from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args

parser = ArgumentParser()
model = ModelParams(parser, sentinel=True)
pipeline = PipelineParams(parser)
parser.add_argument("--iteration", default=-1, type=int)
parser.add_argument("--prior_dir", required=True)
parser.add_argument("--views", default=8, type=int)
args = get_combined_args(parser)
dataset, pipe = model.extract(args), pipeline.extract(args)
gaussians = GaussianModel(dataset.sh_degree)
scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
bg = torch.zeros(3, device="cuda")

cams = scene.getTrainCameras()
picks = np.linspace(0, len(cams) - 1, args.views).round().astype(int)
combos = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product([1.0, -1.0], repeat=3):
        label = "".join(("+" if s > 0 else "-") + "xyz"[a] for a, s in zip(perm, signs))
        combos.append((label, perm, signs))
sums = {label: 0.0 for label, _, _ in combos}
good = {label: 0.0 for label, _, _ in combos}
count = 0.0

for i in picks:
    cam = cams[i]
    with torch.no_grad():
        pkg = render(cam, gaussians, pipe, bg)
    n_view = (pkg["rend_normal"].permute(1, 2, 0) @ cam.world_view_transform[:3, :3]).permute(2, 0, 1)
    n_view = n_view / n_view.norm(dim=0, keepdim=True).clamp(min=1e-6)
    H, W = n_view.shape[1:]
    raw = torch.from_numpy(np.load(os.path.join(args.prior_dir, cam.image_name + ".npy")).astype(np.float32)).cuda()
    if raw.shape[1:] != (H, W):
        raw = F.interpolate(raw[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    mask = (cam.gt_alpha_mask.reshape(H, W) > 0.5) if getattr(cam, "gt_alpha_mask", None) is not None else torch.ones(H, W, dtype=torch.bool, device="cuda")
    mask &= pkg["rend_alpha"].reshape(H, W) > 0.5
    count += mask.sum().item()
    for label, perm, signs in combos:
        p = torch.stack([s * raw[a] for a, s in zip(perm, signs)])
        p = p / p.norm(dim=0, keepdim=True).clamp(min=1e-6)
        cos = (p * n_view).sum(dim=0)[mask]
        sums[label] += cos.sum().item()
        good[label] += (cos > 0.9).sum().item()

ranked = sorted(sums, key=lambda k: -sums[k])
print(f"Checked {len(picks)} views, {int(count)} object pixels")
print(f"{'flip':>8} {'mean cos':>9} {'% within ~25 deg':>17}")
for label in ranked[:6]:
    print(f"{label:>8} {sums[label] / count:>9.3f} {100 * good[label] / count:>16.1f}%")
print(f"worst: {ranked[-1]} mean cos {sums[ranked[-1]] / count:.3f}")
print(f"\nUse:  --prior_flip {ranked[0]}")
