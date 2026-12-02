#!/usr/bin/env python3
"""Compare 2DGS rendered depth with the renderer's true depth, per view, on Replica."""
import os, sys
GS = os.path.expanduser("~/textureless-recon/third_party/2d-gaussian-splatting")
sys.path.insert(0, GS)
import numpy as np, torch
from argparse import ArgumentParser
from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
parser = ArgumentParser(); model = ModelParams(parser, sentinel=True); pipeline = PipelineParams(parser)
parser.add_argument("--iteration", default=-1, type=int)
args = get_combined_args(parser)
dataset, pipe = model.extract(args), pipeline.extract(args)
g = GaussianModel(dataset.sh_degree); scene = Scene(dataset, g, load_iteration=args.iteration, shuffle=False)
bg = torch.zeros(3, device="cuda")
cams = scene.getTrainCameras()
errs, psnrs = [], []
for i in np.linspace(0, len(cams) - 1, 10).round().astype(int):
    cam = cams[i]
    with torch.no_grad():
        pkg = render(cam, g, pipe, bg)
    D = pkg["surf_depth"][0].cpu().numpy()
    T = np.load(os.path.join(args.source_path, "depth", cam.image_name + ".npy"))
    ok = T > 0
    e = np.abs(D[ok] - T[ok])
    mse = torch.mean((pkg["render"].clamp(0, 1) - cam.original_image.cuda()) ** 2).item()
    psnrs.append(-10 * np.log10(mse)); errs.append(e)
    s = D[ok] - T[ok]; print(f"   too close (>5cm in front): {100 * (s < -0.05).mean():.0f}% | too far (>5cm behind): {100 * (s > 0.05).mean():.0f}%")
    print(f"view {cam.image_name}: depth error median {100 * np.median(e):.1f} cm | 90% {100 * np.percentile(e, 90):.1f} cm | "
          f">5 cm: {100 * (e > 0.05).mean():.0f}% | PSNR {psnrs[-1]:.1f} dB")
e = np.concatenate(errs)
print(f"ALL: depth error median {100 * np.median(e):.1f} cm | >5 cm: {100 * (e > 0.05).mean():.0f}% | mean PSNR {np.mean(psnrs):.1f} dB")
