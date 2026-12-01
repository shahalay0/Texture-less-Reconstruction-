#!/usr/bin/env python3
"""Training-free, texture-gated depth fusion for 2DGS mesh extraction.

Renders 2DGS depth for every training view, aligns a monocular depth prior to it per view
(robust affine fit on textured, in-mask pixels; tries depth and inverse-depth interpretations),
blends depth = w * prior + (1 - w) * 2DGS with w = exp(-texture_score / (tau * tau_mult)),
then runs the usual 2DGS TSDF fusion and post-processing.
Modes: baseline (no change, sanity check), gated (ours), uniform (prior everywhere in the mask).
"""
import os, sys
GS = os.path.expanduser("~/textureless-recon/third_party/2d-gaussian-splatting")
sys.path.insert(0, GS)
import numpy as np, torch
import open3d as o3d
from argparse import ArgumentParser
from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.mesh_utils import GaussianExtractor, post_process_mesh

parser = ArgumentParser()
model = ModelParams(parser, sentinel=True)
pipeline = PipelineParams(parser)
parser.add_argument("--iteration", default=-1, type=int)
parser.add_argument("--mode", choices=["baseline", "gated", "uniform"], required=True)
parser.add_argument("--depth_prior_dir", default="")
parser.add_argument("--texture_dir", default="")
parser.add_argument("--gate_tau", type=float, default=1.2163521751062945e-04)
parser.add_argument("--tau_mult", type=float, default=1.0)
parser.add_argument("--out_name", required=True)
parser.add_argument("--voxel_size", type=float, default=0.004)
parser.add_argument("--sdf_trunc", type=float, default=0.016)
parser.add_argument("--depth_trunc", type=float, default=3.0)
parser.add_argument("--num_cluster", type=int, default=1)
args = get_combined_args(parser)
dataset, pipe = model.extract(args), pipeline.extract(args)
gaussians = GaussianModel(dataset.sh_degree)
scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")

ext = GaussianExtractor(gaussians, render, pipe, bg_color=bg)
ext.reconstruction(scene.getTrainCameras())


def robust_affine(x, y, iters=3):
    keep = np.ones(len(x), dtype=bool)
    A = np.stack([x, np.ones_like(x)], 1)
    sol = np.array([1.0, 0.0])
    for _ in range(iters):
        sol, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        r = np.abs(A @ sol - y)
        keep = r < 2.5 * np.median(r[keep]) + 1e-12
    return sol


errs, hyp_counts, gated_frac = [], {"depth": 0, "inverse": 0}, []
if args.mode != "baseline":
    rng = np.random.default_rng(0)
    for i, cam in enumerate(ext.viewpoint_stack):
        D = ext.depthmaps[i][0].numpy().astype(np.float64)
        H, W = D.shape
        P = np.load(os.path.join(args.depth_prior_dir, cam.image_name + ".npy")).astype(np.float64)
        S = np.load(os.path.join(args.texture_dir, cam.image_name + ".npy")).astype(np.float64)
        assert P.shape == (H, W) and S.shape == (H, W), f"size mismatch {P.shape} {S.shape} vs {(H, W)}"
        m = cam.gt_alpha_mask.reshape(H, W).cpu().numpy() > 0.5 if getattr(cam, "gt_alpha_mask", None) is not None else np.ones((H, W), bool)
        w_tex = np.exp(-S / (args.gate_tau * args.tau_mult))
        fit = m & (D > 0) & (w_tex < 0.5)
        if fit.sum() < 500:
            fit = m & (D > 0)
        idx = np.flatnonzero(fit)
        if len(idx) > 200000:
            idx = rng.choice(idx, 200000, replace=False)
        x, d = P.ravel()[idx], D.ravel()[idx]
        a1, b1 = robust_affine(x, d)
        cand = {"depth": a1 * P + b1}
        a2, b2 = robust_affine(x, 1.0 / d)
        inv = a2 * P + b2
        cand["inverse"] = np.where(inv > 1e-6, 1.0 / np.maximum(inv, 1e-6), 0.0)
        rel = {k: np.median(np.abs(v.ravel()[idx] - d) / d) for k, v in cand.items()}
        best = min(rel, key=rel.get)
        hyp_counts[best] += 1
        errs.append(rel[best])
        Pd = cand[best]
        w = np.where(m, 1.0 if args.mode == "uniform" else w_tex, 0.0)
        w = np.where(Pd > 0, w, 0.0)
        gated_frac.append(float((w[m] > 0.5).mean()) if m.any() else 0.0)
        fused = w * Pd + (1 - w) * D
        ext.depthmaps[i] = torch.from_numpy(fused.astype(np.float32))[None]
    print(f"[fuse] mode={args.mode} tau_mult={args.tau_mult} views={len(errs)} | prior read as {hyp_counts} | "
          f"aligned prior rel. error median {np.median(errs):.4f} (max {np.max(errs):.4f}) | "
          f"in-mask pixels using mostly prior: {100 * np.mean(gated_frac):.1f}%")
else:
    print("[fuse] mode=baseline (no change)")

mesh = ext.extract_mesh_bounded(voxel_size=args.voxel_size, sdf_trunc=args.sdf_trunc, depth_trunc=args.depth_trunc)
mesh = post_process_mesh(mesh, cluster_to_keep=args.num_cluster)
out_dir = os.path.join(args.model_path, "train", f"ours_{scene.loaded_iter}")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, f"fuse_{args.out_name}_post.ply")
o3d.io.write_triangle_mesh(out, mesh)
print(f"[fuse] saved {out} ({len(mesh.vertices)} vertices)")
