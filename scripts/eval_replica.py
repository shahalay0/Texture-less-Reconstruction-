#!/usr/bin/env python3
"""Evaluate a reconstructed mesh against the Replica ground-truth mesh, restricted to what our cameras see.
GT points count only if visible in >= 1 of our views (depth test against the renderer's true depth);
reconstructed points are kept if they fall inside any camera frustum (floaters still count as errors).
Reports accuracy / completeness / Chamfer (cm) and F-score at given thresholds."""
import argparse, json, os, glob
import numpy as np, open3d as o3d, cv2
from scipy.spatial import cKDTree
o3d.utility.random.seed(0)

ap = argparse.ArgumentParser()
ap.add_argument("--rec", required=True)
ap.add_argument("--gt", default=os.path.expanduser("~/textureless-recon/data/replica/cull_replica_mesh/room0.ply"))
ap.add_argument("--render_dir", required=True, help="folder with transforms_train.json and depth/")
ap.add_argument("--n_points", type=int, default=1000000)
ap.add_argument("--thresholds", default="0.02,0.05")
ap.add_argument("--max_depth", type=float, default=6.0)
ap.add_argument("--tag", required=True)
ap.add_argument("--level", required=True)
ap.add_argument("--train_min", default="")
ap.add_argument("--csv", default=os.path.expanduser("~/textureless-recon/results/replica_results.csv"))
a = ap.parse_args()

meta = json.load(open(f"{a.render_dir}/transforms_train.json"))
H, W = cv2.imread(f"{a.render_dir}/{meta['frames'][0]['file_path']}.png").shape[:2]
f = W / (2 * np.tan(meta["camera_angle_x"] / 2))
cams = []
for fr in meta["frames"]:
    c2w = np.array(fr["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
    depth = np.load(f"{a.render_dir}/depth/{os.path.basename(fr['file_path'])}.npy")
    cams.append((np.linalg.inv(c2w), depth))

def project(P, w2c):
    Pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = Pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(f * Pc[:, 0] / z + W / 2).astype(np.int64)
        v = np.round(f * Pc[:, 1] / z + H / 2).astype(np.int64)
    inside = (z > 0.05) & (z < a.max_depth) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return z, u, v, inside

def gt_visible(P):
    seen = np.zeros(len(P), bool)
    for w2c, depth in cams:
        z, u, v, inside = project(P, w2c)
        idx = np.flatnonzero(inside & ~seen)
        d = depth[v[idx], u[idx]]
        seen[idx[(d > 0) & (np.abs(z[idx] - d) < 0.03)]] = True
    return seen

def in_frustum(P):
    keep = np.zeros(len(P), bool)
    for w2c, _ in cams:
        keep |= project(P, w2c)[3]
    return keep

def sample(path):
    m = o3d.io.read_triangle_mesh(path)
    return np.asarray(m.sample_points_uniformly(a.n_points).points) if len(m.triangles) else np.zeros((0, 3))

gt_all = sample(a.gt); gt = gt_all[gt_visible(gt_all)]
rec = sample(a.rec); rec = rec[in_frustum(rec)]
if len(rec) == 0:
    raise SystemExit("reconstruction is empty inside the camera views")
d_acc = cKDTree(gt_all).query(rec, workers=-1)[0]
d_comp = cKDTree(rec).query(gt, workers=-1)[0]
acc, comp = 100 * d_acc.mean(), 100 * d_comp.mean()
res = {"tag": a.tag, "level": a.level, "accuracy_cm": acc, "completeness_cm": comp, "chamfer_cm": (acc + comp) / 2}
for t in (float(x) for x in a.thresholds.split(",")):
    p, r = (d_acc < t).mean(), (d_comp < t).mean()
    res[f"fscore_{int(round(t * 100))}cm"] = 100 * 2 * p * r / max(p + r, 1e-9)
res["train_min"] = a.train_min
new = not os.path.exists(a.csv)
with open(a.csv, "a") as fh:
    if new: fh.write(",".join(res) + "\n")
    fh.write(",".join(str(v) for v in res.values()) + "\n")
print(f"RESULT replica {a.tag} t{a.level}: accuracy {acc:.2f} cm | completeness {comp:.2f} cm | Chamfer {res['chamfer_cm']:.2f} cm | "
      + " | ".join(f"{k} {v:.1f}" for k, v in res.items() if k.startswith("fscore")) + f"  (GT points seen: {len(gt)}, rec points kept: {len(rec)})")
