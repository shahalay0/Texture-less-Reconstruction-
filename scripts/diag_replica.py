#!/usr/bin/env python3
"""Diagnose a Replica evaluation: GT-vs-GT sanity, TSDF fusion of true depth (upper bound), error percentiles."""
import json, os, sys
import numpy as np, open3d as o3d, cv2
from scipy.spatial import cKDTree
o3d.utility.random.seed(0)
R = "data/replica_render/room0_t100"
GT = "data/replica/cull_replica_mesh/room0.ply"
REC = "results/replica/baseline/t100/train/ours_30000/fuse_post.ply"
meta = json.load(open(f"{R}/transforms_train.json"))
H, W = cv2.imread(f"{R}/{meta['frames'][0]['file_path']}.png").shape[:2]
f = W / (2 * np.tan(meta["camera_angle_x"] / 2))
cams = []
for fr in meta["frames"]:
    c2w = np.array(fr["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
    cams.append((np.linalg.inv(c2w), np.load(f"{R}/depth/{os.path.basename(fr['file_path'])}.npy")))

def project(P, w2c):
    Pc = P @ w2c[:3, :3].T + w2c[:3, 3]; z = Pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(f * Pc[:, 0] / z + W / 2).astype(np.int64); v = np.round(f * Pc[:, 1] / z + H / 2).astype(np.int64)
    return z, u, v, (z > 0.05) & (z < 6.0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

def gt_visible(P):
    seen = np.zeros(len(P), bool)
    for w2c, d in cams:
        z, u, v, ins = project(P, w2c); i = np.flatnonzero(ins & ~seen); dd = d[v[i], u[i]]
        seen[i[(dd > 0) & (np.abs(z[i] - dd) < 0.03)]] = True
    return seen

def in_frustum(P):
    k = np.zeros(len(P), bool)
    for w2c, _ in cams: k |= project(P, w2c)[3]
    return k

def behind_surface(P):
    """points that some camera sees more than 10 cm BEHIND the true surface (i.e. inside walls / outside the room)"""
    b = np.zeros(len(P), bool)
    for w2c, d in cams:
        z, u, v, ins = project(P, w2c); i = np.flatnonzero(ins); dd = d[v[i], u[i]]
        b[i[(dd > 0) & (z[i] > dd + 0.10)]] = True
        b[i[dd == 0]] = True
    return b

def sample(m, n=1000000):
    return np.asarray(m.sample_points_uniformly(n).points)

def evaluate(name, rec_pts, gt_pts):
    da = cKDTree(gt_pts).query(rec_pts, workers=-1)[0]; dc = cKDTree(rec_pts).query(gt_pts, workers=-1)[0]
    p = lambda x: " ".join(f"{q}%={100 * np.percentile(x, q):.2f}" for q in (50, 90, 99))
    print(f"[{name}] acc {100 * da.mean():.2f} cm ({p(da)}) | comp {100 * dc.mean():.2f} cm ({p(dc)}) | "
          f"rec points >10 cm off: {100 * (da > 0.10).mean():.1f}%")
    return da

gt_mesh = o3d.io.read_triangle_mesh(GT)
gt = sample(gt_mesh); gt = gt[gt_visible(gt)]
print(f"GT points visible to our cameras: {len(gt)}")
g2 = sample(gt_mesh); evaluate("1. GT vs GT (should be ~0)", g2[in_frustum(g2)], gt)

vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=0.01, sdf_trunc=0.04, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
intr = o3d.camera.PinholeCameraIntrinsic(W, H, f, f, W / 2, H / 2)
for (w2c, d), fr in zip(cams, meta["frames"]):
    rgb = cv2.cvtColor(cv2.imread(f"{R}/{fr['file_path']}.png"), cv2.COLOR_BGR2RGB)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb), o3d.geometry.Image(d.astype(np.float32)), depth_scale=1.0, depth_trunc=6.0, convert_rgb_to_intensity=False)
    vol.integrate(rgbd, intr, w2c)
tm = vol.extract_triangle_mesh(); t = sample(tm); evaluate("2. TSDF of TRUE depth (best possible, ~1 cm)", t[in_frustum(t)], gt)

rec_mesh = o3d.io.read_triangle_mesh(REC); r = sample(rec_mesh); r = r[in_frustum(r)]
da = evaluate("3. 2DGS baseline mesh", r, gt)
bs = behind_surface(r)
print(f"    2DGS points behind walls / in empty space (seen through holes): {100 * bs.mean():.1f}% | "
      f"acc without them: {100 * da[~bs].mean():.2f} cm")
