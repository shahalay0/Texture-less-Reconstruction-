#!/usr/bin/env python3
"""Render Replica room0 at controlled texture levels with Open3D ray casting.

Each vertex color c is blended toward the room's mean color m: albedo = m + t * (c - m),
for texture level t (1.0 = original, 0.0 = completely plain). All levels use identical
geometry, cameras, lighting (two ceiling point lights with shadows + ambient) and noise
seeds, so texture is the only thing that changes.
Outputs per level: images/*.png, depth/*.npy, transforms_train.json / transforms_test.json
(NeRF-synthetic format, which 2DGS reads), points3d.ply (random init inside the room).
Use --check to compare our render of frame 0 against Replica's original depth.
"""
import argparse, json, os
import numpy as np, open3d as o3d, cv2

ap = argparse.ArgumentParser()
ap.add_argument("--mesh", default="data/replica/cull_replica_mesh/room0.ply")
ap.add_argument("--traj", default="data/replica/room0/traj.txt")
ap.add_argument("--levels", default="1.0,0.3,0.1,0.0")
ap.add_argument("--frames", default="0:1000:10", help="start:stop:step into the 2000-pose trajectory")
ap.add_argument("--width", type=int, default=600)
ap.add_argument("--height", type=int, default=340)
ap.add_argument("--ss", type=int, default=2, help="supersampling factor (anti-aliasing)")
ap.add_argument("--noise", type=float, default=0.01, help="Gaussian sensor noise std (0-1 scale)")
ap.add_argument("--out", default="data/replica_render/room0")
ap.add_argument("--init_points", type=int, default=100000)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()

FX_FULL, W_FULL = 600.0, 1200
mesh = o3d.io.read_triangle_mesh(a.mesh)
mesh.compute_vertex_normals()
V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles).astype(np.int64)
C = np.asarray(mesh.vertex_colors); N = np.asarray(mesh.vertex_normals)
scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
T = np.loadtxt(a.traj).reshape(-1, 4, 4)
lo, hi = V.min(0), V.max(0); ctr = (lo + hi) / 2
LIGHTS = [np.array([ctr[0] - 1.5, ctr[1], hi[2] - 0.3]), np.array([ctr[0] + 1.5, ctr[1], hi[2] - 0.3])]
AMBIENT, DIFFUSE = 0.35, 0.65 / len(LIGHTS)


def intrinsics(w, h):
    f = FX_FULL * w / W_FULL
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])


def cast(o, d):
    r = o3d.core.Tensor(np.concatenate([o, d], 1).astype(np.float32))
    return scene.cast_rays(r)


def render(c2w, albedo, w, h):
    w2c = np.linalg.inv(c2w)
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(intrinsics(w, h)), o3d.core.Tensor(w2c), w, h)
    ans = scene.cast_rays(rays)
    r = rays.numpy().reshape(-1, 6)
    t = ans["t_hit"].numpy().reshape(-1)
    hit = np.flatnonzero(np.isfinite(t))
    pid = ans["primitive_ids"].numpy().reshape(-1)[hit].astype(np.int64)
    uv = ans["primitive_uvs"].numpy().reshape(-1, 2)[hit]
    P = r[hit, :3] + t[hit, None] * r[hit, 3:]
    tri = F[pid]
    b = np.stack([1 - uv[:, 0] - uv[:, 1], uv[:, 0], uv[:, 1]], 1)[:, :, None]
    alb = (albedo[tri] * b).sum(1)
    n = (N[tri] * b).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    n[(n * r[hit, 3:]).sum(1) > 0] *= -1
    shade = np.full(len(hit), AMBIENT)
    for L in LIGHTS:
        l = L - P
        dist = np.linalg.norm(l, axis=1); l /= dist[:, None]
        s = cast(P + n * 1e-3, l)["t_hit"].numpy()
        visible = ~(s < dist - 1e-3)
        shade += DIFFUSE * np.clip((n * l).sum(1), 0, None) * visible
    img = np.zeros((h * w, 3)); depth = np.zeros(h * w)
    img[hit] = alb * shade[:, None]
    depth[hit] = (P @ w2c[:3, :3].T + w2c[:3, 3])[:, 2]
    return img.reshape(h, w, 3), depth.reshape(h, w)


if a.check:
    img, depth = render(T[0], C, 1200, 680)
    gt = cv2.imread("data/replica/room0/results/depth000000.png", -1).astype(np.float64) / 6553.5
    ok = (gt > 0) & (depth > 0)
    diff = np.abs(depth[ok] - gt[ok])
    print(f"[check] frame 0 depth vs Replica: median diff {1000 * np.median(diff):.1f} mm | "
          f"90th pct {1000 * np.percentile(diff, 90):.1f} mm | valid pixels {100 * ok.mean():.1f}%")
    orig = cv2.imread("data/replica/room0/results/frame000000.jpg")
    ours = (np.clip(img, 0, 1)[:, :, ::-1] * 255).astype(np.uint8)
    os.makedirs("results/replica_check", exist_ok=True)
    cv2.imwrite("results/replica_check/frame0_original_vs_ours.jpg", np.hstack([orig, ours]))
    print("[check] saved results/replica_check/frame0_original_vs_ours.jpg (left: Replica, right: ours)")
    raise SystemExit

start, stop, step = (int(x) for x in a.frames.split(":"))
ids = list(range(start, min(stop, len(T)), step))
mean = C.mean(0)
W, H, ss = a.width, a.height, a.ss
fovx = 2 * np.arctan(W / (2 * intrinsics(W, H)[0, 0]))
rng0 = np.random.default_rng(0)
init = lo + rng0.random((a.init_points, 3)) * (hi - lo)
for t_level in (float(x) for x in a.levels.split(",")):
    out = f"{a.out}_t{int(round(t_level * 100)):03d}"
    os.makedirs(f"{out}/images", exist_ok=True); os.makedirs(f"{out}/depth", exist_ok=True)
    albedo = mean + t_level * (C - mean)
    frames = []
    for k, i in enumerate(ids):
        img, _ = render(T[i], albedo, W * ss, H * ss)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        _, depth = render(T[i], albedo, W, H)
        img = img + np.random.default_rng(1000 + i).normal(0, a.noise, img.shape)
        name = f"{k:04d}"
        cv2.imwrite(f"{out}/images/{name}.png", (np.clip(img, 0, 1)[:, :, ::-1] * 255).round().astype(np.uint8))
        np.save(f"{out}/depth/{name}.npy", depth.astype(np.float32))
        c2w_gl = T[i] @ np.diag([1.0, -1.0, -1.0, 1.0])
        frames.append({"file_path": f"images/{name}", "transform_matrix": c2w_gl.tolist(), "replica_index": i})
    json.dump({"camera_angle_x": float(fovx), "frames": frames}, open(f"{out}/transforms_train.json", "w"), indent=1)
    json.dump({"camera_angle_x": float(fovx), "frames": []}, open(f"{out}/transforms_test.json", "w"), indent=1)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(init))
    pc.colors = o3d.utility.Vector3dVector(np.full_like(init, 0.5))
    pc.normals = o3d.utility.Vector3dVector(np.zeros_like(init))
    o3d.io.write_point_cloud(f"{out}/points3d.ply", pc)
    print(f"level {t_level:.2f}: {len(ids)} frames -> {out}", flush=True)
