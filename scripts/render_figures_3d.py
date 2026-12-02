#!/usr/bin/env python3
"""Mesh comparison images and GIFs via Open3D ray casting (no display). Output: results/figures/"""
import json, os
import numpy as np, open3d as o3d, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

P = os.path.expanduser("~/textureless-recon"); OUT = f"{P}/results/figures"; os.makedirs(OUT, exist_ok=True)
CMAP = plt.get_cmap("turbo"); EMAX = 0.10

class Mesh:
    def __init__(self, path):
        self.legacy = o3d.io.read_triangle_mesh(path)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(self.legacy))
    def cast(self, K, w2c, W, H):
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(w2c), W, H)
        a = self.scene.cast_rays(rays)
        r = rays.numpy().reshape(-1, 6); t = a["t_hit"].numpy().reshape(-1); hit = np.isfinite(t)
        n = a["primitive_normals"].numpy().reshape(-1, 3)
        d = r[:, 3:] / np.linalg.norm(r[:, 3:], axis=1, keepdims=True)
        shade = 0.25 + 0.75 * np.abs((n * d).sum(1))
        pts = r[:, :3] + np.where(hit, t, 0)[:, None] * r[:, 3:]
        return hit, shade, pts

def render(mesh, K, w2c, W, H, gt=None):
    hit, shade, pts = mesh.cast(K, w2c, W, H)
    img = np.ones((H * W, 3))
    if gt is None:
        img[hit] = shade[hit, None] * 0.85
    else:
        dist = gt.scene.compute_distance(o3d.core.Tensor(pts[hit].astype(np.float32))).numpy()
        img[hit] = CMAP(np.clip(dist / EMAX, 0, 1))[:, :3] * (0.55 + 0.45 * shade[hit, None])
    return (np.clip(img, 0, 1).reshape(H, W, 3)[:, :, ::-1] * 255).astype(np.uint8)

def label(img, text):
    img = img.copy(); (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (0, 0), (tw + 12, th + 12), (255, 255, 255), -1)
    cv2.putText(img, text, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return img

def colorbar(width, height=46):
    bar = np.ones((height, width, 3), np.uint8) * 255
    grad = (np.array(CMAP(np.linspace(0, 1, width - 200)))[:, :3][:, ::-1] * 255).astype(np.uint8)
    bar[8:26, 100:width - 100] = grad[None]
    for txt, x in [("0 cm", 40), (f"{int(EMAX * 100)}+ cm", width - 95)]:
        cv2.putText(bar, txt, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(bar, "distance to ground-truth surface", (width // 2 - 140, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return bar

def gif(frames_bgr, path, ms, scale=0.6):
    ims = [Image.fromarray(cv2.cvtColor(cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)) for f in frames_bgr]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0, optimize=True)
    print("saved", os.path.basename(path), f"({os.path.getsize(path) / 1e6:.1f} MB)")

# ---------------- Replica ----------------
meta = json.load(open(f"{P}/data/replica_render/room0_t000/transforms_train.json"))
W, H = 600, 340; f = W / (2 * np.tan(meta["camera_angle_x"] / 2)); K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
w2cs = [np.linalg.inv(np.array(fr["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])) for fr in meta["frames"]]
gt = Mesh(f"{P}/data/replica/cull_replica_mesh/room0.ply")
TAGS = [("baseline", "2DGS"), ("uniform_l0.1", "uniform prior"), ("texture_l0.1", "gated prior (ours)")]
for L in ["000", "100"]:
    meshes = {t: Mesh(f"{P}/results/replica/{t}/t{L}/train/ours_30000/fuse_post.ply") for t, _ in TAGS}
    rows = []
    for vi in (25, 75):
        inp = cv2.imread(f"{P}/data/replica_render/room0_t{L}/images/{vi:04d}.png")
        rows.append(np.hstack([label(inp, f"input ({int(L)}% texture)")] + [label(render(meshes[t], K, w2cs[vi], W, H), n) for t, n in TAGS]))
        rows.append(np.hstack([label(render(gt, K, w2cs[vi], W, H), "ground truth")] + [label(render(meshes[t], K, w2cs[vi], W, H, gt), n + ": error") for t, n in TAGS]))
    grid = np.vstack(rows); grid = np.vstack([grid, colorbar(grid.shape[1])])
    cv2.imwrite(f"{OUT}/replica_meshes_t{L}.png", grid); print(f"saved replica_meshes_t{L}.png")
    if L == "000":
        frames = []
        for vi in range(0, len(w2cs), 2):
            inp = cv2.imread(f"{P}/data/replica_render/room0_t000/images/{vi:04d}.png")
            panel = np.hstack([label(inp, "input (0% texture)"), label(render(meshes["baseline"], K, w2cs[vi], W, H, gt), "2DGS: error"),
                               label(render(meshes["texture_l0.1"], K, w2cs[vi], W, H, gt), "gated prior (ours): error")])
            frames.append(np.vstack([panel, colorbar(panel.shape[1])]))
        gif(frames, f"{OUT}/replica_flythrough_t000.gif", 120)
fade = [label(cv2.imread(f"{P}/data/replica_render/room0_t{L}/images/0050.png"), f"texture {int(L)}%") for L in ["100", "030", "010", "000"]]
gif(fade, f"{OUT}/replica_texture_fade.gif", 900, scale=1.0)

# ---------------- DTU scan83 turntable ----------------
S = "83"; DT = [("2dgs_baseline", "2DGS"), ("uniform_l0.1", "uniform prior"), ("texture_l0.1", "gated prior (ours)")]
cams = json.load(open(f"{P}/results/2dgs_baseline/scan{S}/cameras.json"))
c0 = cams[0]; Wd, Hd = int(c0["width"]), int(c0["height"])
Kd = np.array([[c0["fx"], 0, Wd / 2], [0, c0["fy"], Hd / 2], [0, 0, 1.0]])
dm = {t: Mesh(f"{P}/results/{t}/scan{S}/train/ours_30000/fuse_post.ply") for t, _ in DT}
center = np.median(np.asarray(dm["2dgs_baseline"].legacy.vertices), axis=0)
up = -np.mean([np.array(c["rotation"])[:, 1] for c in cams], axis=0); up /= np.linalg.norm(up)
pos0 = np.array(c0["position"])
def look_at(pos):
    fwd = center - pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    c2w = np.eye(4); c2w[:3, :3] = np.stack([right, down, fwd], 1); c2w[:3, 3] = pos
    return np.linalg.inv(c2w)
def rotate(v, ang):
    return v * np.cos(ang) + np.cross(up, v) * np.sin(ang) + up * np.dot(up, v) * (1 - np.cos(ang))
frames = []
for ang in np.linspace(0, 2 * np.pi, 36, endpoint=False):
    w2c = look_at(center + rotate(pos0 - center, ang))
    frames.append(np.hstack([label(render(dm[t], Kd, w2c, Wd, Hd), n) for t, n in DT]))
cv2.imwrite(f"{OUT}/dtu_scan{S}_compare.png", frames[0]); print(f"saved dtu_scan{S}_compare.png")
gif(frames, f"{OUT}/dtu_scan{S}_turntable.gif", 110, scale=0.5)
