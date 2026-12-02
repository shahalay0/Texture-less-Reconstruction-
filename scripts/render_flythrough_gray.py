#!/usr/bin/env python3
"""Gray-shaded Replica flythrough at 0% texture: input | 2DGS | gated prior. Output: results/figures/replica_flythrough_t000_gray.gif"""
import json, os
import numpy as np, open3d as o3d, cv2
from PIL import Image
P = os.path.expanduser("~/textureless-recon"); OUT = f"{P}/results/figures"

def mesh_scene(path):
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(path))); return s

def shade(scene, K, w2c, W, H):
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(w2c), W, H)
    a = scene.cast_rays(rays); r = rays.numpy().reshape(-1, 6); hit = np.isfinite(a["t_hit"].numpy().reshape(-1))
    n = a["primitive_normals"].numpy().reshape(-1, 3); d = r[:, 3:] / np.linalg.norm(r[:, 3:], axis=1, keepdims=True)
    img = np.ones(H * W); img[hit] = (0.25 + 0.75 * np.abs((n * d).sum(1)))[hit] * 0.85
    return cv2.cvtColor((img.reshape(H, W) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

def label(img, text):
    img = img.copy(); (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (0, 0), (tw + 12, th + 12), (255, 255, 255), -1)
    cv2.putText(img, text, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA); return img

meta = json.load(open(f"{P}/data/replica_render/room0_t000/transforms_train.json"))
W, H = 600, 340; f = W / (2 * np.tan(meta["camera_angle_x"] / 2)); K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
w2cs = [np.linalg.inv(np.array(fr["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])) for fr in meta["frames"]]
base = mesh_scene(f"{P}/results/replica/baseline/t000/train/ours_30000/fuse_post.ply")
ours = mesh_scene(f"{P}/results/replica/texture_l0.1/t000/train/ours_30000/fuse_post.ply")
frames = []
for vi in range(0, len(w2cs), 2):
    inp = cv2.imread(f"{P}/data/replica_render/room0_t000/images/{vi:04d}.png")
    row = np.hstack([label(inp, "input (0% texture)"), label(shade(base, K, w2cs[vi], W, H), "2DGS"), label(shade(ours, K, w2cs[vi], W, H), "gated prior (ours)")])
    frames.append(Image.fromarray(cv2.cvtColor(cv2.resize(row, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)))
path = f"{OUT}/replica_flythrough_t000_gray.gif"
frames[0].save(path, save_all=True, append_images=frames[1:], duration=120, loop=0, optimize=True)
print(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
