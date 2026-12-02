#!/usr/bin/env python3
"""COLMAP triangulation with KNOWN poses, to give 2DGS realistic starting points per texture level.
For each render folder: write known cameras/poses in COLMAP format, extract + exhaustively match SIFT
features, triangulate with poses fixed, and save the points as points3d.ply (the random init is kept as
points3d_random.ply). Usage: python scripts/colmap_init.py <render_dir> [<render_dir> ...]"""
import json, os, shutil, sqlite3, subprocess, sys
import numpy as np, open3d as o3d, cv2

def quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2]); y = np.copysign(y, R[0, 2] - R[2, 0]); z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z]); return q / np.linalg.norm(q)

def run(cmd, log):
    with open(log, "a") as fh:
        subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})

for rd in sys.argv[1:]:
    meta = json.load(open(f"{rd}/transforms_train.json"))
    H, W = cv2.imread(f"{rd}/{meta['frames'][0]['file_path']}.png").shape[:2]
    f = W / (2 * np.tan(meta["camera_angle_x"] / 2))
    ws = f"{rd}/colmap"; shutil.rmtree(ws, ignore_errors=True); os.makedirs(f"{ws}/known", exist_ok=True); os.makedirs(f"{ws}/tri", exist_ok=True)
    db, log = f"{ws}/database.db", f"{ws}/colmap.log"
    run(["colmap", "feature_extractor", "--database_path", db, "--image_path", f"{rd}/images",
         "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera", "1",
         "--ImageReader.camera_params", f"{f},{f},{W / 2},{H / 2}", "--SiftExtraction.use_gpu", "0"], log)
    run(["colmap", "exhaustive_matcher", "--database_path", db, "--SiftMatching.use_gpu", "0"], log)
    con = sqlite3.connect(db)
    ids = {name: (iid, cid) for iid, name, cid in con.execute("SELECT image_id, name, camera_id FROM images")}
    con.close()
    cid = next(iter(ids.values()))[1]
    open(f"{ws}/known/cameras.txt", "w").write(f"{cid} PINHOLE {W} {H} {f} {f} {W / 2} {H / 2}\n")
    with open(f"{ws}/known/images.txt", "w") as fh:
        for fr in meta["frames"]:
            c2w = np.array(fr["transform_matrix"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
            w2c = np.linalg.inv(c2w); q = quat(w2c[:3, :3]); t = w2c[:3, 3]
            name = os.path.basename(fr["file_path"]) + ".png"
            fh.write(f"{ids[name][0]} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {cid} {name}\n\n")
    open(f"{ws}/known/points3D.txt", "w").close()
    run(["colmap", "point_triangulator", "--database_path", db, "--image_path", f"{rd}/images",
         "--input_path", f"{ws}/known", "--output_path", f"{ws}/tri"], log)
    run(["colmap", "model_converter", "--input_path", f"{ws}/tri", "--output_path", f"{ws}/tri", "--output_type", "TXT"], log)
    pts, cols = [], []
    for line in open(f"{ws}/tri/points3D.txt"):
        if line.startswith("#") or not line.strip(): continue
        v = line.split(); pts.append([float(x) for x in v[1:4]]); cols.append([int(x) / 255.0 for x in v[4:7]])
    if not os.path.exists(f"{rd}/points3d_random.ply"):
        shutil.copy(f"{rd}/points3d.ply", f"{rd}/points3d_random.ply")
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.array(pts)))
    pc.colors = o3d.utility.Vector3dVector(np.array(cols)); pc.normals = o3d.utility.Vector3dVector(np.zeros((len(pts), 3)))
    o3d.io.write_point_cloud(f"{rd}/points3d.ply", pc)
    print(f"{rd}: {len(pts)} triangulated points -> points3d.ply", flush=True)
