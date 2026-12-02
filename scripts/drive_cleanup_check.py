#!/usr/bin/env python3
"""Compare a Drive listing (from Colab) with local copies in WSL and Windows Downloads.
Labels each Drive file DELETE (safe locally), KEEP (needed on Drive) or CHECK (no local copy found)."""
import csv, glob, os, re
PROJ = os.path.expanduser("~/textureless-recon")
DL = "/mnt/c/Users/Admin/Downloads"
rows = list(csv.DictReader(open(f"{DL}/drive_listing.csv")))

def count(pattern):
    return len(glob.glob(pattern))

def n_images(scan):
    return count(f"{PROJ}/data/dtu/DTU/scan{scan}/images/*.png")

def local_status(path):
    name = os.path.basename(path)
    if path.startswith("code/"):
        return "KEEP", "Colab needs this (tiny)"
    if os.path.exists(f"{DL}/{name}"):
        return "DELETE", "same zip is in Downloads"
    m = re.match(r"(.+)__scan(\d+)\.zip$", name)
    if m:
        tag, s = m.groups()
        if os.path.isdir(f"{PROJ}/results/{tag}/scan{s}/point_cloud"):
            return "DELETE", f"model in results/{tag}/scan{s}"
    m = re.match(r"scan(\d+)_model\.zip$", name)
    if m and os.path.isdir(f"{PROJ}/results/2dgs_baseline_colab/scan{m.group(1)}/point_cloud"):
        return "DELETE", f"model in results/2dgs_baseline_colab/scan{m.group(1)}"
    m = re.match(r"scan(\d+)_normals\.zip$", name)
    if m:
        s = m.group(1); n = count(f"{PROJ}/priors/stablenormal/scan{s}/*.npy")
        if n and n == n_images(s):
            return "DELETE", f"normals in priors/stablenormal/scan{s} ({n})"
    m = re.match(r"replica_t(\d+)_normals\.zip$", name)
    if m:
        n = count(f"{PROJ}/priors/stablenormal_replica/t{m.group(1)}/*.npy")
        if n == 100:
            return "DELETE", f"normals in priors/stablenormal_replica/t{m.group(1)} ({n})"
    m = re.match(r"scan(\d+)_depth\.zip$", name)
    if m:
        s = m.group(1); n = count(f"{PROJ}/priors/depth/scan{s}/*.npy")
        if n and n == n_images(s):
            return "DELETE", f"depth in priors/depth/scan{s} ({n})"
    if name == "replica_images.zip" and count(f"{PROJ}/data/replica_render/room0_t*/images/*.png") == 400:
        return "DELETE", "renders in data/replica_render (400 images)"
    return "CHECK", "no local copy found"

out = {"DELETE": [], "KEEP": [], "CHECK": []}
for r in rows:
    label, why = local_status(r["path"])
    out[label].append((r["path"], int(r["bytes"]), why))
for label in ["DELETE", "KEEP", "CHECK"]:
    items = out[label]
    print(f"\n===== {label} ({len(items)} files, {sum(b for _, b, _ in items) / 1e9:.2f} GB) =====")
    for p, b, why in items:
        print(f"  {b / 1e6:8.1f} MB  {p}   <- {why}")
print(f"\nDeleting everything marked DELETE frees about {sum(b for _, b, _ in out['DELETE']) / 1e9:.2f} GB")
