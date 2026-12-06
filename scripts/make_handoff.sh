#!/usr/bin/env bash
# Build the handoff zips for teammates.
# Usage: bash scripts/make_handoff.sh [--with-checkpoints]
#   core zip        : repo snapshot (git HEAD) + Replica data/renders + priors + result tables/figures + MANIFEST
#   checkpoints zip : every trained model (latest point_cloud iteration + cfg_args + cameras.json), optional
# Not included (re-download / regenerate): DTU images, DTU ground truth, texture score .npy, meshes, COLMAP databases.
set -eo pipefail
P=$HOME/textureless-recon
DL=/mnt/c/Users/Admin/Downloads
STAMP=$(date +%Y%m%d)
WITH_CK=0; [ "${1:-}" = "--with-checkpoints" ] && WITH_CK=1
OUT=$HOME/handoff; rm -rf "$OUT"; mkdir -p "$OUT"
CORE=$OUT/textureless_handoff_core_$STAMP; mkdir -p "$CORE/repo" "$CORE/results"
cd "$P"

echo "[1/5] repo snapshot (committed files only)"
git archive HEAD | tar -x -C "$CORE/repo"

echo "[2/5] Replica data, renders, priors"
tar -C "$P" --exclude='colmap/database.db' --exclude='colmap/known' --exclude='colmap/colmap.log' -cf - data/replica data/replica_render | tar -C "$CORE" -xf -
tar -C "$P" -cf - priors | tar -C "$CORE" -xf -

echo "[3/5] result tables, summaries, figures"
{ ls results/*.csv; echo results/figures; echo results/texture_nn/dtu_texture_ranking.csv;
  find results/texture_nn results/texture_replica -name summary.json; } > /tmp/handoff_results.txt
tar -C "$P" -T /tmp/handoff_results.txt -cf - | tar -C "$CORE" -xf -

echo "[4/5] manifest"
{
  echo "Textureless reconstruction handoff, built $(date)"
  echo "repo commit: $(git rev-parse HEAD)"
  echo "2DGS upstream commit: $(git -C third_party/2d-gaussian-splatting rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "2DGS upstream url: https://github.com/hbb1/2d-gaussian-splatting"
  echo "env: $(source "$(conda info --base 2>/dev/null || echo $HOME/yes)/etc/profile.d/conda.sh" && conda activate tl2dgs && python -c 'import torch, open3d, numpy; print("torch", torch.__version__, "| open3d", open3d.__version__, "| numpy", numpy.__version__)')"
  echo "colmap: $(colmap -h 2>&1 | head -1)"
  echo; echo "sizes:"; du -sh "$CORE"/* "$CORE"/data/* "$CORE"/priors/* 2>/dev/null
  echo; echo "Not included: data/dtu (gdown 1ODiOu72tAGPTnhVn0cFZ9MvymDgcoHxQ), data/dtu_gt (DTU SampleSet.zip + Points.zip),"
  echo "texture score .npy (scripts/texture_map.py), meshes (render.py). See CLAUDE.md sections 5, 6, 14."
} > "$CORE/MANIFEST.txt"

if [ "$WITH_CK" = 1 ]; then
  echo "[4b] checkpoints"
  CK=$OUT/textureless_handoff_checkpoints_$STAMP; mkdir -p "$CK"
  find results -name cfg_args | while read -r f; do
    d=$(dirname "$f"); echo "$f"
    [ -f "$d/cameras.json" ] && echo "$d/cameras.json"
    L=$(ls -d "$d"/point_cloud/iteration_* 2>/dev/null | sort -V | tail -1); [ -n "$L" ] && echo "$L"
  done > /tmp/handoff_ck.txt
  tar -C "$P" -T /tmp/handoff_ck.txt -cf - | tar -C "$CK" -xf -
  echo "models: $(grep -c cfg_args /tmp/handoff_ck.txt)" > "$CK/MANIFEST.txt"; du -sh "$CK" >> "$CK/MANIFEST.txt"
fi

echo "[5/5] zipping to $DL (this can take a while)"
du -sh "$OUT"/*
cd "$OUT"
for D in textureless_handoff_*_"$STAMP"; do zip -qr -1 "$DL/$D.zip" "$D"; ls -lh "$DL/$D.zip"; done
echo "done. Staging folder $OUT can be deleted after you check the zips: rm -rf $OUT"
