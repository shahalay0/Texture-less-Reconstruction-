#!/usr/bin/env bash
# Evaluate Colab Replica models named <tag>__t<level>.zip in Windows Downloads (skips ones already in the table).
PROJ=$HOME/textureless-recon; GS=$PROJ/third_party/2d-gaussian-splatting; CSV=$PROJ/results/replica_results.csv
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/yes"); source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate tl2dgs
for ZIP in /mnt/c/Users/Admin/Downloads/*__t[0-9][0-9][0-9].zip; do
  [ -e "$ZIP" ] || continue
  BASE=$(basename "$ZIP" .zip); TAG=${BASE%%__t*}; L=${BASE##*__t}
  if grep -q "^$TAG,$L," "$CSV"; then echo "skip $TAG t$L (already evaluated)"; continue; fi
  OUT=$PROJ/results/replica/$TAG/t$L; DATA=$PROJ/data/replica_render/room0_t$L
  mkdir -p "$OUT" && unzip -oq "$ZIP" -d "$OUT"
  echo "=== $TAG t$L (Colab model) ==="
  cd "$GS" && python render.py --iteration 30000 -s "$DATA" -m "$OUT" --skip_train --skip_test --depth_ratio 1.0 --num_cluster 1 --voxel_size 0.01 --sdf_trunc 0.04 --depth_trunc 6.0 > "$OUT/render.log" 2>&1 \
    && python "$PROJ/scripts/eval_replica.py" --rec "$OUT/train/ours_30000/fuse_post.ply" --render_dir "$DATA" --tag "$TAG" --level "$L" --train_min colab \
    || echo "FAILED $TAG t$L (see $OUT/render.log)"
done
