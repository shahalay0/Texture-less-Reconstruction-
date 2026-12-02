#!/usr/bin/env bash
# Usage: bash scripts/run_replica.sh <level: 100|030|010|000> <tag> [extra train args...]
set -eo pipefail
LEVEL=$1; TAG=$2; EXTRA="${@:3}"
PROJ=$HOME/textureless-recon
GS=$PROJ/third_party/2d-gaussian-splatting
DATA=$PROJ/data/replica_render/room0_t$LEVEL
OUT=$PROJ/results/replica/$TAG/t$LEVEL
mkdir -p "$OUT"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/yes")
source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate tl2dgs
cd "$GS"
echo "=== [1/3] Training replica t$LEVEL ($TAG) ==="
T0=$(date +%s)
python train.py -s "$DATA" -m "$OUT" --test_iterations -1 --depth_ratio 1.0 -r 1 --lambda_dist 100 $EXTRA 2>&1 | tee "$OUT/train.log"
T1=$(date +%s)
echo "=== [2/3] Extracting mesh ==="
python render.py --iteration 30000 -s "$DATA" -m "$OUT" --skip_train --skip_test --depth_ratio 1.0 --num_cluster 1 --voxel_size 0.01 --sdf_trunc 0.04 --depth_trunc 6.0 2>&1 | tee "$OUT/render.log" | grep -E "num vertices|saved"
echo "=== [3/3] Evaluating ==="
python "$PROJ/scripts/eval_replica.py" --rec "$OUT/train/ours_30000/fuse_post.ply" --render_dir "$DATA" --tag "$TAG" --level "$LEVEL" --train_min $(( (T1 - T0) / 60 ))
