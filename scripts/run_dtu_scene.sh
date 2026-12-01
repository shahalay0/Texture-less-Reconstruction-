#!/usr/bin/env bash
# Usage: bash run_dtu_scene.sh <scan_id> [tag] [iterations] [extra train args...]
set -eo pipefail
SCAN=${1:?"Give a scan id, e.g. 105"}
TAG=${2:-2dgs_baseline}
ITER=${3:-30000}
EXTRA="${@:4}"
PROJ=$HOME/textureless-recon
GS=$PROJ/third_party/2d-gaussian-splatting
DATA=$PROJ/data/dtu/DTU/scan$SCAN
GT=$PROJ/data/dtu_gt/MVSData
OUT=$PROJ/results/$TAG/scan$SCAN
CSV=$PROJ/results/dtu_results.csv
mkdir -p "$OUT"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/yes")
source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate tl2dgs
cd "$GS"
echo "=== [1/3] Training scan$SCAN ($TAG, $ITER iterations) ==="
T0=$(date +%s)
python train.py -s "$DATA" -m "$OUT" --test_iterations -1 --depth_ratio 1.0 -r 2 --lambda_dist 1000 --iterations "$ITER" $EXTRA 2>&1 | tee "$OUT/train.log"
T1=$(date +%s)
echo "=== [2/3] Extracting mesh ==="
python render.py --iteration "$ITER" -s "$DATA" -m "$OUT" --skip_train --skip_test --depth_ratio 1.0 --num_cluster 1 --voxel_size 0.004 --sdf_trunc 0.016 --depth_trunc 3.0 2>&1 | tee "$OUT/render.log"
echo "=== [3/3] Evaluating against DTU ground truth ==="
python scripts/eval_dtu/evaluate_single_scene.py --input_mesh "$OUT/train/ours_$ITER/fuse_post.ply" --scan_id "$SCAN" --output_dir "$OUT/eval" --mask_dir "$PROJ/data/dtu/DTU" --DTU "$GT" 2>&1 | tee "$OUT/eval.log"
read ACC COMP CD <<< "$(tail -n 1 "$OUT/eval.log")"
[ -f "$CSV" ] || echo "tag,scan,iterations,accuracy_mm,completeness_mm,chamfer_mm,train_min,date" > "$CSV"
echo "$TAG,$SCAN,$ITER,$ACC,$COMP,$CD,$(( (T1 - T0) / 60 )),$(date +%F)" >> "$CSV"
echo "=== RESULT scan$SCAN [$TAG]: accuracy $ACC mm | completeness $COMP mm | Chamfer $CD mm ==="
