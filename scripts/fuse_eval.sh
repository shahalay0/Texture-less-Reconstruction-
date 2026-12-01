#!/usr/bin/env bash
# Usage: bash scripts/fuse_eval.sh <scan> <model_dir> <baseline|gated|uniform> [tau_mult] [tag]
set -eo pipefail
SCAN=$1; MODEL=$2; MODE=$3; MULT=${4:-1}; TAG=${5:-fuse_${MODE}_m${MULT}}
PROJ=$HOME/textureless-recon
GS=$PROJ/third_party/2d-gaussian-splatting
CSV=$PROJ/results/dtu_results.csv
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/yes")
source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate tl2dgs
cd "$GS"
ITER=$(ls "$MODEL/point_cloud" | sed 's/iteration_//' | sort -n | tail -1)
python "$PROJ/scripts/fuse_depth.py" -s "$PROJ/data/dtu/DTU/scan$SCAN" -m "$MODEL" --iteration "$ITER" --depth_ratio 1.0 --mode "$MODE" --tau_mult "$MULT" --depth_prior_dir "$PROJ/priors/depth/scan$SCAN" --texture_dir "$PROJ/results/texture_nn/scan$SCAN/scores" --out_name "$TAG" 2>&1 | tee "$MODEL/fuse_$TAG.log" | grep "\[fuse\]"
python scripts/eval_dtu/evaluate_single_scene.py --input_mesh "$MODEL/train/ours_$ITER/fuse_${TAG}_post.ply" --scan_id "$SCAN" --output_dir "$MODEL/eval_$TAG" --mask_dir "$PROJ/data/dtu/DTU" --DTU "$PROJ/data/dtu_gt/MVSData" > "$MODEL/eval_$TAG.log" 2>&1
read ACC COMP CD <<< "$(tail -n 1 "$MODEL/eval_$TAG.log")"
echo "$TAG,$SCAN,$ITER,$ACC,$COMP,$CD,,$(date +%F)" >> "$CSV"
echo "RESULT $TAG scan$SCAN: accuracy $ACC | completeness $COMP | Chamfer $CD mm"
