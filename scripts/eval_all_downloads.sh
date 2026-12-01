#!/usr/bin/env bash
# Evaluate every Colab/Kaggle model zip named <tag>__scan<N>.zip in Windows Downloads.
# Skips models already in results/dtu_results.csv. Usage: bash scripts/eval_all_downloads.sh
PROJ=$HOME/textureless-recon
GS=$PROJ/third_party/2d-gaussian-splatting
CSV=$PROJ/results/dtu_results.csv
DL=/mnt/c/Users/Admin/Downloads
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/yes")
source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate tl2dgs
[ -f "$CSV" ] || echo "tag,scan,iterations,accuracy_mm,completeness_mm,chamfer_mm,train_min,date" > "$CSV"
for ZIP in "$DL"/*__scan*.zip; do
  [ -e "$ZIP" ] || { echo "No <tag>__scan<N>.zip files in $DL"; break; }
  BASE=$(basename "$ZIP" .zip); BASE=${BASE%% (*}
  TAG=${BASE%%__scan*}; SCAN=${BASE##*__scan}
  if grep -q "^$TAG,$SCAN," "$CSV"; then echo "skip $TAG scan$SCAN (already evaluated)"; continue; fi
  OUT=$PROJ/results/$TAG/scan$SCAN
  mkdir -p "$OUT" && unzip -oq "$ZIP" -d "$OUT"
  ITER=$(ls "$OUT/point_cloud" | sed 's/iteration_//' | sort -n | tail -1)
  echo "=== $TAG scan$SCAN (iteration $ITER) ==="
  cd "$GS"
  if python render.py --iteration "$ITER" -s "$PROJ/data/dtu/DTU/scan$SCAN" -m "$OUT" --skip_train --skip_test --depth_ratio 1.0 --num_cluster 1 --voxel_size 0.004 --sdf_trunc 0.016 --depth_trunc 3.0 > "$OUT/render.log" 2>&1 && python scripts/eval_dtu/evaluate_single_scene.py --input_mesh "$OUT/train/ours_$ITER/fuse_post.ply" --scan_id "$SCAN" --output_dir "$OUT/eval" --mask_dir "$PROJ/data/dtu/DTU" --DTU "$PROJ/data/dtu_gt/MVSData" > "$OUT/eval.log" 2>&1; then
    read ACC COMP CD <<< "$(tail -n 1 "$OUT/eval.log")"
    echo "$TAG,$SCAN,$ITER,$ACC,$COMP,$CD,,$(date +%F)" >> "$CSV"
    echo "RESULT $TAG scan$SCAN: accuracy $ACC | completeness $COMP | Chamfer $CD mm"
  else
    echo "FAILED $TAG scan$SCAN (see $OUT/render.log, $OUT/eval.log)"
  fi
done
echo "===== results =====" && column -s, -t < "$CSV"
