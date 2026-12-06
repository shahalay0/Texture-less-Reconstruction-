#!/usr/bin/env bash
# Live progress view for the Replica runs. Refreshes every 30 s. Ctrl+C to stop watching (jobs keep running).
cd ~/textureless-recon
while true; do
  clear; date
  echo "===== Replica results (Chamfer cm, F-score 5 cm) ====="
  column -s, -t < <(cut -d, -f1,2,5,7 results/replica_results.csv)
  echo; echo "===== running now ====="
  if pgrep -f "train.py" > /dev/null; then
    L=$(ls -t results/replica/*/t*/train.log | head -1); echo "training: $L"; tail -c 170 "$L"; echo
  elif pgrep -f "render.py|eval_replica.py" > /dev/null; then
    echo "building mesh / evaluating: $(pgrep -af 'render.py|eval_replica.py' | grep -oE 'room0_t[0-9]+|replica/[a-z_0-9.]+/t[0-9]+' | head -1)"
  elif pgrep -f "while pgrep" > /dev/null; then echo "queue waiting for the previous job"
  else echo "nothing running"; fi
  echo; echo "===== still missing (of the 12) ====="
  for L in 000 010 030 100; do for T in baseline uniform_l0.1 texture_l0.1; do grep -q "^$T,$L," results/replica_results.csv || echo "  $T t$L"; done; done
  sleep 30
done
