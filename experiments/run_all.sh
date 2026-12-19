#!/usr/bin/env bash
# Runs every experiment of the paper in order.
#   bash experiments/run_all.sh            # from the released predictions (CPU, < 1 h)
#   bash experiments/run_all.sh --rerun    # recompute all predictions first (GPU, days)
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
for e in e1_main_tables e2_thresholds e3_curation e4_rotational e5_orientation e6_e3sym_retrain; do
  bash "$D/$e.sh" "$@"
done
echo "All experiments done; outputs in results/. Running times (Table 4): bash experiments/e7_runtime.sh"
