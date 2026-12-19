#!/usr/bin/env bash
# E2 - Selection of the confidence thresholds (Heat-Diffusion, Zero-shot) and of the number
# of planes kept by 3DSymm, by repeated 5-fold cross-validation over objects (Sec. 4.3).
#
#   bash experiments/e2_thresholds.sh [--rerun]
#
# Expected: ShapeNet HD 0.97, ZS 0.94, 3DSymm k = 2; Symmetria HD 0.60, ZS 0.90, k = 4.
# Output: results/e2/*_sweep.json, *_objects.csv and cv_*.txt (selected value per fold).
source "$(dirname "$0")/common.sh" "$@"
O=$OUT/e2; mkdir -p "$O"
need "$SHAPENET850" "$SYM_TEST"
# (--rerun uses the predictions produced by e1 --rerun)

sweep() {  # sweep NAME GT PREDDIR "HD thresholds" "ZS thresholds"   (NAME: sn | sym, as in results_paper/)
  local name=$1 gt=$2 d=$3 A=(); local long=$([ $name = sn ] && echo shapenet || echo symmetria)
  for t in $4; do A+=(--method "HD@$t=$d/heat_diffusion,conf=$t"); done
  for t in $5; do A+=(--method "ZS@$t=$d/zero_shot,conf=$t"); done
  $EVAL --gt_path "$gt" "${A[@]}" --no_sde --no_map --no_am --out "$O/${name}_conf_sweep"
  python "$REPO/evaluation/cv_thresholds.py" "$O/${name}_conf_sweep_objects.csv" | tee "$O/cv_${name}_conf.txt"
  A=()
  for k in 1 2 3 4 5 6 8; do A+=(--method "3DSymm@$k=$d/3dsymm" --top_k "3DSymm@$k=$k"); done
  $EVAL --gt_path "$gt" "${A[@]}" --no_sde --no_map --no_am --out "$O/${long}_3dsymm_topk"
  python "$REPO/evaluation/cv_thresholds.py" "$O/${long}_3dsymm_topk_objects.csv" | tee "$O/cv_${name}_3dsymm.txt"
}
sweep sn  "$SHAPENET850" "$P/shapenet850" \
  "0 0.90 0.92 0.94 0.95 0.96 0.97 0.975 0.98 0.99" "0 0.85 0.90 0.92 0.93 0.94 0.95 0.96 0.98"
sweep sym "$SYM_TEST" "$P/symmetria_test" \
  "0 0.40 0.50 0.55 0.60 0.65 0.70 0.80 0.95" "0 0.80 0.85 0.88 0.90 0.92 0.94 0.96"
echo "E2 done: $O"
