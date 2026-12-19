#!/usr/bin/env bash
# End-to-end check of the pipeline without downloading anything (CPU, ~2 min):
# a synthetic benchmark (boxes, chairs, vases under random rigid motions) -> the three CPU
# methods -> evaluation -> table -> curves -> viewer (HTML and PNG) -> experiments E1, E5.
#
#   bash tests/smoke_test.sh [WORKDIR]
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
T=$(realpath -m "${1:-/tmp/symbench_smoke}"); rm -rf "$T"; mkdir -p "$T"
export ACT_EVAL= ACT_CLASSIC= WORKERS=${WORKERS:-2}

python "$REPO/tests/make_synthetic.py" --out "$T/data"
for m in moments gisif 3dsymm; do
  bash "$REPO/methods/run_method.sh" $m symmetria "$T/data" "$T/pred/$(echo $m | sed 's/moments/generalized_moments/')"
done
python "$REPO/evaluation/eval_unified.py" --gt_path "$T/data" --am_relative --workers "$WORKERS" \
  --method "Generalized moments=$T/pred/generalized_moments" --method "GISIF=$T/pred/gisif" \
  --method "3DSymm=$T/pred/3dsymm" --top_k 3DSymm=4 --out "$T/eval"
python "$REPO/evaluation/plot_curves.py" "$T/eval.npz" --out "$T/curves.pdf"
python "$REPO/tools/view_symmetry.py" --root "$T/data" --object chair/chair_00 \
  --pred "Generalized moments=$T/pred/generalized_moments" --pred "GISIF=$T/pred/gisif" \
  --pred "3DSymm=$T/pred/3dsymm,top_k=4" --html "$T/view.html" --png "$T/view.png"

# experiments, with the synthetic set standing in for both datasets
F=$T/fake; mkdir -p "$F/predictions" "$F/symmetria/sym-easy-10k"
ln -s "$T/data" "$F/shapenet850"; ln -s "$T/data" "$F/symmetria/sym-easy-10k/test"
for d in shapenet850 symmetria_test; do ln -s "$T/pred" "$F/predictions/$d"; done
DATA=$F OUT=$T/results bash "$REPO/experiments/e1_main_tables.sh" > "$T/e1.log" 2>&1
DATA=$F OUT=$T/results bash "$REPO/experiments/e5_orientation.sh" --rerun --methods=moments,gisif \
  > "$T/e5.log" 2>&1
for f in eval.json curves.pdf view.html view.png results/e1/tab_shapenet.tex results/e1/curves_symmetria.pdf \
         results/e5/rotation_summary.md; do
  [ -s "$T/$f" ] || { echo "FAILED: $T/$f missing"; exit 1; }
done
echo "smoke test passed; outputs in $T"
