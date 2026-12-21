#!/usr/bin/env bash
# E1 - Tables 2 and 4, Table R1 of the response letter, and Figures 8 and 11 (curves).
#
#   bash experiments/e1_main_tables.sh            # from the released predictions (minutes, CPU)
#   bash experiments/e1_main_tables.sh --rerun    # run the six methods first (GPU for HD/E3Sym/ZS)
#   bash experiments/e1_main_tables.sh --rerun --methods=moments,gisif,3dsymm
#
# Output: results/e1/{final_shapenet,final_symmetria}.{json,npz,_objects.csv},
#         tab_shapenet.tex, tab_symmetria.tex, r1_*.md, curves_shapenet.pdf, curves_symmetria.pdf
source "$(dirname "$0")/common.sh" "$@"
O=$OUT/e1; mkdir -p "$O"
need "$SHAPENET850" "$SYM_TEST"

for m in $METHODS; do
  run $m shapenet  "$SHAPENET850" "$RERUN/shapenet850/$(folder $m)"
  run $m symmetria "$SYM_TEST"    "$RERUN/symmetria_test/$(folder $m)"
done

six shapenet "$P/shapenet850"
$EVAL --gt_path "$SHAPENET850" "${ARGS[@]}" --legacy --bootstrap 1000 --out "$O/final_shapenet"
six symmetria "$P/symmetria_test"
$EVAL --gt_path "$SYM_TEST" "${ARGS[@]}" --legacy --bootstrap 1000 --out "$O/final_symmetria"

python "$REPO/evaluation/make_tables.py" "$O/final_shapenet.json"  --dataset shapenet  > "$O/tab_shapenet.tex"
python "$REPO/evaluation/make_tables.py" "$O/final_symmetria.json" --dataset symmetria > "$O/tab_symmetria.tex"
python "$REPO/evaluation/make_tables.py" "$O/final_shapenet.json"  --dataset shapenet  --r1 > "$O/r1_shapenet.md"
python "$REPO/evaluation/make_tables.py" "$O/final_symmetria.json" --dataset symmetria --r1 > "$O/r1_symmetria.md"

# Figures 8 and 11: the method order fixes colors and line styles in both figures
python "$REPO/evaluation/plot_curves.py" "$O/final_shapenet.npz"  --methods "${NAMES[@]}" --out "$O/curves_shapenet.pdf"
SYMC=("${NAMES[@]}")                       # CURVES_NO_E3SYM=1: Fig. 11 without E3Sym
[ "${CURVES_NO_E3SYM:-0}" = 1 ] && SYMC=("Generalized moments" "Heat-Diffusion" "GISIF" "3DSymm" "Zero-shot")
python "$REPO/evaluation/plot_curves.py" "$O/final_symmetria.npz" --methods "${SYMC[@]}" --out "$O/curves_symmetria.pdf"
echo "E1 done: $O"
