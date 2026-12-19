#!/usr/bin/env bash
# E5 - Sensitivity to orientation (Sec. 4.4, Table "RotationSymmetria"): 199 test objects of
# Sym-Easy-10K (stratified by class) in their canonical pose and under a random rotation.
#
#   bash experiments/e5_orientation.sh [--rerun]
#
# Builds data/symmetria_rot200 (rotated clouds + transformed annotations, seed 0) and
# data/symmetria_canon200 (links to the same objects in canonical pose).
# Canonical pose: generalized moments, GISIF and Zero-shot use their Table 3 predictions;
# Heat-Diffusion, 3DSymm and E3Sym (unit-sphere normalization, which does not depend on the
# pose) were run on the 199 objects with the released code.
# Output: results/e5/sym200_{canon,rot}.json, rotation_summary.md (deltas with bootstrap CIs)
source "$(dirname "$0")/common.sh" "$@"
O=$OUT/e5; mkdir -p "$O"
need "$SYM_TEST"

if [ ! -f "$SYM_ROT200/subset.txt" ]; then
  python "$REPO/analysis/make_rotated_set.py" --src_dir "$SYM_TEST" --dst_dir "$SYM_ROT200" --n 200 --seed 0
fi
if [ ! -d "$SYM_CANON200" ]; then
  while read -r rel; do
    mkdir -p "$SYM_CANON200/$(dirname "$rel")"
    ln -sf "$SYM_TEST/$rel.xz" "$SYM_CANON200/$rel.xz"; ln -sf "$SYM_TEST/$rel-sym.txt" "$SYM_CANON200/$rel-sym.txt"
  done < "$SYM_ROT200/subset.txt"
fi
echo "objects: $(wc -l < "$SYM_ROT200/subset.txt")"
[ -f "$LISTS/symmetria_rot200/subset.txt" ] && \
  cmp -s "$LISTS/symmetria_rot200/subset.txt" "$SYM_ROT200/subset.txt" && echo "same objects as in the paper"

for m in $METHODS; do
  run $m rotated "$SYM_ROT200" "$RERUN/symmetria_rot200/$(folder $m)"
done
for m in $METHODS; do                  # --rerun: every method also on the canonical copies
  run $m rotated "$SYM_CANON200" "$RERUN/symmetria_canon200/$(folder $m)"
done

if [ $MODE = rerun ]; then
  six symmetria "$P/symmetria_canon200"
else                                   # as in the paper (see the header)
  six symmetria "$P/symmetria_test" "hd=$P/symmetria_canon200/heat_diffusion" \
    "3dsymm=$P/symmetria_canon200/3dsymm" "e3sym=$P/symmetria_canon200/e3sym"
fi
$EVAL --gt_path "$SYM_TEST" "${ARGS[@]}" --subset "$SYM_ROT200/subset.txt" --bootstrap 1000 --out "$O/sym200_canon"
six symmetria "$P/symmetria_rot200"
$EVAL --gt_path "$SYM_ROT200" "${ARGS[@]}" --bootstrap 1000 --out "$O/sym200_rot"
python "$REPO/evaluation/removed_summary.py" --kept "$O/sym200_canon_objects.csv" \
  --removed "$O/sym200_rot_objects.csv" --names "Canonical,Rotated" --out "$O/rotation_summary"
echo "E5 done: $O"
