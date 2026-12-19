#!/usr/bin/env bash
# E4 - Objects with (near-)continuous rotational symmetry (Sec. 4.2).
# A surface of revolution has infinitely many reflection planes (every plane through its
# axis), but the annotation lists only a few, so a detector that reports another valid
# plane is penalized. detect_revolution.py finds these objects geometrically; the methods
# are then evaluated without them.
#
#   bash experiments/e4_rotational.sh
#
# Expected: ShapeNet 46 objects with rotation error <= 2 x the median reflection error,
# Symmetria 181 (none <= 1.2); without them the ranking does not change.
# Output: results/e4/{shapenet,symmetria}_revolution.csv, *_norev.txt, *_nonearrot.json
source "$(dirname "$0")/common.sh" "$@"
O=$OUT/e4; mkdir -p "$O"
need "$SHAPENET850" "$SYM_TEST"

python "$REPO/analysis/detect_revolution.py" --gt_path "$SHAPENET850" --ratio 2.0 --workers "$WORKERS" \
  --out "$O/shapenet_revolution"
python "$REPO/analysis/detect_revolution.py" --gt_path "$SYM_TEST" --ratio 2.0 --workers "$WORKERS" \
  --out "$O/symmetria_revolution"
for ds in shapenet symmetria; do      # compare with the lists used in the paper
  ref=$LISTS/rotational/${ds}_norev.txt
  [ -f "$ref" ] && echo "$ds: $(comm -3 <(sort "$ref") <(sort "$O/${ds}_revolution_norev.txt") | wc -l) objects differ from $ref"
done

six shapenet "$P/shapenet850"
$EVAL --gt_path "$SHAPENET850" "${ARGS[@]}" --subset "$O/shapenet_revolution_norev.txt" --out "$O/shapenet_nonearrot"
six symmetria "$P/symmetria_test"
$EVAL --gt_path "$SYM_TEST" "${ARGS[@]}" --subset "$O/symmetria_revolution_norev.txt" --out "$O/symmetria_nonearrot"
echo "E4 done: $O"
