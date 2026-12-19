#!/usr/bin/env bash
# E3 - Bias of the curated ShapeNet subset (Sec. 4.4, Table "RemovedShapeNet"):
# the six methods on the 142 removed objects with a usable annotation (75 borderline,
# 67 corrected), compared with the 850 curated objects.
#
#   bash experiments/e3_curation.sh [--rerun]
#   bash experiments/e3_curation.sh --from-meshes /path/to/ShapeNet1000 /path/to/fixedGT
#        also rebuilds the classification of the 150 removed objects and the 142 point
#        clouds from the 1,000 PRS-Net test meshes (classify_removed.py, make_removed_xz.py)
#
# Output: results/e3/removed_{all,borderline,corrected}.json, sn850_e3sym_centroid.json,
#         removed_summary.{md,tex} (curated vs. removed, bootstrap CIs, Kendall's tau)
source "$(dirname "$0")/common.sh" "$@"
O=$OUT/e3; mkdir -p "$O"
L=$LISTS/shapenet_removed

ARGV=("$@"); FROM=""
for i in "${!ARGV[@]}"; do if [ "${ARGV[$i]}" = --from-meshes ]; then FROM=$i; fi; done
if [ -n "$FROM" ]; then                          # optional: rebuild the removed set
  SN1000=${ARGV[$((FROM+1))]}; FIXED=${ARGV[$((FROM+2))]}; L=$O/lists; mkdir -p "$L"
  python "$REPO/analysis/classify_removed.py" --orig_dir "$SN1000" --list "$SN1000/1000.txt" \
    --curated_dir "$SHAPENET850/todo" --fixed_gt_dir "$O/removed_fixed_gt" \
    --out "$L/curation_analysis.csv" --workers "$WORKERS"
  python "$REPO/analysis/make_removed_xz.py" --orig_dir "$FIXED" --analysis "$L/curation_analysis.csv" \
    --fixed_gt_dir "$O/removed_fixed_gt" --out_dir "$SHAPENET_REM" --mode sample --n_points 10000
  python - "$L" "$L/curation_analysis.csv" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[2])))
for typ, out in (('borderline', 'borderline.txt'), (('shifted', 'misoriented'), 'corrected.txt')):
    sel = [r for r in rows if r['kept'] == '0' and r['type'] in (typ if isinstance(typ, tuple) else (typ,))]
    open(f'{sys.argv[1]}/{out}', 'w').write(''.join(f"todo/{r['name']}\n" for r in sel))
EOF
fi
need "$SHAPENET850" "$SHAPENET_REM" "$L/borderline.txt" "$L/corrected.txt"

for m in $METHODS; do
  run $m shapenet "$SHAPENET_REM" "$RERUN/shapenet_removed/$(folder $m)"
done
if [[ " $METHODS " == *" e3sym "* ]]; then     # E3Sym is sensitive to the position: centered variant
  E3SYM_NORM=centroid run e3sym shapenet "$SHAPENET_REM" "$RERUN/shapenet_removed/e3sym_centroid"
  E3SYM_NORM=centroid run e3sym shapenet "$SHAPENET850"  "$RERUN/shapenet850/e3sym_centroid"
fi

CEN=(--method "E3Sym-centroid=$P/shapenet_removed/e3sym_centroid,prefix=_res.txt")
for sub in all borderline corrected; do
  S=(); [ $sub != all ] && S=(--subset "$L/$sub.txt")
  six shapenet "$P/shapenet_removed"
  $EVAL --gt_path "$SHAPENET_REM" "${ARGS[@]}" "${CEN[@]}" "${S[@]}" --bootstrap 1000 --out "$O/removed_$sub"
done
$EVAL --gt_path "$SHAPENET850" --method "E3Sym-centroid=$P/shapenet850/e3sym_centroid,prefix=_res.txt" \
  --out "$O/sn850_e3sym_centroid"

# curated objects with the same predictions source, then curated vs. removed
six shapenet "$P/shapenet850"
$EVAL --gt_path "$SHAPENET850" "${ARGS[@]}" --no_sde --no_map --no_am --out "$O/curated_shapenet"
python "$REPO/evaluation/removed_summary.py" --kept "$O/curated_shapenet_objects.csv" \
  --kept "$O/sn850_e3sym_centroid_objects.csv" --removed "$O/removed_all_objects.csv" \
  --subset "borderline=$L/borderline.txt" --subset "corrected=$L/corrected.txt" \
  --names "Curated,Removed" --out "$O/removed_summary"
echo "E3 done: $O"
