#!/usr/bin/env bash
# Runs one of the six evaluated methods on a folder of point clouds and writes one
# prediction file per object, with the parameters used in the paper.
#
#   bash methods/run_method.sh METHOD PROFILE INPUT_DIR OUTPUT_DIR [--limit N]
#
#   METHOD   moments | gisif | 3dsymm | heat_diffusion | e3sym | zero_shot
#   PROFILE  shapenet   curated / removed ShapeNet objects (Table 2, Sec. 4.4)
#            symmetria  Symmetria Sym-Easy-10K, canonical pose (Table 4)
#            rotated    orientation experiment (Sec. 4.4): as symmetria, except that
#                       E3Sym normalizes each cloud to the unit sphere (pose-independent)
#   INPUT_DIR   <INPUT_DIR>/<class>/<name>.xz   (ShapeNet: <class> = todo)
#   OUTPUT_DIR  <OUTPUT_DIR>/<class>/<name>.sym (E3Sym: <name>_res.txt)
#
# Verified (methods/README.md): moments, GISIF and 3DSymm reproduce the released
# predictions exactly; Heat-Diffusion reproduces them on ShapeNet above its confidence
# threshold; Zero-shot reproduces them from the stored features.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
[ $# -ge 4 ] || { sed -n 2,16p "$0"; exit 1; }
METHOD=$1; PROFILE=$2; IN=$(realpath "$3"); OUTD=$(realpath -m "$4"); shift 4
LIMIT=""
if [ "${1:-}" = "--limit" ]; then LIMIT=$2; shift 2; fi
case $PROFILE in shapenet|symmetria|rotated) ;; *) echo "unknown profile $PROFILE"; exit 1;; esac
mkdir -p "$OUTD"

# optional --limit: run on the first N objects only (quick tests), through a folder of links
if [ -n "$LIMIT" ]; then
  TMP=$(mktemp -d); find "$IN" -name '*.xz' | sort | head -n "$LIMIT" | while read -r f; do
    rel=${f#$IN/}; mkdir -p "$TMP/$(dirname "$rel")"; ln -s "$f" "$TMP/$rel"
    [ -f "${f%.xz}-sym.txt" ] && ln -s "${f%.xz}-sym.txt" "$TMP/${rel%.xz}-sym.txt"; done
  IN=$TMP
fi

case $METHOD in
moments)
  activate "$ACT_CLASSIC"
  ARGS="--n-samples 2000 --error-thresh 0.05"
  [ "$PROFILE" = shapenet ] && ARGS="$ARGS --max-symmetries 3"     # ShapeNet: at most 3 planes
  ( cd "$HERE/generalized_moments" && python run_martinet_symmetria.py "$IN" "$OUTD" $ARGS \
      --workers "$WORKERS" --skip-existing ) ;;
gisif)
  activate "$ACT_CLASSIC"
  ( cd "$HERE/gisif" && python run_wang2014_symmetria.py --dataset-dir "$IN" --output-dir "$OUTD" \
      --max-symmetries 3 --workers "$WORKERS" --skip-existing --no-progress ) ;;
3dsymm)
  activate "$ACT_CLASSIC"
  ( cd "$HERE/3dsymm" && python run_threedsymm_symmetria.py "$IN" "$OUTD" --skip-existing ) ;;
heat_diffusion)
  activate "$ACT_HD"
  ( cd "$HERE/heat_diffusion" && python run_heat_diffusion.py --input_path "$IN" --output_path "$OUTD" --seed 0 ) ;;
e3sym)
  activate "$ACT_E3SYM"
  case $PROFILE in shapenet) NORM=none;; symmetria) NORM=bbox;; rotated) NORM=sphere;; esac
  NORM=${E3SYM_NORM:-$NORM}                       # e.g. E3SYM_NORM=centroid (curation experiment)
  W=${E3SYM_CKPT:-$E3SYM_WEIGHTS}                 # E3SYM_CKPT=... for the retrained weights
  ( cd "$E3SYM_DIR" && python run_e3sym_symmetria.py --config configs/test_fixed_noise.yaml \
      --weights "$W" --input_dir "$IN" --output_dir "$OUTD" --normalize $NORM --seed 0 --skip_existing ) ;;
zero_shot)
  activate "$ACT_ZS"
  FEAT=${ZS_NPZ_OUT:-$OUTD/_features}
  if [ "${ZS_FROM_FEATURES:-0}" = 1 ]; then         # plane search only, from stored features
    ( cd "$ZS_DIR" && python zs_planes_from_npz.py --npz_dir "$ZS_FEATURES_DIR" --output_dir "$OUTD" \
        --features orig --frame normalized --skip_existing )
  else
    ( cd "$ZS_DIR" && python run_zeroshot_original.py --input_dir "$IN" --output_dir "$OUTD" \
        --keep_npz "$FEAT" --views 114 --rot_aug 3 --seed 0 --skip_existing )
  fi ;;
*) echo "unknown method $METHOD"; exit 1 ;;
esac
n=$(find "$OUTD" -name '*.sym' -o -name '*_res.txt' | wc -l)
echo "$METHOD ($PROFILE): $n prediction files in $OUTD"
