# Shared by experiments/*.sh.  Usage inside a script:  source "$(dirname "$0")/common.sh" "$@"
set -euo pipefail
EXP_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$EXP_DIR/../config.sh"

# --rerun : recompute the predictions with methods/run_method.sh (GPU needed for
#           Heat-Diffusion, E3Sym and Zero-shot) and evaluate those;
# default : evaluate the released predictions ($PRED).
MODE=released; ONLY=""
for a in "$@"; do
  case $a in
    --rerun) MODE=rerun ;;
    --methods=*) ONLY=${a#--methods=} ;;          # e.g. --methods=moments,gisif,3dsymm
    -h|--help) sed -n '2,/^set /p' "$0" | sed '$d'; exit 0 ;;
  esac
done
P=$([ $MODE = rerun ] && echo "$RERUN" || echo "$PRED")
ALL_METHODS="moments heat_diffusion gisif 3dsymm e3sym zero_shot"
METHODS=${ONLY//,/ }; METHODS=${METHODS:-$ALL_METHODS}

EVAL="python $REPO/evaluation/eval_unified.py --am_relative --workers $WORKERS"
folder() { case $1 in moments) echo generalized_moments;; *) echo $1;; esac; }

run() {  # run METHOD PROFILE INPUT OUTPUT   (only with --rerun, only selected methods)
  [ $MODE = rerun ] || return 0
  [[ " $METHODS " == *" $1 "* ]] || return 0
  echo ">>> $1 ($2) on $3"
  bash "$REPO/methods/run_method.sh" "$@"
}

# six DATASET_KIND PRED_DIR [overrides...]: fills the array ARGS with the --method
# options of the six methods and the per-dataset settings of the paper
#   shapenet : Heat-Diffusion conf 0.97, Zero-shot conf 0.94, 3DSymm first 2 planes
#   symmetria: Heat-Diffusion conf 0.60, Zero-shot conf 0.90, 3DSymm first 4 planes
# (thresholds and k selected by cross-validation: experiments/e2_thresholds.sh)
# an override NAME=DIR replaces the folder of one method (e.g. E3Sym=<dir>)
six() {
  local kind=$1 d=$2; shift 2
  local hd zs k
  case $kind in shapenet) hd=0.97; zs=0.94; k=2;; symmetria) hd=0.60; zs=0.90; k=4;; esac
  declare -A dir=( [moments]=$d/generalized_moments [hd]=$d/heat_diffusion [gisif]=$d/gisif
                   [3dsymm]=$d/3dsymm [e3sym]=$d/e3sym [zs]=$d/zero_shot )
  for o in "$@"; do dir[${o%%=*}]=${o#*=}; done
  ARGS=(--method "Generalized moments=${dir[moments]}"
        --method "Heat-Diffusion=${dir[hd]},conf=$hd"
        --method "GISIF=${dir[gisif]}"
        --method "3DSymm=${dir[3dsymm]}" --top_k "3DSymm=$k"
        --method "E3Sym=${dir[e3sym]},prefix=_res.txt"
        --method "Zero-shot=${dir[zs]},conf=$zs")
}
NAMES=("Generalized moments" "Heat-Diffusion" "GISIF" "3DSymm" "E3Sym" "Zero-shot")

need() { for d in "$@"; do [ -e "$d" ] || { echo "missing: $d (see data/README.md)"; exit 1; }; done; }
activate "$ACT_EVAL"
echo "== $(basename "$0"): predictions from $P ($MODE)"
