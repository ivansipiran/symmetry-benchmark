#!/bin/bash
# Select the E3Sym checkpoint on a fixed subset of the VALID split of Sym-Easy-10K
# (never on the test split), then evaluate only the selected one on the test split.
# Usage (from the E3Sym folder, third_party/e3sym; experiments/e6_e3sym_retrain.sh calls it):
#   SYMMETRIA=<root with train/valid/test> WORK=<out> TEST_OUT=<out> \
#   bash select_e3sym_ckpt.sh log_symeasy10k/train/<run>/checkpoints configs/test_fixed_noise.yaml
set -e
CKPT_DIR=$1
CONFIG=${2:-configs/test_fixed_noise.yaml}
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${SYMMETRIA:-/data/Datasets/sym-easy-10k}
EVAL=${EVAL:-$HERE/../../evaluation/eval_unified.py}
WORK=${WORK:-$PWD/e3sym_ckpt_selection}
TEST_OUT=${TEST_OUT:-$WORK/test_selected}
mkdir -p $WORK
# the fixed list of 500 validation objects used in the paper (data/lists), if available
[ -f "${VALID500:-}" ] && cp "$VALID500" $WORK/valid500.txt

# fixed random subset of 500 validation objects (same for every checkpoint)
if [ ! -f $WORK/valid500.txt ]; then
  python - <<PY
import glob, os, random
fs = sorted(glob.glob("$DATA/valid/**/*.xz", recursive=True))
sel = sorted(random.Random(0).sample(fs, min(500, len(fs))))
with open("$WORK/valid500.txt", "w") as f:
    for p in sel:
        f.write(os.path.relpath(os.path.dirname(p), "$DATA/valid") + "/" + os.path.basename(p)[:-3] + "\n")
PY
fi

for ck in $(ls $CKPT_DIR/*.ckpt | sort -V); do
  ep=$(basename $ck .ckpt)
  out=$WORK/valid_ep$ep
  python run_e3sym_symmetria.py --config $CONFIG --weights $ck \
      --input_dir $DATA/valid --subset $WORK/valid500.txt --output_dir $out --skip_existing > /dev/null
  python $EVAL --gt_path $DATA/valid --subset $WORK/valid500.txt \
      --method E3Sym@$ep=$out,prefix=_res.txt --no_sde --no_map --no_am \
      --out $WORK/valid_ep$ep 2>>$WORK/eval_errors.log | grep "^E3Sym@"
done | tee $WORK/selection.txt

if [ ! -s $WORK/selection.txt ]; then
  echo "!!! no checkpoint could be evaluated; see $WORK/eval_errors.log"; exit 1
fi
best=$(sort -k2 -nr $WORK/selection.txt | head -1 | awk '{print $1}' | cut -d@ -f2)
echo ">>> best epoch on valid (F@std): $best"
python run_e3sym_symmetria.py --config $CONFIG --weights $CKPT_DIR/$best.ckpt \
    --input_dir $DATA/test --output_dir $TEST_OUT
echo ">>> test predictions in $TEST_OUT"
