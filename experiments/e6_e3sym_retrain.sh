#!/usr/bin/env bash
# E6 - E3Sym on Symmetria: released ShapeNet weights vs. weights retrained on the train split
# of Sym-Easy-10K (Sec. 4.4 and supplementary figure of the training loss).
#
#   bash experiments/e6_e3sym_retrain.sh            # evaluate the released predictions
#   bash experiments/e6_e3sym_retrain.sh --rerun    # test the released retrained checkpoint
#   bash experiments/e6_e3sym_retrain.sh --train    # retrain from scratch (GPU, ~9 h on an
#        RTX 3060 for 100 epochs), select the checkpoint on 500 validation objects, test it
#
# Output: results/e6/sym_e3sym_compare.json, e3sym_symeasy10k_loss.pdf, ckpt_selection/
source "$(dirname "$0")/common.sh" "$@"
O=$OUT/e6; mkdir -p "$O"
need "$SYM_TEST"
TRAIN=0; for a in "$@"; do if [ "$a" = --train ]; then TRAIN=1; fi; done
R=$P/symmetria_test/e3sym_retrained

if [ $TRAIN = 1 ]; then
  need "$SYMMETRIA/train" "$SYMMETRIA/valid" "$E3SYM_DIR"
  activate "$ACT_E3SYM"
  ( cd "$E3SYM_DIR"
    python train_symmetry.py --config configs/train_symeasy10k.yaml      # writes log_symeasy10k/train/<run>/
    RUN=$(ls -d log_symeasy10k/train/* | sort | tail -1)
    SYMMETRIA=$SYMMETRIA WORK=$O/ckpt_selection TEST_OUT=$RERUN/symmetria_test/e3sym_retrained \
    VALID500=$LISTS/symmetria_valid500.txt \
      bash "$REPO/methods/e3sym/select_e3sym_ckpt.sh" "$RUN/checkpoints" configs/test_fixed_noise.yaml
    cp "$RUN/logs/log.txt" "$O/train_log.txt" )
  R=$RERUN/symmetria_test/e3sym_retrained
elif [ $MODE = rerun ]; then
  E3SYM_CKPT=$E3SYM_SYMEASY run e3sym symmetria "$SYM_TEST" "$RERUN/symmetria_test/e3sym_retrained"
  run e3sym symmetria "$SYM_TEST" "$RERUN/symmetria_test/e3sym"
fi

activate "$ACT_EVAL"
$EVAL --gt_path "$SYM_TEST" --bootstrap 1000 \
  --method "E3Sym (ShapeNet weights)=$P/symmetria_test/e3sym,prefix=_res.txt" \
  --method "E3Sym (retrained)=$R,prefix=_res.txt" --out "$O/sym_e3sym_compare"
LOG=$O/train_log.txt; [ -f "$LOG" ] || LOG=$DATA/checkpoints/e3sym_symeasy10k/log.txt
[ -f "$LOG" ] && python "$REPO/methods/e3sym/plot_e3sym_loss.py" --log "Sym-Easy-10K=$LOG" --epochs 100 \
  --out "$O/e3sym_symeasy10k_loss.pdf"
echo "E6 done: $O"
