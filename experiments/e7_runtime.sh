#!/usr/bin/env bash
# E7 - Running time per object (Table 6). Times depend on the hardware; the paper used one
# worker per method on an idle machine (CPU methods) and an RTX 3060 12 GB (GPU methods).
#
#   bash experiments/e7_runtime.sh [N] [--methods=e3sym,...]   # N objects per dataset (default 100)
#
# Each method is timed with methods/runtime/runtime_timer.py (only the detection call is
# timed; the first 5 objects are warm-up, so the paper reports 95 of the 100 objects).
# Output: results/e7/runtime_*.csv and a summary.
source "$(dirname "$0")/common.sh" "$@"
O=$OUT/e7; mkdir -p "$O"
N=100; for a in "$@"; do [[ "$a" =~ ^[0-9]+$ ]] && N=$a; done
need "$SHAPENET850" "$SYM_TEST"
export PYTHONPATH="$REPO/methods/runtime:${PYTHONPATH:-}"

for ds in shapenet:$SHAPENET850 symmetria:$SYM_TEST; do
  name=${ds%%:*}; root=${ds#*:}
  # CPU methods: a single worker, wall-clock time of the whole run divided by N
  for m in moments gisif 3dsymm heat_diffusion; do
    [[ " $METHODS " == *" $m "* ]] || continue
    start=$(date +%s.%N)
    WORKERS=1 bash "$REPO/methods/run_method.sh" $m $([ $name = shapenet ] && echo shapenet || echo symmetria) \
      "$root" "$O/tmp_${name}_$m" --limit "$N" > "$O/${name}_$m.log" 2>&1
    end=$(date +%s.%N)
    echo "$name,$m,$N,$(python -c "print(f'{($end - $start) / $N:.3f}')")" | tee -a "$O/runtime_wallclock.csv"
  done
  # GPU methods: per-object timer inside the runner
  if [[ " $METHODS " == *" e3sym "* ]]; then
    activate "$ACT_E3SYM"
    ( cd "$E3SYM_DIR" && python "$REPO/methods/runtime/run_e3sym_timing.py" \
        --config configs/test_fixed_noise.yaml $([ -f "$E3SYM_WEIGHTS" ] && echo --weights "$E3SYM_WEIGHTS") \
        --dataset $name --subset_dir "$root" --output_dir "$O/tmp_${name}_e3sym" \
        --limit "$N" --seed 0 --timing_csv "$O/runtime_e3sym_$name.csv" )
  fi
  if [[ " $METHODS " == *" zero_shot "* ]]; then
    activate "$ACT_ZS"
    ( cd "$ZS_DIR" && python "$REPO/methods/runtime/run_zeroshot_timing.py" --input_dir "$root" \
        --output_dir "$O/tmp_${name}_zs" --limit "$N" --timing_csv "$O/runtime_zeroshot_$name.csv" )
  fi
done
activate "$ACT_EVAL"
ls "$O"/runtime_*_*.csv >/dev/null 2>&1 && python "$REPO/methods/runtime/runtime_timer.py" "$O"/runtime_*_*.csv
echo "E7 done: $O"
