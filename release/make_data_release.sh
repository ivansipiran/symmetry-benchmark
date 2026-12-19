#!/usr/bin/env bash
# Builds the data archives of the release (to upload to Zenodo), on the machine where the
# experiments were run.
#
#   bash release/make_data_release.sh check          # lists every source: OK (files) / MISSING
#   bash release/make_data_release.sh build OUTDIR   # writes the archives + MANIFEST.txt
#
# Archives (each extracts into the layout expected by config.sh, under data/).
# RESTRICTED (ShapeNet-derived; gated Hugging Face repository, users accept the ShapeNet
# terms, data/TERMS_SHAPENET.md):
#   shapenet850.tar.gz                 shapenet850/todo/<name>.xz, -sym.txt         (850 objects)
#   shapenet_removed.tar.gz            shapenet_removed/todo/...                     (142 objects)
# OPEN (public Hugging Face repository):
#   symmetria_test.tar.gz              symmetria/sym-easy-10k/test/<class>/...       (1,002 objects)
#   symmetria_trainvalid.tar.gz        symmetria/sym-easy-10k/{train,valid}/...      (E6 only)
#   predictions.tar.gz                 predictions/<dataset>/<method>/...            (all experiments)
#   (Zero-shot features: not archived; uploaded as folders by upload_to_hf.py --features)
#   e3sym_symeasy10k.tar.gz            checkpoints/e3sym_symeasy10k/{0.ckpt,log.txt} (E6)
# Output: OUTDIR/restricted/ and OUTDIR/open/, plus MANIFEST.txt (archive, repository, sha256,
# size). Then publish them with release/upload_to_hf.py.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/paths_atocha.sh"
MODE=${1:-check}

count() {  # count DIR PATTERN ("PRED" = prediction files)
  if [ "$2" = PRED ]; then find "$1" -type f \( -name '*.sym' -o -name '*_res.txt' \) 2>/dev/null | wc -l
  else find "$1" -type f -name "$2" 2>/dev/null | wc -l; fi; }
status() { local n; n=$(count "$2" "${3:-*}"); if [ "$n" -gt 0 ]; then printf "  OK %6d  %-40s %s\n" "$n" "$1" "$2";
           else printf "  MISSING    %-40s %s\n" "$1" "$2"; fi; }

case $MODE in
check)
  echo "== datasets"
  status shapenet850 "$SRC_SHAPENET850/todo" '*.xz'
  status shapenet_removed "$SRC_SHAPENET_REM/todo" '*.xz'
  for s in train valid test; do status "symmetria/$s" "$SRC_SYMMETRIA/$s" '*.xz'; done
  echo "== predictions (expected 850 / 1002 / 142 / 199 files; Heat-Diffusion on ShapeNet: 849)"
  for e in "${PRED_MAP[@]}"; do set -- $e; status "$1" "$2" PRED; done
  echo "== Zero-shot features"; for e in "${FEAT_MAP[@]}"; do set -- $e; status "$1" "$2" '*.npz'; done
  echo "== E3Sym retraining"; status checkpoints "$SRC_E3SYM_RUN" '*.ckpt'
  echo; echo "candidate prediction folders:"; ls -d $W/output_* $W/*diffusion* 2>/dev/null | sed 's/^/  /'
  ;;
build)
  # Archives are written straight from the source folders (no copies of the datasets); only the
  # prediction files are staged, in $TMPDIR. Needs ~1.1 GB free in OUTDIR.
  # The Zero-shot features (~45 GB) are not archived: upload_to_hf.py --features uploads them
  # directly from their folders.
  BASE=$(realpath -m "${2:?OUTDIR}"); mkdir -p "$BASE/open" "$BASE/restricted"; ST=$(mktemp -d)
  REPO=$(cd "$HERE/.." && pwd)
  tarfrom() {  # tarfrom OUT SRC PREFIX LIST [extra tar args]: files of LIST (relative to SRC) under PREFIX/
    local out=$1 src=$2 pre=$3 list=$4; shift 4
    tar -czf "$out" --transform "s,^,$pre/," -C "$src" -T "$list" "$@" && echo "  $(basename "$out")  $(du -h "$out" | cut -f1)"
  }
  for d in shapenet850:$SRC_SHAPENET850 shapenet_removed:$SRC_SHAPENET_REM; do
    name=${d%%:*}; src=${d#*:}
    (cd "$src" && find todo -maxdepth 1 \( -name '*.xz' -o -name '*-sym.txt' \) | sort) > "$ST/$name.list"
    cp "$REPO/data/TERMS_SHAPENET.md" "$ST/TERMS_SHAPENET.md"; echo TERMS_SHAPENET.md > "$ST/terms.list"
    tarfrom "$BASE/restricted/$name.tar.gz" "$src" "$name" "$ST/$name.list" -C "$ST" -T "$ST/terms.list"
  done
  (cd "$SRC_SYMMETRIA" && find test \( -name '*.xz' -o -name '*-sym.txt' \) | sort) > "$ST/test.list"
  (cd "$SRC_SYMMETRIA" && find train valid \( -name '*.xz' -o -name '*-sym.txt' \) | sort) > "$ST/trainvalid.list"
  tarfrom "$BASE/open/symmetria_test.tar.gz" "$SRC_SYMMETRIA" symmetria/sym-easy-10k "$ST/test.list"
  tarfrom "$BASE/open/symmetria_trainvalid.tar.gz" "$SRC_SYMMETRIA" symmetria/sym-easy-10k "$ST/trainvalid.list"
  # predictions: only the prediction files, in the release layout (small; staged)
  for e in "${PRED_MAP[@]}"; do set -- $e
    [ -d "$2" ] || { echo "MISSING $2 (skipped)"; continue; }
    mkdir -p "$ST/predictions/$1"
    (cd "$2" && find . -type f \( -name '*.sym' -o -name '*_res.txt' \) -print0 | \
       xargs -0 -r cp --parents -t "$ST/predictions/$1/")
  done
  (cd "$ST" && tar -czf "$BASE/open/predictions.tar.gz" predictions) && echo "  predictions.tar.gz  $(du -h "$BASE/open/predictions.tar.gz" | cut -f1)"
  # E3Sym retrained on Sym-Easy-10K: selected checkpoint (epoch 0 on the validation subset) + log
  ( cd "$SRC_E3SYM_RUN" && ls checkpoints/0.ckpt logs/log.txt ) > "$ST/ckpt.list"
  cp "$SRC_E3SYM_SELECTION"/selection.txt "$ST/" 2>/dev/null && echo selection.txt > "$ST/sel.list" || : > "$ST/sel.list"
  tar -czf "$BASE/open/e3sym_symeasy10k.tar.gz" \
      --transform 's,^checkpoints/,,' --transform 's,^logs/,,' --transform 's,^,checkpoints/e3sym_symeasy10k/,' \
      -C "$SRC_E3SYM_RUN" -T "$ST/ckpt.list" -C "$ST" -T "$ST/sel.list" && echo "  e3sym_symeasy10k.tar.gz"
  rm -rf "$ST"
  { echo "# archive  repository  sha256  size"
    for acc in restricted open; do (cd "$BASE/$acc" && for f in *.tar*; do
      echo "$f $([ $acc = restricted ] && echo shapenet || echo open) $(sha256sum "$f" | cut -d' ' -f1) $(du -h "$f" | cut -f1)"; done); done
    for e in "${FEAT_MAP[@]}"; do set -- $e   # folders uploaded as they are (upload_to_hf.py --features)
      [ -d "$2" ] && echo "zeroshot_features/$1 open folder $(du -sh "$2" | cut -f1)"; done; } \
    > "$BASE/MANIFEST.txt"
  for e in "${FEAT_MAP[@]}"; do set -- $e; [ -d "$2" ] && echo "$1 $2"; done > "$BASE/features.txt"
  echo; cat "$BASE/MANIFEST.txt"
  echo "Next: python release/upload_to_hf.py --archives $BASE --namespace <hf user> --github_url <url>"
  ;;
*) sed -n 2,20p "$0"; exit 1 ;;
esac
