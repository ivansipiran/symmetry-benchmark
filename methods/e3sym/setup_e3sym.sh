#!/usr/bin/env bash
# Prepares the official E3Sym code (Li et al., ICCV 2023) for the benchmark.
# The official repository is not redistributed here: it is cloned at the commit we used,
# our local changes are applied (patches/local.patch, recorded on the machine where the
# experiments were run), and our scripts are copied into it.
#
#   bash methods/e3sym/setup_e3sym.sh            # -> third_party/e3sym
#
# Then create its environment following the official README (PyTorch + CUDA) plus
# `pip install easydict pyyaml tqdm`, and place the released ShapeNet weights at
# third_party/e3sym/pretrained/model.pth (path used by configs/test_fixed_noise.yaml).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../config.sh"
URL=https://github.com/renwuli/e3sym.git
COMMIT=$(cat "$HERE/E3SYM_COMMIT" 2>/dev/null || echo "")

if [ ! -d "$E3SYM_DIR/.git" ]; then
  mkdir -p "$(dirname "$E3SYM_DIR")"
  git clone "$URL" "$E3SYM_DIR"
fi
cd "$E3SYM_DIR"
if [ -n "$COMMIT" ]; then git checkout -q "$COMMIT"; else
  echo "WARNING: methods/e3sym/E3SYM_COMMIT is missing; using the default branch"; fi
if [ -s "$HERE/patches/local.patch" ]; then
  git apply --check "$HERE/patches/local.patch" 2>/dev/null && git apply "$HERE/patches/local.patch" \
    || echo "local.patch already applied or not applicable; check with git status"
fi
mkdir -p configs lib
cp "$HERE/run_e3sym_symmetria.py" .
cp "$HERE/patches/test_fixed_noise.yaml" configs/test_fixed_noise.yaml
cp "$HERE/symmetria_xz_dataset.py" lib/symmetria_xz_dataset.py
[ -f "$HERE/patches/train_symeasy10k.yaml" ] && cp "$HERE/patches/train_symeasy10k.yaml" configs/
for f in train_symmetry.py test2.py; do [ -f "$HERE/patches/$f" ] && cp "$HERE/patches/$f" .; done
echo "E3Sym ready in $E3SYM_DIR (commit $(git rev-parse --short HEAD))"
[ -f "$E3SYM_WEIGHTS" ] || echo "Missing weights: $E3SYM_WEIGHTS (released ShapeNet weights, see the official README)"
