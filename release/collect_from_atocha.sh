#!/usr/bin/env bash
# Brings into the repository what only exists on the machine where the experiments were run:
# the Zero-shot implementation, the state of the E3Sym repository (commit + local changes),
# the exact software environments, the object lists of the revision, and the reference
# results of the paper (results_paper/, compared by tests/compare_results.py).
# The code of the other methods is already in the repository; this script reports any
# difference with the copies on the machine and takes the machine's version.
#
#   bash release/collect_from_atocha.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/.." && pwd)
source "$HERE/paths_atocha.sh"
miss() { echo "  MISSING: $1"; }

echo "== method code (machine vs. repository)"
for e in "${SRC_CODE[@]}"; do set -- $e; rel=$1; dst=$REPO/$1; shift
  for f in "$@"; do
    [ -f "$f" ] || { miss "$f"; continue; }
    b=$(basename "$f")
    if [ -f "$dst/$b" ] && cmp -s "$f" "$dst/$b"; then echo "  same      $rel/$b"
    else echo "  UPDATED   $rel/$b"; cp "$f" "$dst/$b"; fi
  done
done

echo "== Zero-shot implementation"
if [ -d "$SRC_ZS/implementation" ]; then
  rsync -a --exclude '__pycache__' --exclude '*.pth' --exclude '*.pt' "$SRC_ZS/implementation" "$REPO/methods/zero_shot/"
  du -sh "$REPO/methods/zero_shot/implementation"
  ( cd "$SRC_ZS" && git rev-parse HEAD 2>/dev/null > "$REPO/methods/zero_shot/SOURCE_COMMIT"
    git status --short 2>/dev/null > "$REPO/methods/zero_shot/SOURCE_STATUS.txt" ) || true
else miss "$SRC_ZS/implementation"; fi

echo "== E3Sym repository state"
if [ -d "$SRC_E3SYM/.git" ]; then
  ( cd "$SRC_E3SYM"
    git rev-parse HEAD > "$REPO/methods/e3sym/E3SYM_COMMIT"
    git diff > "$REPO/methods/e3sym/patches/local.patch"
    git status --short > "$REPO/methods/e3sym/patches/status.txt"
    git ls-files --others --exclude-standard | grep -E '\.(py|yaml|sh)$' | grep -v '^log' > "$REPO/methods/e3sym/patches/untracked.txt" || true )
  # files of our runs that are not in the official repository (untracked there)
  for f in configs/train_symeasy10k.yaml configs/test_fixed_noise.yaml train_symmetry.py test2.py; do
    cp "$SRC_E3SYM/$f" "$REPO/methods/e3sym/patches/" 2>/dev/null && echo "  patches/$(basename $f)" || miss "$SRC_E3SYM/$f"
  done
  echo "  commit $(cat "$REPO/methods/e3sym/E3SYM_COMMIT"), local.patch $(wc -l < "$REPO/methods/e3sym/patches/local.patch") lines"
  echo "  other untracked code files (listed in patches/untracked.txt, not copied)"
else miss "$SRC_E3SYM/.git"; fi

echo "== environments"
mkdir -p "$REPO/environment/exported"
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null
for env in "${ENV_NAMES[@]}"; do
  conda env export -n "$env" --no-builds > "$REPO/environment/exported/$env.yml" 2>/dev/null \
    && echo "  $env.yml" || miss "conda env $env"
done
ACTV=$(find "$VENV_HD" -maxdepth 3 -path '*/bin/activate' 2>/dev/null | head -1)
if [ -n "$ACTV" ]; then
  ( source "$ACTV"; python --version; pip freeze ) > "$REPO/environment/exported/heat_diffusion_venv.txt"
  echo "  heat_diffusion_venv.txt ($ACTV)"
else miss "venv under $VENV_HD"; fi
{ uname -a; nvidia-smi --query-gpu=name,driver_version --format=csv 2>/dev/null; nvcc --version 2>/dev/null | tail -1; } \
  > "$REPO/environment/exported/system.txt"

echo "== object lists"
mkdir -p "$REPO/data/lists"
ls "$SRC_SHAPENET850"/todo/*.xz | xargs -n1 basename | sed 's/\.xz$//; s/^/todo\//' > "$REPO/data/lists/shapenet850.txt"
ls "$SRC_SHAPENET_REM"/todo/*.xz | xargs -n1 basename | sed 's/\.xz$//; s/^/todo\//' > "$REPO/data/lists/shapenet_removed.txt"
for e in "${SRC_LISTS[@]}"; do set -- $e
  mkdir -p "$(dirname "$REPO/data/lists/$1")"
  cp "$2" "$REPO/data/lists/$1" 2>/dev/null && echo "  $1" || miss "$2"
done

echo "== reference results of the paper -> results_paper/"
mkdir -p "$REPO/results_paper"
for f in final_shapenet final_symmetria removed_all removed_borderline removed_corrected sn850_e3sym_centroid \
         sym200_canon sym200_rot shapenet_nonearrot symmetria_nonearrot sym_e3sym_compare sn_conf_sweep \
         sym_conf_sweep shapenet_3dsymm_topk symmetria_3dsymm_topk; do
  cp "$W/$f.json" "$REPO/results_paper/" 2>/dev/null && echo "  $f.json" || miss "$W/$f.json"
done
cp "$W"/tab_shapenet.tex "$W"/tab_symmetria.tex "$W"/removed_summary.md "$W"/rotation_summary.md \
   "$W"/curves_shapenet.pdf "$W"/curves_symmetria.pdf "$REPO/results_paper/" 2>/dev/null || true

echo "== secrets / absolute paths left in the copied code (review before pushing)"
grep -rnE "/home/|/data/|api[_-]?key|token|password" "$REPO/methods" --include=*.py | grep -v paths_atocha | head -20
echo "== large files (GitHub refuses > 100 MB)"; find "$REPO" -type f -size +50M -exec ls -lh {} \;
