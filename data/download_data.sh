#!/usr/bin/env bash
# Downloads the data of the benchmark from the Hugging Face Hub into data/ (or $DATA).
#
#   bash data/download_data.sh                  # ShapeNet subsets, Symmetria test split, predictions
#   bash data/download_data.sh all              # every archive (also Symmetria train/valid, E3Sym checkpoint)
#   bash data/download_data.sh features         # Zero-shot features (~45 GB)
#   bash data/download_data.sh zeroshot_features/shapenet850   # one feature folder
#   bash data/download_data.sh predictions.tar.gz symmetria_test.tar.gz
#
# The ShapeNet-derived archives are in a gated repository (ShapeNet terms of use): accept the
# terms on its page once, and log in with `hf auth login` (or export HF_TOKEN). Without access,
# everything else is downloaded and the Symmetria experiments can run.
# Needs: pip install huggingface_hub
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"
activate "$ACT_EVAL"
python "$HERE/download_data.py" "$@" --data "$DATA" --list "$HERE/RELEASE_FILES" \
  --repo_open "$HF_REPO" --repo_shapenet "$HF_REPO_SHAPENET" ${HF_REVISION:+--revision "$HF_REVISION"}
