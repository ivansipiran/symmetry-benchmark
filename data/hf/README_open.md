---
pretty_name: "3D Symmetry Detection Benchmark"
license: cc-by-4.0
viewer: false
tags:
  - 3d
  - point-cloud
  - symmetry-detection
  - benchmark
size_categories:
  - 10K<n<100K
---

# 3D Symmetry Detection Benchmark

Data of the paper *3D Symmetry Detection: A Survey and Benchmark* (Computers & Graphics).
Code, evaluation and experiments: {GITHUB_URL}.

The ShapeNet subsets of the benchmark are derived from ShapeNetCore and are available, under
the ShapeNet Terms of Use, at https://huggingface.co/datasets/{REPO_SHAPENET} (access on request).

| File | Content |
|---|---|
| `archives/symmetria_test.tar.gz` | Symmetria Sym-Easy-10K, test split (1,002 objects): `symmetria/sym-easy-10k/test/<class>/<name>.xz`, `<name>-sym.txt` |
| `archives/symmetria_trainvalid.tar.gz` | train (7,002) and valid (1,998) splits, used only to retrain E3Sym |
| `archives/predictions.tar.gz` | every prediction of the six methods used in the paper: `predictions/<dataset>/<method>/...` |
| `archives/e3sym_symeasy10k.tar.gz` | E3Sym retrained on Sym-Easy-10K: selected checkpoint and training log |
| `zeroshot_features/<dataset>/` | DINOv2 features (384-d per point) of the Zero-shot method, one `.npz` per object (ShapeNet 850, Symmetria test, removed ShapeNet objects, rotated Symmetria subset; ~45 GB) |
| `MANIFEST.txt` | SHA-256 checksums |

## Download

```bash
bash data/download_data.sh          # from the code repository; `all` for every archive, `features` for the features
```

## Format

`<name>.xz`: lzma-compressed text, one point `x y z` per line. Annotations and predictions:
number of entries, then `plane nx ny nz px py pz [confidence]` and, in Symmetria,
`axis ux uy uz cx cy cz angle`.

## Citation

```bibtex
{PAPER_BIBTEX}
```
