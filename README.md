# 3D Symmetry Detection: A Survey and Benchmark — code, data and results

Code and data to reproduce every result of the paper *3D Symmetry Detection: A Survey and
Benchmark* (Computers & Graphics): the six evaluated methods, the unified evaluation
protocol, every experiment (Tables 2–6, the analyses of Sec. 4.4, the curves of Figures 8
and 11), and a viewer for objects with their ground-truth and predicted symmetries.

## Quick start

```bash
conda env create -f environment/symbench.yml && conda activate symbench
bash tests/smoke_test.sh                 # 2 min, no download: checks the whole pipeline
hf auth login                            # Hugging Face; then accept the ShapeNet terms on its dataset page
bash data/download_data.sh               # datasets + released predictions (data/README.md)
bash experiments/run_all.sh              # every table and figure, from the released predictions
python tests/compare_results.py          # compares results/ with the values of the paper
```

To recompute the predictions as well (`--rerun`), create the environments of the GPU
methods (`environment/README.md`), prepare E3Sym with `bash methods/e3sym/setup_e3sym.sh`,
and run `bash experiments/run_all.sh --rerun`.

## Experiments

Each script evaluates the released predictions by default, or recomputes them first with
`--rerun` (optionally `--methods=moments,gisif,...`). Outputs go to `results/<experiment>/`.

| Script | Paper | Main outputs |
|---|---|---|
| `e1_main_tables.sh` | Tables 2 and 4, Figures 8 and 11, Table R1 of the response | `tab_shapenet.tex`, `tab_symmetria.tex`, `curves_*.pdf` |
| `e2_thresholds.sh` | confidence thresholds and 3DSymm top-k by cross-validation (Sec. 4.3) | `cv_*.txt` |
| `e3_curation.sh` | curated vs. removed ShapeNet objects (Table 3) | `removed_summary.md/.tex` |
| `e4_rotational.sh` | objects with near-continuous rotational symmetry (Sec. 4.2) | `*_revolution.csv`, `*_nonearrot.json` |
| `e5_orientation.sh` | Symmetria in canonical and rotated poses (Table 5) | `rotation_summary.md/.tex` |
| `e6_e3sym_retrain.sh` | E3Sym retrained on Sym-Easy-10K (`--train`: from scratch) | `sym_e3sym_compare.json`, loss figure |
| `e7_runtime.sh` | running times (Table 6; hardware dependent) | `runtime_*.csv` |

From the released predictions, every experiment runs on a CPU (E1–E5 in less than an hour
with 8 workers). With `--rerun`, Heat-Diffusion, E3Sym and Zero-shot need a CUDA GPU.

## Evaluation protocol

`evaluation/eval_unified.py` computes every metric with a single protocol:

1. normals of predicted and annotated planes normalized to unit length;
2. one confidence threshold per method and dataset, the same for all metrics, selected by
   repeated 5-fold cross-validation over objects (`cv_thresholds.py`): Heat-Diffusion 0.97
   (ShapeNet) / 0.60 (Symmetria), Zero-shot 0.94 / 0.90; 3DSymm, which orders its planes by
   residual, keeps its first k = 2 / 4 planes, selected in the same way;
3. near-duplicate predictions merged when e < 0.05;
4. F-score with optimal one-to-one matching and counts pooled over the dataset, for the
   standard {0.05, 0.10, 0.15, 0.20} and strict {0.02, …, 0.10} tolerance sets; AUC_F over
   τ ∈ (0, 0.20];
5. SDE on a seeded subset of 1,000 points; mAP and PHC with ε = θ = 0.01; AM and CR with a
   tolerance of 3 % of the bounding-box diagonal.

`--legacy` also reports the values of the evaluation scripts of the first submission.

## Viewer

```bash
# an object of the benchmark with the six methods (paper settings), interactive page
python tools/view_symmetry.py --preset shapenet850 --object todo/<name> --html view.html
# selected methods, static figure; several objects -> one row per object
python tools/view_symmetry.py --preset symmetria_test --random 6 --methods Zero-shot E3Sym --png grid.png
# any cloud and prediction files
python tools/view_symmetry.py --cloud obj.xz --gt obj-sym.txt --pred "Mine=obj.sym,conf=0.9"
```

Predicted planes are shown after the evaluation's pre-processing; a plane is drawn with a
solid edge when its error e to the closest ground-truth plane is at most 0.05 and with a red
dashed edge otherwise; hovering a plane in the HTML view shows its confidence and its error.
`tools/render_examples.py` and `tools/plot_dataset_figures.py` are the Polyscope renderers
used for the figures of the datasets.

## Repository structure

```
config.sh       paths and environments (all overridable from the shell)
methods/        the six methods and run_method.sh (methods/README.md)
evaluation/     eval_unified.py, cv_thresholds.py, make_tables.py, plot_curves.py, removed_summary.py
analysis/       curation of ShapeNet, rotational symmetry, rotated subsets
experiments/    one script per experiment, run_all.sh
symbench/       file formats and plane geometry (shared)
tools/          viewer and renderers
data/           download script, object lists, data/README.md
environment/    conda environments (exported/: exact versions used for the paper)
release/        scripts that built the release on the machine of the experiments
results_paper/  reference values of the paper (for tests/compare_results.py)
tests/          synthetic smoke test, comparison with the paper
```

## Notes on reproducibility

* All tables are recomputed exactly from the released predictions.
* Generalized moments, GISIF and 3DSymm reproduce the released predictions exactly.
  Heat-Diffusion reproduces them on ShapeNet above its confidence threshold; on Symmetria,
  running the released code again gives F-Score@standard/strict of 0.74/0.63 against
  0.75/0.64 for the stored predictions used in Table 4 (`methods/README.md`).
* Zero-shot reproduces the released predictions from the released features; recomputing the
  features gives the same values up to the non-determinism of GPU rendering.

## Citation

If you use this benchmark, please cite the paper (under review; this entry will be updated on
publication):

```bibtex
@article{sipiran2026symmetry,
  author  = {Sipiran, Ivan},
  title   = {{3D} Symmetry Detection: A Survey and Benchmark},
  journal = {Computers \& Graphics},
  year    = {2026},
  note    = {Under review}
}
```

Please also cite the datasets ([ShapeNet](https://shapenet.org), [Symmetria](https://doi.org/10.1007/s11263-025-02684-0))
and the original papers of the methods you use.

## License

The code written for this benchmark is released under the MIT License (`LICENSE`).
Third-party code keeps the terms of its authors: E3Sym is not redistributed (it is fetched
from its official repository by `methods/e3sym/setup_e3sym.sh`), and `methods/e3sym/patches/`
contains only our changes to it (a diff, and our evaluation and training scripts adapted from
its `test.py` and `train.py`). Data, on the Hugging Face Hub: the ShapeNet-derived point
clouds and annotations are in a gated repository, under the ShapeNet terms of use
(non-commercial research and education; `data/TERMS_SHAPENET.md`); the other data are public
(CC BY 4.0).
