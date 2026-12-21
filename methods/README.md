# Methods

All six methods are run through one entry point, with the parameters of the paper:

```bash
bash methods/run_method.sh METHOD PROFILE INPUT_DIR OUTPUT_DIR [--limit N]
#   METHOD  moments | gisif | 3dsymm | heat_diffusion | e3sym | zero_shot
#   PROFILE shapenet | symmetria | rotated
```

Input: `<INPUT_DIR>/<class>/<name>.xz` (lzma text, `x y z` per line). Output: one file per
object, `<OUTPUT_DIR>/<class>/<name>.sym` (E3Sym: `<name>_res.txt`), with an optional count
line followed by `plane nx ny nz px py pz [confidence]` lines.

| Method | Code | Parameters (paper) | Environment | GPU |
|---|---|---|---|---|
| Generalized moments (Martinet et al. 2006) | `generalized_moments/` — our point-cloud implementation | `--n-samples 2000 --error-thresh 0.05`; ShapeNet: at most 3 planes; Symmetria: no limit | `symbench` | no |
| GISIF (Wang et al. 2014) | `gisif/` — our point-cloud implementation | defaults, at most 3 planes | `symbench` | no |
| 3DSymm (Nagar & Raman 2020) | `3dsymm/` — our implementation (no public code) | defaults of the original paper; up to 8 planes ordered by residual; the evaluation keeps the first 2 (ShapeNet) / 4 (Symmetria) | `symbench` | no |
| Heat-Diffusion (Sipiran et al. 2014) | `heat_diffusion/experiment_diffusion.py` (original), launched by `run_heat_diffusion.py` | none; confidence = 1 − CD/100, thresholds 0.97 (ShapeNet) / 0.60 (Symmetria) applied at evaluation | `symbench-hd` | yes |
| E3Sym (Li et al. 2023) | official code, prepared by `e3sym/setup_e3sym.sh`; our wrapper `run_e3sym_symmetria.py` | released ShapeNet weights; input normalization `none` (ShapeNet), `bbox` (Symmetria), `sphere` (orientation experiment), `centroid` (curation experiment) | official | yes |
| Zero-shot (Aguirre & Sipiran 2025) | `zero_shot/implementation` + `run_zeroshot_original.py` | 114 views, 3 rotation augmentations, 384-d DINOv2 features, plane search on the cloud normalized to the unit sphere; thresholds 0.94 / 0.90 at evaluation | `symbench-zeroshot` | yes |

## Reproducibility of the released predictions

Checked by running each method again on 10 objects and comparing with the released files
(`evaluation/compare_sym_outputs.py`):

| Method | ShapeNet | Symmetria |
|---|---|---|
| Generalized moments | identical (10/10) | identical (10/10) |
| GISIF | identical (10/10) | identical (10/10) |
| 3DSymm | identical (10/10) | 9/10 identical (one order-10 object differs) |
| Heat-Diffusion | identical above the confidence threshold (10/10); 8/10 without it | not identical (see below) |
| Zero-shot | identical from the stored features (10/10); features recomputed from scratch match up to GPU non-determinism (cosine 1.000) | identical from the stored features (10/10) |
| E3Sym | deterministic given the weights and `--seed` | idem |

**Heat-Diffusion.** `experiment_diffusion.py` resamples each cloud to 10,000 points with an
unseeded `np.random.permutation`, and dropping or duplicating points changes the result when
a cloud has a different number of points. The released predictions were produced without a
seed; `run_heat_diffusion.py` fixes it (`--seed 0`) so that new runs are repeatable. Running
Heat-Diffusion again on the Symmetria test split gives F-Score@standard/strict 0.74/0.63
(threshold selected by cross-validation) against 0.75/0.64 for the predictions used in
Table 4; both runs are released (`predictions/symmetria_test/heat_diffusion` and
`heat_diffusion_rerun`).

**Zero-shot.** The published outputs were produced by an earlier version of the processing
script: features computed on the raw cloud (normalized inside `compute_features`), plane
search with the 384-d features on the normalized cloud, anchors mapped back with
`p · scale + centroid`. `run_zeroshot_original.py` reproduces that pipeline;
`zs_planes_from_npz.py --features orig --frame normalized` runs only the plane search from
the released features (`ZS_FROM_FEATURES=1 ZS_FEATURES_DIR=... bash methods/run_method.sh zero_shot ...`).

## Running times (Table 6)

`runtime/runtime_timer.py` times only the detection call of each object (first objects are
warm-up); `runtime/run_e3sym_timing.py` and `runtime/run_zeroshot_timing.py` are the timed
runners of the GPU methods. See `experiments/e7_runtime.sh`.
