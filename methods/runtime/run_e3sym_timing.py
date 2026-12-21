#!/usr/bin/env python3
"""
E3Sym inference with per-shape runtime logging (runtime_timer.py format).

Based on test2.py. Differences:
  * no DataLoader: shapes are processed one at a time in the main process,
    so data loading never overlaps with (or steals CPU from) the timed step;
  * only the detection step is timed (host->GPU copy, forward pass including
    the clustering of plane hypotheses, GPU->host copy of the planes);
    file reading and pre-processing are excluded, as for the other methods;
  * the same random subset of shapes as the other methods is used
    (--limit / --seed over the sorted list of .xz files of the dataset);
  * shapes are read from the .xz files of --subset_dir and pre-processed exactly
    as in the evaluation of the paper (run_e3sym_symmetria.preprocess, 10,000
    points, voxel downsampling to 512 points), with the normalization used there:
      --dataset shapenet   : --normalize none (the benchmark clouds are already in
                             the frame of E3Sym's training data);
      --dataset symmetria  : --normalize bbox (bounding box centered at the
                             origin, unit diagonal).

Place this file in the root of the E3Sym repository (next to test2.py) and
runtime_timer.py in the same folder.

Examples
--------
python run_e3sym_timing.py --config configs/test_fixed_noise.yaml \
    --dataset shapenet --subset_dir /data/ShapeNet850_xz \
    --output_dir results_timing/e3sym_shapenet \
    --limit 100 --seed 0 --timing_csv runtime_e3sym.csv --dataset_name ShapeNet

python run_e3sym_timing.py --config configs/test_fixed_noise.yaml \
    --dataset symmetria --subset_dir /data/Sym-Easy-10K \
    --output_dir results_timing/e3sym_symmetria \
    --limit 100 --seed 0 --timing_csv runtime_e3sym.csv --dataset_name Symmetria

python runtime_timer.py runtime_e3sym.csv
"""
import argparse
import glob
import lzma
import os
import os.path as osp
import random
import sys

import numpy as np
import torch
import yaml
from easydict import EasyDict
from tqdm import tqdm

sys.path.insert(0, os.getcwd())          # E3Sym repository (lib/, run_e3sym_symmetria.py)
from lib.model import SymmetryNet
from runtime_timer import ShapeTimer


# ---------------------------------------------------------------------------
# Output (same format as save_planes in test2.py)
# ---------------------------------------------------------------------------
def save_planes(planes, save_path):
    os.makedirs(osp.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        f.write(str(len(planes)) + "\n")
        for p in planes:
            normal = p[:3]
            center = -p[:3] * p[3]
            f.write("plane {} {} {} {} {} {} 1.0\n".format(
                normal[0], normal[1], normal[2], center[0], center[1], center[2]))


# ---------------------------------------------------------------------------
# Subset selection (identical to the runners of the other methods)
# ---------------------------------------------------------------------------
def select_subset(subset_dir, limit, seed):
    files = sorted(glob.glob(osp.join(subset_dir, "**", "*.xz"), recursive=True))
    if limit is not None and limit < len(files):
        files = sorted(random.Random(seed).sample(files, limit))
    return files


def stem(path):
    return osp.basename(path).split(".")[0]


# ---------------------------------------------------------------------------
# Symmetria input (pre-processing: run_e3sym_symmetria.preprocess)
# ---------------------------------------------------------------------------
def planes_to_original(planes, c, s):
    """n.y + d = 0 with y = (x - c)/s  ->  n.x + (d*s - n.c) = 0."""
    out = planes.copy()
    out[:, 3] = planes[:, 3] * s - planes[:, :3] @ c
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/test_fixed_noise.yaml")
    ap.add_argument("--dataset", choices=["shapenet", "symmetria"], required=True)
    ap.add_argument("--subset_dir", required=True,
                    help="Folder with the .xz files used by the other methods "
                         "(<class>/<object>.xz). Defines the shapes to run.")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--weights", default=None,
                    help="Overrides the weights of the config file.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0,
                    help="Seed of the random subset (same as other runners).")
    ap.add_argument("--timing_csv", default=None)
    ap.add_argument("--n_dense", type=int, default=10000,
                    help="Points kept before voxel downsampling (as in the paper).")
    ap.add_argument("--normalize", default=None,
                    help="Normalization of run_e3sym_symmetria.py; default as in the "
                         "paper: none (shapenet) or bbox (symmetria).")
    ap.add_argument("--method_name", default="E3Sym")
    ap.add_argument("--dataset_name", default=None)
    ap.add_argument("--cudnn_benchmark", action="store_true",
                    help="Enable cuDNN autotuning. By default the settings of "
                         "test2.py are kept (cuDNN disabled, deterministic).")
    args = ap.parse_args()
    if args.normalize is None:
        args.normalize = "none" if args.dataset == "shapenet" else "bbox"

    with open(args.config) as f:
        opts = EasyDict(yaml.safe_load(f))
    if args.weights:
        opts.weights = args.weights

    # Same seeding and cuDNN settings as test2.py
    random.seed(opts.seed)
    os.environ["PYTHONHASHSEED"] = str(opts.seed)
    np.random.seed(opts.seed)
    torch.manual_seed(opts.seed)
    torch.cuda.manual_seed_all(opts.seed)
    if args.cudnn_benchmark:
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = False

    model = SymmetryNet(opts.mlps, opts.ks, opts.radius, opts.rotations,
                        opts.thre, opts.nsample, opts.min_cluster_size).cuda()
    if opts.weights:
        print(">>> loading pretrained weights", opts.weights)
        model.load_state_dict(torch.load(opts.weights, map_location="cuda"))
    model.eval()

    files = select_subset(args.subset_dir, args.limit, args.seed)
    print(f"{len(files)} shapes selected from {args.subset_dir}")

    # ---- list of (name, category, path) --------------------------------------
    from run_e3sym_symmetria import load_xz as load_xz_eval, preprocess
    rng = np.random.default_rng(args.seed)
    jobs = [(stem(p), osp.basename(osp.dirname(p)), p) for p in files]

    timer = None
    if args.timing_csv:
        timer = ShapeTimer(args.timing_csv, method=args.method_name,
                           dataset=args.dataset_name or args.dataset)

    for name, category, src in tqdm(jobs):
        # ---- load and pre-process (not timed) -------------------------------
        pts, c, s = preprocess(load_xz_eval(src), args.n_dense, opts.npoints, rng,
                               args.normalize)
        pos = torch.as_tensor(pts, dtype=torch.float32)
        pos = pos.unsqueeze(0).contiguous()          # (1, N, 3), batch_size 1

        # ---- detection (timed) ----------------------------------------------
        if timer:
            with timer.measure(name, n_points=pos.shape[1]) as t:
                pos_gpu = pos.cuda(non_blocking=False);           t.lap("to_gpu")
                cluster_plane, cluster_batch = model(pos_gpu);    t.lap("network")
                cluster_plane = cluster_plane.cpu().numpy()
                cluster_batch = cluster_batch.cpu().numpy();      t.lap("to_cpu")
        else:
            cluster_plane, cluster_batch = model(pos.cuda())
            cluster_plane = cluster_plane.cpu().numpy()
            cluster_batch = cluster_batch.cpu().numpy()

        # ---- save (not timed) -------------------------------------------------
        planes = cluster_plane[cluster_batch == 0]
        if len(planes):
            planes = planes_to_original(planes, c, s)
        save_planes(planes, osp.join(args.output_dir, category, f"{name}_res.txt"))

    if timer:
        timer.close()
        print(f"Timing written to {args.timing_csv} "
              f"(the first {timer.warmup} shapes are warm-up)")


if __name__ == "__main__":
    main()
