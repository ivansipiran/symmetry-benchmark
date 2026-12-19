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
  * two input modes:
      --dataset shapenet   : shapes come from the original E3Sym loader
                             (ShapeNetEval3 over opts.eval_root), i.e. exactly
                             the input that produced the results in the paper;
                             --subset_dir only provides the list of the 850
                             object names, from which the subset is drawn.
      --dataset symmetria  : shapes are read from the Symmetria .xz files and
                             pre-processed with preprocess_symmetria().

Place this file in the root of the E3Sym repository (next to test2.py) and
runtime_timer.py in the same folder.

Examples
--------
python run_e3sym_timing.py --config configs/test_fixed_noise.yaml \
    --dataset shapenet --subset_dir /data/ShapeNet850_xz \
    --output_dir results_timing/e3sym_shapenet \
    --limit 105 --seed 0 --timing_csv runtime_e3sym.csv --dataset_name ShapeNet

python run_e3sym_timing.py --config configs/test_fixed_noise.yaml \
    --dataset symmetria --subset_dir /data/Sym-Easy-10K \
    --output_dir results_timing/e3sym_symmetria \
    --limit 105 --seed 0 --timing_csv runtime_e3sym.csv --dataset_name Symmetria

python runtime_timer.py runtime_e3sym.csv
"""
import argparse
import glob
import lzma
import os
import os.path as osp
import random

import numpy as np
import torch
import yaml
from easydict import EasyDict
from tqdm import tqdm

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
# Symmetria input
# ---------------------------------------------------------------------------
def load_xz(path):
    with lzma.open(path, "rb") as f:
        return np.loadtxt(f)[:, :3].astype(np.float32)


def preprocess_symmetria(points, npoints, rng):
    """Bring a Symmetria cloud to the input convention of E3Sym.

    !!! Must replicate ShapeNetEval3.__getitem__ (lib/dataset.py) !!!
    Current assumption: centre at the centroid, scale to the unit sphere,
    random subset of `npoints` points.

    Returns the network input and (centroid, scale), so that planes can be
    mapped back to the original coordinates.
    """
    c = points.mean(axis=0)
    x = points - c
    s = float(np.linalg.norm(x, axis=1).max()) or 1.0
    x = x / s
    idx = rng.choice(len(x), npoints, replace=len(x) < npoints)
    return x[idx], c, s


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
    ap.add_argument("--method_name", default="E3Sym")
    ap.add_argument("--dataset_name", default=None)
    ap.add_argument("--cudnn_benchmark", action="store_true",
                    help="Enable cuDNN autotuning. By default the settings of "
                         "test2.py are kept (cuDNN disabled, deterministic).")
    args = ap.parse_args()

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

    # ---- build the list of (name, category, loader) -------------------------
    if args.dataset == "shapenet":
        from lib.dataset import ShapeNetEval3
        dataset = ShapeNetEval3(opts.eval_root, opts.npoints)
        wanted = {stem(p): p for p in files}
        index = {}
        for i in tqdm(range(len(dataset)), desc="indexing ShapeNetEval3"):
            _, model_id = dataset[i]
            model_id = str(model_id)
            key = model_id if model_id in wanted else osp.basename(model_id)
            if key in wanted:
                index[key] = i
        missing = sorted(set(wanted) - set(index))
        if missing:
            print(f"[warning] {len(missing)} shapes of the subset are not in "
                  f"{opts.eval_root}, e.g. {missing[:3]}")
        jobs = [(k, osp.basename(osp.dirname(wanted[k])), index[k])
                for k in sorted(index, key=lambda k: wanted[k])]
    else:
        rng = np.random.default_rng(args.seed)
        jobs = [(stem(p), osp.basename(osp.dirname(p)), p) for p in files]

    timer = None
    if args.timing_csv:
        timer = ShapeTimer(args.timing_csv, method=args.method_name,
                           dataset=args.dataset_name or args.dataset)

    for name, category, src in tqdm(jobs):
        # ---- load and pre-process (not timed) -------------------------------
        if args.dataset == "shapenet":
            pos, _ = dataset[src]
            pos = torch.as_tensor(pos, dtype=torch.float32)
            c, s = None, None
        else:
            pts, c, s = preprocess_symmetria(load_xz(src), opts.npoints, rng)
            pos = torch.from_numpy(pts)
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
        if c is not None and len(planes):
            planes = planes_to_original(planes, c, s)
        save_planes(planes, osp.join(args.output_dir, category, f"{name}_res.txt"))

    if timer:
        timer.close()
        print(f"Timing written to {args.timing_csv} "
              f"(the first {timer.warmup} shapes are warm-up)")


if __name__ == "__main__":
    main()
