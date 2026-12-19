#!/usr/bin/env python3
"""
Zero-shot symmetry detection (DINOv2 back-projection) on .xz point clouds,
with per-shape runtime logging (runtime_timer.py format).

Joins the two stages of the original pipeline into a single loop:
  1. processing_scanobjectnn.py : normalization, subsampling to 20,000 points,
     compute_features (114 views, DINOv2 ViT-S/14 with registers,
     back-projection), PCA to 3-d, .npz with points/features_orig/features;
  2. processing_symmetria.py    : load_compressed_point_cloud(.npz),
     compute_planes, .sym output.

Each step is the original code; only the input (.xz instead of .bin) and the
timing are new. Timed stages per shape:
     features      compute_features (rendering + DINOv2 + back-projection)
     pca           PCA of the 384-d features to 3-d
     plane_search  compute_planes
Excluded from the time, as for the other methods: reading the .xz,
normalization and subsampling, and writing/reading the intermediate .npz
(the original pipeline stores it on disk between the two stages; here it is
written to a temporary folder and read back with load_compressed_point_cloud,
so that compute_planes receives exactly the same input as before).
The DINOv2 model is loaded once, before the loop.

The shapes are the same random subset as for the other methods
(--limit / --seed over the sorted list of .xz files of --input_dir).

Place this file in the root of the zero-shot repository (next to the
`implementation` package) together with runtime_timer.py.

Example
-------
python run_zeroshot_timing.py --input_dir /data/ShapeNet850_xz \
    --output_dir results_timing/zeroshot_shapenet \
    --limit 105 --seed 0 --timing_csv runtime_zeroshot.csv --dataset_name ShapeNet
python run_zeroshot_timing.py --input_dir /data/Sym-Easy-10K \
    --output_dir results_timing/zeroshot_symmetria \
    --limit 105 --seed 0 --timing_csv runtime_zeroshot.csv --dataset_name Symmetria
python runtime_timer.py runtime_zeroshot.csv
"""
import argparse
import glob
import lzma
import os
import os.path as osp
import random
import tempfile

import numpy as np
import torch
from sklearn.decomposition import PCA

from implementation.utils import DINOWrapper, load_compressed_point_cloud
from implementation.compute import compute_features, compute_planes
from runtime_timer import ShapeTimer


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def select_subset(input_dir, limit, seed):
    files = sorted(glob.glob(osp.join(input_dir, "**", "*.xz"), recursive=True))
    if limit is not None and limit < len(files):
        files = sorted(random.Random(seed).sample(files, limit))
    return files


def load_xz(path):
    with lzma.open(path, "rb") as f:
        return np.loadtxt(f)[:, :3].astype(np.float32)


def write_sym(output_file, point_cloud, normals, points, dist):
    """Same output as processing_symmetria.py."""
    centroid = point_cloud.mean(dim=0)
    scale = (point_cloud - centroid).norm(dim=-1).max()
    points_orig = points * scale + centroid
    os.makedirs(osp.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        f.write(str(normals.shape[0]) + "\n")
        for j in range(normals.shape[0]):
            sym = normals[j].cpu().numpy()
            p = points_orig[j].cpu().numpy()
            d = dist[j].cpu().numpy()
            f.write("plane " + " ".join(str(v) for v in (*sym, *p, d)) + "\n")


class _NoTimer:
    """Stand-in for timer.measure(...) when no CSV is requested."""
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def lap(self, stage):
        pass

    def skip(self):
        pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True,
                    help="Folder with <class>/<object>.xz (same as other methods).")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0,
                    help="Seed of the random subset (same as other runners).")
    ap.add_argument("--n_sample", type=int, default=20000)
    ap.add_argument("--views", type=int, default=114)
    ap.add_argument("--keep_npz", default=None,
                    help="Folder where to keep the intermediate .npz "
                         "(default: temporary folder, deleted at the end).")
    ap.add_argument("--timing_csv", default=None)
    ap.add_argument("--method_name", default="Zero-shot")
    ap.add_argument("--dataset_name", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda:0")
    model = DINOWrapper(device=device, small=True, reg=True)        # loaded once

    files = select_subset(args.input_dir, args.limit, args.seed)
    print(f"{len(files)} shapes selected from {args.input_dir}")

    timer = None
    if args.timing_csv:
        timer = ShapeTimer(args.timing_csv, method=args.method_name,
                           dataset=args.dataset_name
                           or osp.basename(osp.normpath(args.input_dir)))

    tmp = tempfile.TemporaryDirectory() if args.keep_npz is None else None
    npz_root = args.keep_npz or tmp.name

    for k, path in enumerate(files, 1):
        name = osp.basename(path).split(".")[0]
        category = osp.basename(osp.dirname(path))
        print(f"[{k}/{len(files)}] {category}/{name}", end=" ... ", flush=True)
        npz_file = osp.join(npz_root, category, name + ".npz")
        os.makedirs(osp.dirname(npz_file), exist_ok=True)

        # ---- load, normalize, subsample (not timed; as processing_scanobjectnn)
        point_cloud = torch.from_numpy(load_xz(path)).float().to(device)
        centroid = point_cloud.mean(dim=0)
        scale = (point_cloud - centroid).norm(dim=-1).max()
        point_cloud_norm = (point_cloud - centroid) / scale
        n_pts = point_cloud_norm.shape[0]
        if n_pts > args.n_sample:
            idx = torch.randperm(n_pts, device=device)[:args.n_sample]
            pc_sample = point_cloud_norm[idx]
        else:
            pc_sample = point_cloud_norm

        ctx = timer.measure(name, n_points=pc_sample.shape[0]) if timer else _NoTimer()
        with ctx as t:
            # ---- stage 1: features (processing_scanobjectnn.py) -------------
            features = compute_features(pc_sample, model, device,
                                        view_quantity=args.views)
            t.lap("features")
            features_pca = PCA(n_components=3).fit_transform(features.cpu().numpy())
            features_pca = torch.from_numpy(features_pca).float()
            t.lap("pca")

            # ---- intermediate .npz (excluded from the time) ------------------
            pc_scene = pc_sample * scale + centroid
            np.savez_compressed(npz_file,
                                points=pc_scene.cpu().numpy(),
                                features_orig=features.cpu().numpy(),
                                features=features_pca.numpy())
            pc_loaded, feats_loaded = load_compressed_point_cloud(npz_file, device)
            t.skip()

            # ---- stage 2: plane search (processing_symmetria.py) -------------
            normals, points, dist = compute_planes(pc_loaded, feats_loaded, device)
            t.lap("plane_search")

        write_sym(osp.join(args.output_dir, category, name + ".sym"),
                  pc_loaded, normals, points, dist)
        print(f"{normals.shape[0]} planes")

    if timer:
        timer.close()
        print(f"Timing written to {args.timing_csv} "
              f"(the first {timer.warmup} shapes are warm-up)")
    if tmp is not None:
        tmp.cleanup()


if __name__ == "__main__":
    main()
