#!/usr/bin/env python3
"""
E3Sym inference on Symmetria (.xz point clouds) with the released ShapeNet weights.
Revision, point (E): cross-dataset generalization test requested by Reviewer 2.

Pre-processing replicates the ShapeNet evaluation input of E3Sym (ShapeNetEval3):
  * ShapeNet models are normalized meshes (bounding box centered at the origin,
    unit bounding-box diagonal) from which 10,000 surface points are sampled and
    voxel-downsampled to `npoints` (512) points with lib.dataset.voxel_downsample;
  * here each Symmetria cloud is centered at its bounding-box center, scaled to unit
    bounding-box diagonal, randomly subsampled to 10,000 points (fixed seed), and
    voxel-downsampled in the same way.
The detected planes are mapped back to the original coordinates of the cloud and
written in the format of test2.py: <output_dir>/<class>/<name>_res.txt.

Place this file in the root of the E3Sym repository (/data/Software/e3sym), next to
test2.py, and run:

  python run_e3sym_symmetria.py --config configs/test_fixed_noise.yaml \
      --input_dir /data/Datasets/sym-easy-10k/test \
      --output_dir /data/Software/SIBGRAPI/output_sym_easy_e3sym

Evaluate with:
  python eval_unified.py --gt_path /data/Datasets/sym-easy-10k/test \
      --method E3Sym=/data/Software/SIBGRAPI/output_sym_easy_e3sym,prefix=_res.txt \
      --am_relative --workers 12 --out sym_e3sym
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

from lib.dataset import voxel_downsample
from lib.model import SymmetryNet


def load_xz(path):
    with lzma.open(path, "rt") as f:
        return np.loadtxt(f, usecols=(0, 1, 2), ndmin=2).astype(np.float32)


def preprocess(points, n_dense, npoints, rng, normalize="bbox"):
    """normalize='bbox': center at the bounding-box center, unit bounding-box diagonal
    (E3Sym's ShapeNet convention for objects in canonical pose, e.g. Symmetria).
    normalize='none': feed the coordinates as they are (ShapeNet benchmark .xz files,
    already in the frame of E3Sym's normalized meshes, but rotated: their axis-aligned
    box is larger than the canonical one, so 'bbox' would shrink them).
    normalize='center': center at the bounding-box center, keep the scale.
    normalize='centroid': center at the centroid, keep the scale (ShapeNet benchmark
    .xz files: already normalized in scale, rotated, and some translated away from the
    origin; E3Sym is sensitive to the position of the shape)."""
    lo, hi = points.min(0), points.max(0)
    if normalize == "none":
        c, s = np.zeros(3, np.float32), 1.0
    elif normalize == "center":
        c, s = 0.5 * (lo + hi), 1.0
    elif normalize == "sphere":
        # rotation-invariant: centroid at the origin, bounding sphere of diameter 1
        # (the bounding box of unit diagonal of the training shapes fits in it)
        c = points.mean(0)
        s = 2.0 * float(np.linalg.norm(points - c, axis=1).max()) or 1.0
    elif normalize == "centroid":
        # the centroid of a reflection-symmetric shape lies on every symmetry plane;
        # the center of the axis-aligned box of a ROTATED shape in general does not
        c, s = points.mean(0), 1.0
    else:
        c = 0.5 * (lo + hi)
        s = float(np.linalg.norm(hi - lo)) or 1.0
    x = (points - c) / s
    if len(x) > n_dense:
        x = x[rng.choice(len(x), n_dense, replace=False)]
    pts = voxel_downsample(torch.from_numpy(np.ascontiguousarray(x)), npoints=npoints, size=0.01)
    return pts.float(), c, s


def to_original(planes, c, s):
    """n.y + d = 0 with y = (x - c)/s  ->  n.x + (d*s - n.c) = 0 (normals unchanged)."""
    out = planes.copy()
    out[:, 3] = planes[:, 3] * s - planes[:, :3] @ c
    return out


def save_planes(planes, path):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{len(planes)}\n")
        for p in planes:
            n = p[:3] / (np.linalg.norm(p[:3]) or 1.0)
            d = p[3] / (np.linalg.norm(p[:3]) or 1.0)
            q = -n * d                                   # point of the plane closest to the origin
            f.write(f"plane {n[0]} {n[1]} {n[2]} {q[0]} {q[1]} {q[2]} 1.0\n")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/test_fixed_noise.yaml")
    ap.add_argument("--input_dir", required=True, help="<input_dir>/<class>/<name>.xz")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--weights", default=None, help="overrides the weights of the config")
    ap.add_argument("--n_dense", type=int, default=10000)
    ap.add_argument("--normalize", choices=["bbox", "center", "centroid", "sphere", "none"], default="bbox",
                    help="bbox (Symmetria) or centroid (ShapeNet benchmark .xz)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--subset", default=None,
                    help='file with "class/name" or "name" per line: process only these objects')
    args = ap.parse_args()

    with open(args.config) as f:
        opts = EasyDict(yaml.safe_load(f))
    if args.weights:
        opts.weights = args.weights

    # same seeding and cuDNN settings as test2.py
    random.seed(opts.seed)
    os.environ["PYTHONHASHSEED"] = str(opts.seed)
    np.random.seed(opts.seed)
    torch.manual_seed(opts.seed)
    torch.cuda.manual_seed_all(opts.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False

    model = SymmetryNet(opts.mlps, opts.ks, opts.radius, opts.rotations,
                        opts.thre, opts.nsample, opts.min_cluster_size).cuda()
    if opts.weights:
        print(">>> loading pretrained weights", opts.weights)
        state = torch.load(opts.weights, map_location="cuda")
        if isinstance(state, dict):                      # training checkpoints may wrap the weights
            for key in ("state_dict", "model", "model_state_dict", "net"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
        model.load_state_dict(state)
    model.eval()

    files = sorted(glob.glob(osp.join(args.input_dir, "**", "*.xz"), recursive=True))
    if args.subset:
        with open(args.subset) as fh:
            wanted = {l.strip() for l in fh if l.strip()}
        def key(p):
            rel = osp.relpath(osp.dirname(p), args.input_dir)
            name = osp.splitext(osp.basename(p))[0]
            return f"{rel}/{name}", name
        files = [p for p in files if key(p)[0] in wanted or key(p)[1] in wanted]
    print(f"{len(files)} objects in {args.input_dir}")
    rng = np.random.default_rng(args.seed)
    n_fail = 0
    for path in tqdm(files):
        rel = osp.relpath(osp.dirname(path), args.input_dir)
        name = osp.splitext(osp.basename(path))[0]
        out = osp.join(args.output_dir, rel, f"{name}_res.txt")
        if args.skip_existing and osp.exists(out):
            continue
        try:
            pts, c, s = preprocess(load_xz(path), args.n_dense, opts.npoints, rng, args.normalize)
            cluster_plane, cluster_batch = model(pts.unsqueeze(0).cuda())
            planes = cluster_plane.cpu().numpy()[cluster_batch.cpu().numpy() == 0]
            if len(planes):
                planes = to_original(planes, c, s)
        except Exception as exc:                  # keep going; the object counts as 0 planes
            print(f"[error] {path}: {exc}")
            planes, n_fail = np.zeros((0, 4)), n_fail + 1
        save_planes(planes, out)
    print(f"done; {n_fail} objects failed")


if __name__ == "__main__":
    main()
