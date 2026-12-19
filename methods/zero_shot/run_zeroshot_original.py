#!/usr/bin/env python3
"""
Zero-shot (DINOv2 back-projection) on .xz point clouds, reconstructing the pipeline
that produced the published ShapeNet-850 outputs (May 13; earlier version of
processing_symmetria.py).  Revision R2, point C.

Per object:
  1. load the .xz; centroid = mean, scale = max distance to the centroid;
  2. features = compute_features(cloud, model, device, view_quantity=114)   (384-d)
     -- by default on the RAW cloud, as the original script did (compute_features
        normalizes its input in place); --prenormalize passes the normalized cloud;
  3. planes  = compute_planes(normalized cloud, 384-d features), anchors mapped back
     with p * scale + centroid;                       (verified: reproduces the 850
                                                       outputs from the stored features)
  4. .npz with points (original coords), features_orig (384), features (PCA 3);
  5. .sym  <count> / plane nx ny nz px py pz score.

Place in the root of EnhancedBackProjection (next to `implementation`):
  python run_zeroshot_original.py --input_dir /data/Datasets/ShapeNet_Removed \
      --output_dir /data/Software/SIBGRAPI/output_removed_Isaac --keep_npz shapenet_removed_features
"""
import argparse
import glob
import lzma
import os
import os.path as osp

import numpy as np
import torch
from sklearn.decomposition import PCA

from implementation.utils import DINOWrapper
from implementation.compute import compute_features, compute_planes


def load_xz(path):
    with lzma.open(path, "rb") as f:
        return np.loadtxt(f)[:, :3].astype(np.float32)


def write_sym(path, normals, anchors, scores):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{normals.shape[0]}\n")
        for n, p, s in zip(normals.cpu().numpy(), anchors.cpu().numpy(), scores.cpu().numpy()):
            f.write("plane " + " ".join(str(v) for v in (*n, *p, s)) + "\n")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="<input_dir>/<class>/<name>.xz")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--keep_npz", required=True, help="folder for the feature .npz files")
    ap.add_argument("--views", type=int, default=114)
    ap.add_argument("--rot_aug", type=int, default=3)
    ap.add_argument("--prenormalize", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N files (tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:0")
    model = DINOWrapper(device=device, small=True, reg=True)

    files = sorted(glob.glob(osp.join(args.input_dir, "**", "*.xz"), recursive=True))
    if args.limit:
        files = files[:args.limit]
    print(f"{len(files)} shapes; views={args.views} rot_aug={args.rot_aug} "
          f"prenormalize={args.prenormalize}", flush=True)

    for k, path in enumerate(files, 1):
        rel = osp.relpath(osp.dirname(path), args.input_dir)
        name = osp.basename(path).split(".")[0]
        out_sym = osp.join(args.output_dir, rel, name + ".sym")
        out_npz = osp.join(args.keep_npz, rel, name + ".npz")
        if args.skip_existing and osp.exists(out_sym) and osp.exists(out_npz):
            continue

        raw = torch.from_numpy(load_xz(path)).to(device)
        centroid = raw.mean(dim=0)
        scale = (raw - centroid).norm(dim=-1).max()
        pc_norm = (raw - centroid) / scale

        pc_in = pc_norm.clone() if args.prenormalize else raw.clone()
        feats = compute_features(pc_in, model, device,
                                 view_quantity=args.views, rot_aug=args.rot_aug)
        if k == 1:  # diagnostic: what compute_features did to its input
            print(f"  compute_features input after call: mean {pc_in.mean(0).cpu().numpy().round(4)}, "
                  f"max radius {pc_in.norm(dim=-1).max().item():.4f}", flush=True)

        normals, anchors, scores = compute_planes(pc_norm, feats, device)
        anchors = anchors * scale + centroid
        write_sym(out_sym, normals, anchors, scores)

        f384 = feats.float().cpu().numpy()
        os.makedirs(osp.dirname(out_npz), exist_ok=True)
        np.savez_compressed(out_npz,
                            points=(pc_norm * scale + centroid).cpu().numpy(),
                            features_orig=f384,
                            features=PCA(n_components=3).fit_transform(f384).astype(np.float32))
        print(f"[{k}/{len(files)}] {rel}/{name}: {normals.shape[0]} planes", flush=True)


if __name__ == "__main__":
    main()
