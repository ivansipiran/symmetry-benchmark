#!/usr/bin/env python3
"""
Zero-shot, plane-search stage only, from stored feature files (.npz with
points / features_orig / features).  Revision R2, point C (reproducibility).

Hypothesis being tested: the published ShapeNet-850 outputs (May 13) were produced by
the earlier version of processing_symmetria.py, which
  * computed the 384-d DINOv2 features in memory and passed THOSE (not the 3-d PCA)
    to compute_planes, and
  * ran compute_planes on the NORMALIZED cloud (centroid at the origin, max radius 1;
    compute_features normalizes its input in place), mapping the anchors back with
    p * scale + centroid.
The current processing_symmetria.py instead feeds the 3-d PCA features and the cloud
in original coordinates, and then applies p * scale + centroid a second time.

  --features orig|pca          which stored features go to compute_planes
  --frame normalized|original  coordinates in which compute_planes runs

Place in the root of EnhancedBackProjection (next to `implementation`) and run:
  python zs_planes_from_npz.py --npz_dir DIR --output_dir OUT --features orig --frame normalized
"""
import argparse
import glob
import os
import os.path as osp

import numpy as np
import torch

from implementation.compute import compute_planes


def write_sym(path, normals, anchors, scores):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{normals.shape[0]}\n")
        for n, p, s in zip(normals.cpu().numpy(), anchors.cpu().numpy(), scores.cpu().numpy()):
            f.write("plane " + " ".join(str(v) for v in (*n, *p, s)) + "\n")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--features", choices=["orig", "pca"], default="orig")
    ap.add_argument("--frame", choices=["normalized", "original"], default="normalized")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    files = sorted(glob.glob(osp.join(args.npz_dir, "**", "*.npz"), recursive=True))
    print(f"{len(files)} files; features={args.features}, frame={args.frame}")
    for k, fpath in enumerate(files, 1):
        rel = osp.relpath(osp.dirname(fpath), args.npz_dir)
        name = osp.splitext(osp.basename(fpath))[0]
        out = osp.join(args.output_dir, rel, name + ".sym")
        if args.skip_existing and osp.exists(out):
            continue
        z = np.load(fpath)
        pts = torch.from_numpy(z["points"].astype(np.float32)).to(device)
        if args.features == "orig":
            key = "features_orig" if "features_orig" in z.files else "features_original"
        else:
            key = "features"
        feats = torch.from_numpy(z[key].astype(np.float32)).to(device)

        centroid = pts.mean(dim=0)
        scale = (pts - centroid).norm(dim=-1).max()
        if args.frame == "normalized":
            normals, anchors, scores = compute_planes((pts - centroid) / scale, feats, device)
            anchors = anchors * scale + centroid
        else:
            normals, anchors, scores = compute_planes(pts, feats, device)
        write_sym(out, normals, anchors, scores)
        print(f"[{k}/{len(files)}] {name}: {normals.shape[0]} planes", flush=True)


if __name__ == "__main__":
    main()
