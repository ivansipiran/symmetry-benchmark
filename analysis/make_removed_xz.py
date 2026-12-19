#!/usr/bin/env python3
"""
Builds the evaluation set of the REMOVED ShapeNet objects whose annotation is
usable (revision, point C), in the same layout as the curated subset:
  <out_dir>/todo/<name>.xz        point cloud (lzma text, "x y z" per line)
  <out_dir>/todo/<name>-sym.txt   ground truth
for the objects classified by classify_removed.py as
  borderline  -> original annotation (all its planes were already acceptable),
  shifted     -> corrected annotation (offset re-fitted),
  misoriented -> corrected annotation (plane found by the global search).
Asymmetric objects are excluded.

The point clouds must be produced like those of the curated subset. Check first:
  python make_removed_xz.py --check --orig_dir /data/Software/e3sym/fixedGT \
      --curated_dir /data/Datasets/ShapeNet_Symmetry_850/todo
which compares a few curated .xz files with their OBJ (vertices or surface samples?).

  python make_removed_xz.py --orig_dir /data/Software/e3sym/fixedGT \
      --analysis curation_analysis.csv --fixed_gt_dir shapenet_removed_fixed \
      --out_dir /data/Datasets/ShapeNet_Removed --mode sample --n_points 10000
"""
import argparse
import csv
import glob
import lzma
import os
import os.path as osp
import shutil

import numpy as np
import trimesh


def load_xz(p):
    with lzma.open(p, 'rt') as f:
        return np.loadtxt(f, usecols=(0, 1, 2), ndmin=2)


def check(orig_dir, curated_dir, k=5):
    for p in sorted(glob.glob(osp.join(curated_dir, '*.xz')))[:k]:
        name = osp.splitext(osp.basename(p))[0]
        x = load_xz(p)
        m = trimesh.load(osp.join(orig_dir, name + '.obj'), force='mesh', process=False)
        v = np.asarray(m.vertices)
        same_v = len(v) == len(x) and np.allclose(np.sort(v, 0), np.sort(x, 0), atol=1e-5)
        print(f'{name}: xz {len(x)} points, OBJ {len(v)} vertices, xz == vertices: {same_v}; '
              f'bbox xz {np.round(x.min(0), 3)}..{np.round(x.max(0), 3)}, '
              f'OBJ {np.round(v.min(0), 3)}..{np.round(v.max(0), 3)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig_dir', required=True)
    ap.add_argument('--curated_dir', default='/data/Datasets/ShapeNet_Symmetry_850/todo')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--analysis', default='curation_analysis.csv')
    ap.add_argument('--fixed_gt_dir', default='shapenet_removed_fixed')
    ap.add_argument('--out_dir', default='/data/Datasets/ShapeNet_Removed')
    ap.add_argument('--mode', choices=['sample', 'vertices'], default='sample')
    ap.add_argument('--n_points', type=int, default=10000)
    opt = ap.parse_args()

    if opt.check:
        check(opt.orig_dir, opt.curated_dir)
        return

    rows = [r for r in csv.DictReader(open(opt.analysis))
            if r['kept'] == '0' and r['type'] in ('borderline', 'shifted', 'misoriented')]
    out = osp.join(opt.out_dir, 'todo')
    os.makedirs(out, exist_ok=True)
    counts = {}
    for r in rows:
        name = r['name']
        mesh = trimesh.load(osp.join(opt.orig_dir, name + '.obj'), force='mesh', process=False)
        if opt.mode == 'vertices':
            x = np.asarray(mesh.vertices)
        else:
            x = np.asarray(trimesh.sample.sample_surface(mesh, opt.n_points, seed=0)[0])
        with lzma.open(osp.join(out, name + '.xz'), 'wt') as f:
            np.savetxt(f, x, fmt='%.6f')
        gt = (osp.join(opt.fixed_gt_dir, 'todo', name + '-sym.txt') if r['type'] != 'borderline'
              else osp.join(opt.orig_dir, name + '.txt'))
        shutil.copy(gt, osp.join(out, name + '-sym.txt'))
        counts[r['type']] = counts.get(r['type'], 0) + 1
    print(f'{len(rows)} objects written to {out}:', counts)


if __name__ == '__main__':
    main()
