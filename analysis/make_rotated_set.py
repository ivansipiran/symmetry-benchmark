#!/usr/bin/env python3
"""
Revision R2, point (I): rotated copy of a subset of a benchmark.

Selects --n objects (stratified by class folder, fixed seed), applies to each one an
independent uniformly random rotation about the origin (and, optionally, a random
translation of norm --translate x bounding-box diagonal), and writes:
  <dst_dir>/<class>/<name>.xz          rotated cloud (lzma text, "x y z" per line)
  <dst_dir>/<class>/<name>-sym.txt     annotation transformed accordingly
                                       (plane n p -> R n, R p + t; axis lines too)
  <dst_dir>/subset.txt                 "<class>/<name>" of the selected objects, to
                                       evaluate the same objects in canonical pose
  <dst_dir>/rotations.csv              rotation (quaternion) and translation per object

  python make_rotated_set.py --src_dir /data/Datasets/sym-easy-10k/test \
      --dst_dir /data/Datasets/sym-easy-10k-rot200 --n 200 --seed 0
"""
import argparse
import csv
import glob
import lzma
import os
import os.path as osp

import numpy as np


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R, q


def transform_gt(src, dst, R, t):
    out = []
    for line in open(src):
        tok = line.split()
        if tok and tok[0] in ('plane', 'axis') and len(tok) >= 7:
            v = np.array(list(map(float, tok[1:7])))
            n, p = R @ v[:3], R @ v[3:6] + t
            rest = tok[7:]
            out.append(' '.join([tok[0]] + [f'{a:.6f}' for a in (*n, *p)] + rest))
        else:
            out.append(line.rstrip('\n'))
    with open(dst, 'w') as f:
        f.write('\n'.join(out) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src_dir', required=True)
    ap.add_argument('--dst_dir', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--translate', type=float, default=0.0,
                    help='translation norm as a fraction of the bounding-box diagonal')
    opt = ap.parse_args()

    rng = np.random.default_rng(opt.seed)
    files = sorted(glob.glob(osp.join(opt.src_dir, '**', '*.xz'), recursive=True))
    by_cls = {}
    for f in files:
        by_cls.setdefault(osp.relpath(osp.dirname(f), opt.src_dir), []).append(f)
    # stratified selection, proportional to class size
    sel = []
    for c, fl in sorted(by_cls.items()):
        k = max(1, round(opt.n * len(fl) / len(files)))
        sel += list(rng.choice(fl, min(k, len(fl)), replace=False))
    sel = sorted(sel)[:opt.n] if len(sel) > opt.n else sorted(sel)

    os.makedirs(opt.dst_dir, exist_ok=True)
    rows, subset = [], []
    for f in sel:
        rel = osp.relpath(osp.dirname(f), opt.src_dir)
        name = osp.basename(f)[:-3]
        with lzma.open(f, 'rt') as fh:
            x = np.loadtxt(fh, usecols=(0, 1, 2), ndmin=2)
        R, q = random_rotation(rng)
        diag = float(np.linalg.norm(x.max(0) - x.min(0)))
        d = rng.normal(size=3)
        t = opt.translate * diag * d / np.linalg.norm(d)
        y = x @ R.T + t
        od = osp.join(opt.dst_dir, rel)
        os.makedirs(od, exist_ok=True)
        with lzma.open(osp.join(od, name + '.xz'), 'wt') as fh:
            np.savetxt(fh, y, fmt='%.6f')
        transform_gt(f[:-3] + '-sym.txt', osp.join(od, name + '-sym.txt'), R, t)
        subset.append(f'{rel}/{name}')
        rows.append([f'{rel}/{name}', *np.round(q, 6), *np.round(t, 6)])
    open(osp.join(opt.dst_dir, 'subset.txt'), 'w').write(''.join(s + '\n' for s in subset))
    with open(osp.join(opt.dst_dir, 'rotations.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['object', 'qw', 'qx', 'qy', 'qz', 'tx', 'ty', 'tz'])
        w.writerows(rows)
    cls = {}
    for s in subset:
        cls[s.split('/')[0]] = cls.get(s.split('/')[0], 0) + 1
    print(f'{len(subset)} objects written to {opt.dst_dir}: {cls}')


if __name__ == '__main__':
    main()
