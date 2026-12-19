#!/usr/bin/env python3
"""
Revision R2, point (H): objects with continuous rotational symmetry (surfaces of
revolution) in a benchmark.

A surface of revolution is invariant under every rotation about its axis, so every
plane that contains the axis is a reflective symmetry; the annotation lists only a few
of them, and a detector that reports another valid plane is counted as wrong. This
script finds such objects geometrically and writes subset lists to evaluate the
methods with and without them (eval_unified.py --subset).

Per object (the .xz cloud, subsampled with a fixed seed):
  * candidate axes through the centroid: the three principal axes and, when the
    annotation has two or more planes, the intersections of pairs of planes;
  * each candidate is refined by a pattern search on the sphere;
  * rotation error of an axis = mean, over rotation angles that are not multiples of
    any small fraction of a turn (default 23, 47, 71, 97, 131, 163 degrees), of the
    symmetric mean nearest-neighbor distance between the cloud and its rotated copy,
    divided by the bounding-box diagonal;
  * the reference scale is the reflection error of the annotated planes, computed in
    the same way (cloud vs. reflected cloud), which absorbs the sampling density.
An object is a surface of revolution when its best rotation error is at most
--ratio times the median reflection error of the annotated planes over the dataset
(default 1.5); the CSV keeps both errors so other cut-offs can be checked.

  python detect_revolution.py --gt_path /data/Datasets/ShapeNet_Symmetry_850 \
      --out shapenet_revolution --workers 12
  -> shapenet_revolution.csv, shapenet_revolution_rev.txt, shapenet_revolution_norev.txt

GT lines other than 'plane' (e.g. rotation axes in Symmetria) are counted and
reported per object, so an explicit annotation of rotational symmetry is visible too.
"""
import argparse
import csv
import glob
import hashlib
import lzma
import os
import os.path as osp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree


def load_xz(path):
    with lzma.open(path, 'rt') as f:
        return np.loadtxt(f, usecols=(0, 1, 2), ndmin=2)


def read_gt(path):
    planes, other = [], {}
    if not osp.exists(path):
        return planes, other
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0] == 'plane':
            v = np.array(list(map(float, t[1:7])))
            n = v[:3]
            nn = np.linalg.norm(n)
            if nn > 0:
                planes.append((n / nn, v[3:6]))
        elif not t[0].lstrip('-').replace('.', '').isdigit():
            other[t[0]] = other.get(t[0], 0) + 1
    return planes, other


def rot_matrix(axis, ang):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def sym_err(x, y, tree_x, diag):
    d1 = tree_x.query(y)[0].mean()
    d2 = cKDTree(y).query(x)[0].mean()
    return 0.5 * (d1 + d2) / diag


def rot_error(x, tree, diag, axis, angles):
    return float(np.mean([sym_err(x, x @ rot_matrix(axis, a).T, tree, diag) for a in angles]))


def refine(x, tree, diag, axis, angles, steps=(8.0, 4.0, 2.0, 1.0, 0.5)):
    best = axis / np.linalg.norm(axis)
    best_e = rot_error(x, tree, diag, best, angles)
    for st in steps:
        improved = True
        while improved:
            improved = False
            u = np.cross(best, [1.0, 0.0, 0.0])
            if np.linalg.norm(u) < 1e-3:
                u = np.cross(best, [0.0, 1.0, 0.0])
            u /= np.linalg.norm(u)
            v = np.cross(best, u)
            for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                t = np.radians(st)
                c = best + np.tan(t) * (du * u + dv * v) / np.hypot(du, dv)
                c /= np.linalg.norm(c)
                e = rot_error(x, tree, diag, c, angles)
                if e < best_e - 1e-9:
                    best, best_e, improved = c, e, True
                    break
    return best, best_e


def process(args):
    xz, gt, n_search, n_eval, angles = args
    name = osp.basename(xz)[:-3]
    rel = osp.relpath(osp.dirname(xz), opt_root)
    pts = load_xz(xz)
    seed = int.from_bytes(hashlib.md5(name.encode()).digest()[:4], 'little')
    rng = np.random.default_rng(seed)
    c = pts.mean(0)
    pts = pts - c
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0))) or 1.0
    xs = pts[rng.choice(len(pts), min(n_search, len(pts)), replace=False)]
    xe = pts[rng.choice(len(pts), min(n_eval, len(pts)), replace=False)]
    ts, te = cKDTree(xs), cKDTree(xe)
    planes, other = read_gt(gt)

    # candidates: principal axes + intersections of pairs of annotated planes
    w, V = np.linalg.eigh(np.cov(xs.T))
    cands = [V[:, i] for i in range(3)]
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            a = np.cross(planes[i][0], planes[j][0])
            if np.linalg.norm(a) > 1e-3:
                cands.append(a / np.linalg.norm(a))
    best_axis, best_e = None, np.inf
    for a in cands:
        ax, e = refine(xs, ts, diag, a, angles)
        if e < best_e:
            best_axis, best_e = ax, e
    rot_e = rot_error(xe, te, diag, best_axis, angles)

    # reference: reflection error of the annotated planes (same metric)
    refl = []
    for n, p in planes:
        d = (xe - (p - c)) @ n
        refl.append(sym_err(xe, xe - 2 * d[:, None] * n[None, :], te, diag))
    ev = np.sort(w)[::-1]
    return {'object': f'{rel}/{name}' if rel != '.' else name, 'n_gt': len(planes),
            'gt_other': ';'.join(f'{k}:{v}' for k, v in sorted(other.items())),
            'rot_err': rot_e, 'refl_err_gt_mean': float(np.mean(refl)) if refl else np.nan,
            'refl_err_gt_min': float(np.min(refl)) if refl else np.nan,
            'axis': ' '.join(f'{v:.4f}' for v in best_axis),
            'pca_ratio': float(min(abs(ev[0] - ev[1]), abs(ev[1] - ev[2])) / max(ev[0], 1e-12))}


def init(root):
    global opt_root
    opt_root = root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt_path', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ratio', type=float, default=1.5)
    ap.add_argument('--angles', type=float, nargs='+', default=[23, 47, 71, 97, 131, 163])
    ap.add_argument('--n_search', type=int, default=2000)
    ap.add_argument('--n_eval', type=int, default=4000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None)
    opt = ap.parse_args()

    files = sorted(glob.glob(osp.join(opt.gt_path, '**', '*.xz'), recursive=True))
    if opt.limit:
        files = files[:opt.limit]
    angles = np.radians(opt.angles)
    jobs = [(f, f[:-3] + '-sym.txt', opt.n_search, opt.n_eval, angles) for f in files]
    print(f'{len(jobs)} objects')
    with ProcessPoolExecutor(opt.workers, initializer=init, initargs=(opt.gt_path,)) as ex:
        rows = list(ex.map(process, jobs, chunksize=4))

    ref = np.nanmedian([r['refl_err_gt_mean'] for r in rows])
    thr = opt.ratio * ref
    for r in rows:
        r['revolution'] = int(r['rot_err'] <= thr)
    keys = ['object', 'n_gt', 'gt_other', 'rot_err', 'refl_err_gt_mean', 'refl_err_gt_min',
            'pca_ratio', 'axis', 'revolution']
    with open(opt.out + '.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows({k: r[k] for k in keys} for r in rows)
    rev = [r['object'] for r in rows if r['revolution']]
    nrev = [r['object'] for r in rows if not r['revolution']]
    open(opt.out + '_rev.txt', 'w').write(''.join(o + '\n' for o in rev))
    open(opt.out + '_norev.txt', 'w').write(''.join(o + '\n' for o in nrev))

    rot = np.array([r['rot_err'] for r in rows])
    print(f'median reflection error of the annotated planes: {ref:.5f}')
    for k in (1.0, 1.25, 1.5, 2.0, 3.0):
        print(f'  rot_err <= {k:4.2f} x median refl: {int((rot <= k * ref).sum()):4d} objects')
    print(f'surfaces of revolution (ratio {opt.ratio}): {len(rev)} of {len(rows)}; '
          f'with annotated planes: {sum(r["n_gt"] for r in rows if r["revolution"])}')
    other = [r for r in rows if r['gt_other']]
    if other:
        print(f'objects with non-plane GT lines: {len(other)} (e.g. {other[0]["gt_other"]})')
    print(f'written {opt.out}.csv, {opt.out}_rev.txt, {opt.out}_norev.txt')


if __name__ == '__main__':
    main()
