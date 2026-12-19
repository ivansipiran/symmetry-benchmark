#!/usr/bin/env python3
"""
ShapeNet curation analysis (revision, point C).

For the 1,000 PRS-Net test objects:
  1. samples each OBJ, computes the reflection error of every annotated plane
     (symmetric Chamfer distance between the cloud and its reflection, as a
     fraction of the bounding-box diagonal), and aggregates it per object (max and
     mean);
  2. checks which criterion reproduces the curated 850-object subset (overlap of
     the 850 objects with the smallest error with the actual subset), including the
     criterion described by the author of the subset (err_curation: squared Chamfer
     distance between the object and its reflection, averaged over the mesh vertices
     and 10,000 sampled points, and averaged over the planes of the object);
  3. classifies each REMOVED object into the three error types of Sec. 4.1, using
     as "acceptable" error the 95th percentile of the per-plane errors of the kept
     objects (tau_ok):
       shifted     : re-fitting only the offset of every wrong plane brings its error
                     below tau_ok (correct normal, translated plane);
       misoriented : the offset alone does not fix it, but a global search over plane
                     normals finds a plane with error below tau_ok (the object is
                     symmetric, the annotated orientation is wrong);
       asymmetric  : no plane with error below tau_ok exists;
       borderline  : all annotated planes are already below tau_ok (removed only by
                     the ranking cut-off).
     The corrected planes of 'shifted' and 'misoriented' objects are written to
     --fixed_gt_dir, so that the removed objects whose annotation can be corrected
     can be evaluated (R2, point C).

  python classify_removed.py --orig_dir /data/ShapeNet1000 \
      --list /data/Datasets/ShapeNet_Symmetry_850/1000.txt \
      --curated_dir /data/Datasets/ShapeNet_Symmetry_850/todo \
      --out curation_analysis.csv --fixed_gt_dir shapenet_removed_fixed --workers 12
"""
import argparse
import csv
import glob
import os
import os.path as osp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import trimesh
from scipy.spatial import cKDTree

N_SEARCH = 2000          # points used during the searches
N_DIRS = 2000            # normals on the hemisphere for the global search


# ----------------------------------------------------------------------------- I/O
def read_planes(path, return_null=False):
    """Planes with a valid normal; planes with a zero (or non-finite) normal are
    skipped and counted as null annotations."""
    out, null = [], 0
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if t and t[0] == 'plane':
                v = np.array(list(map(float, t[1:7])))
                nrm = np.linalg.norm(v[:3])
                if not np.isfinite(nrm) or nrm < 1e-8 or not np.all(np.isfinite(v)):
                    null += 1
                    continue
                out.append((v[:3] / nrm, v[3:6]))
    return (out, null) if return_null else out


def sample_obj(path, n, seed):
    mesh = trimesh.load(path, force='mesh', process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts, float)


# ------------------------------------------------------------------------ geometry
def reflect(x, n, d):
    return x - 2.0 * (x @ n + d)[:, None] * n[None, :]


def refl_error(x, tree, n, d, diag):
    """Symmetric Chamfer (mean NN distance, both directions) / bbox diagonal."""
    r = reflect(x, n, d)
    a, _ = tree.query(r, k=1)
    b, _ = cKDTree(r).query(x, k=1)
    return 0.5 * (a.mean() + b.mean()) / diag


def chamfer_sq(x, n, d):
    """pytorch3d-style Chamfer distance between x and its reflection: mean squared
    NN distance in both directions, summed."""
    r = reflect(x, n, d)
    a, _ = cKDTree(x).query(r, k=1)
    b, _ = cKDTree(r).query(x, k=1)
    return float((a ** 2).mean() + (b ** 2).mean())


def best_offset(x, tree, n, d0, diag, span=0.3, steps=61):
    ds = d0 + np.linspace(-span, span, steps) * diag
    errs = [refl_error(x, tree, n, d, diag) for d in ds]
    i = int(np.argmin(errs))
    # local refinement around the best grid value
    step = ds[1] - ds[0]
    fine = ds[i] + np.linspace(-step, step, 21)
    ferr = [refl_error(x, tree, n, d, diag) for d in fine]
    j = int(np.argmin(ferr))
    return fine[j], ferr[j]


def fibonacci_hemisphere(k):
    i = np.arange(k) + 0.5
    z = i / k                                  # z in (0, 1]: upper hemisphere
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z ** 2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def refine_normal(x, tree, n, d, diag):
    """Local search of the normal (and offset) around (n, d): pattern search with
    angular steps of 2, 1, 0.5, 0.25 and 0.1 degrees in the tangent plane."""
    def err(n_, d_):
        return refl_error(x, tree, n_, d_, diag)
    best = err(n, d)
    for step in np.radians([2.0, 1.0, 0.5, 0.25, 0.1]):
        improved = True
        while improved:
            improved = False
            a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            a /= np.linalg.norm(a)
            b = np.cross(n, a)
            for u, v in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                m = n * np.cos(step) + np.sin(step) * (u * a + v * b) / np.hypot(u, v)
                m /= np.linalg.norm(m)
                for dd in (d, d + 0.002 * diag, d - 0.002 * diag):
                    e = err(m, dd)
                    if e < best - 1e-9:
                        best, n, d, improved = e, m, dd, True
    return n, d, best


def global_search(x, tree, diag, c):
    """Best plane over hemisphere normals through the centroid, then local
    refinement of the normal and the offset of the five best candidates."""
    dirs = fibonacci_hemisphere(N_DIRS)
    errs = np.array([refl_error(x, tree, n, -n @ c, diag) for n in dirs])
    best = []
    for i in np.argsort(errs)[:5]:
        n = dirs[i]
        d, _ = best_offset(x, tree, n, -n @ c, diag, span=0.1, steps=21)
        n, d, e = refine_normal(x, tree, n, d, diag)
        best.append((e, n, d))
    return min(best, key=lambda t: t[0])


# ------------------------------------------------------------------------ per object
_CFG = {}


def _init(cfg):
    _CFG.update(cfg)


def analyse(name):
    cfg = _CFG
    obj = osp.join(cfg['orig_dir'], name + '.obj')
    gt = osp.join(cfg['orig_dir'], name + '.txt')
    if not (osp.exists(obj) and osp.exists(gt)):
        return {'name': name, 'status': 'missing files'}
    x = sample_obj(obj, cfg['n_points'], seed=0)
    verts = np.asarray(trimesh.load(obj, force='mesh', process=False).vertices, float)
    diag = float(np.linalg.norm(x.max(0) - x.min(0)))
    tree = cKDTree(x)
    planes, n_null = read_planes(gt, return_null=True)
    errs = [refl_error(x, tree, n, -n @ p, diag) for n, p in planes]
    # criterion used to build the curated subset (as described by its author):
    # per plane, squared Chamfer distance between the object and its reflection,
    # averaged over the mesh vertices and over 10,000 sampled points; per object,
    # mean over its planes
    cd = [0.5 * (chamfer_sq(verts, n, -n @ p) + chamfer_sq(x, n, -n @ p)) for n, p in planes]
    return {'name': name, 'status': 'ok', 'n_planes': len(planes), 'n_null': n_null,
            'err_planes': errs,
            'err_max': max(errs) if errs else np.inf,
            'err_mean': float(np.mean(errs)) if errs else np.inf,
            'err_curation': float(np.mean(cd)) if cd else np.inf,
            'planes': [(n.tolist(), (-n @ p)) for n, p in planes]}


def classify(args):
    name, tau = args
    cfg = _CFG
    x = sample_obj(osp.join(cfg['orig_dir'], name + '.obj'), cfg['n_points'], seed=0)
    diag = float(np.linalg.norm(x.max(0) - x.min(0)))
    rng = np.random.default_rng(0)
    xs = x[rng.choice(len(x), min(N_SEARCH, len(x)), replace=False)]
    ts, tree = cKDTree(xs), cKDTree(x)
    c = x.mean(0)
    planes = read_planes(osp.join(cfg['orig_dir'], name + '.txt'))
    if not planes:
        return {'name': name, 'type': 'no valid plane', 'plane_kinds': [],
                'best_search_err': None, 'fixed': []}
    fixed, kinds = [], []           # fixed[i]: corrected (n, d) of plane i, or None
    for n, p in planes:
        d0 = -n @ p
        e0 = refl_error(x, tree, n, d0, diag)
        if e0 <= tau:
            kinds.append('ok'); fixed.append((n, d0)); continue
        d1, _ = best_offset(xs, ts, n, d0, diag)
        if refl_error(x, tree, n, d1, diag) <= tau:
            kinds.append('shifted'); fixed.append((n, d1)); continue
        kinds.append('wrong'); fixed.append(None)
    fixed = [f for f in fixed if f is not None]
    if all(k == 'ok' for k in kinds):
        kind_obj = 'borderline'
    elif all(k != 'wrong' for k in kinds):
        kind_obj = 'shifted'
    else:
        kind_obj = None
    best = None
    if kind_obj is None:
        _, n, d = global_search(xs, ts, diag, c)
        e_full = refl_error(x, tree, n, d, diag)
        best = (e_full, n, d)
        if e_full <= tau:
            kind_obj = 'misoriented'
            if all(min(np.linalg.norm(np.r_[n, d] - np.r_[f[0], f[1]]),
                       np.linalg.norm(np.r_[n, d] + np.r_[f[0], f[1]])) > 0.05 for f in fixed):
                fixed.append((n, d))
        else:
            kind_obj = 'asymmetric'
    return {'name': name, 'type': kind_obj, 'plane_kinds': kinds,
            'best_search_err': None if best is None else best[0],
            'fixed': [(np.asarray(n).tolist(), float(d)) for n, d in fixed]
            if kind_obj in ('shifted', 'misoriented') else []}


def write_planes(path, planes):
    os.makedirs(osp.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as fh:
        fh.write(f'{len(planes)}\n')
        for n, d in planes:
            n = np.asarray(n)
            q = -n * d
            fh.write(f'plane {n[0]:.8f} {n[1]:.8f} {n[2]:.8f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f}\n')


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--orig_dir', required=True, help='<name>.obj and <name>.txt of the 1000 objects')
    ap.add_argument('--list', required=True, help='1000.txt')
    ap.add_argument('--curated_dir', required=True, help='folder with the 850 curated <name>.xz')
    ap.add_argument('--n_points', type=int, default=10000)
    ap.add_argument('--percentile', type=float, default=95.0)
    ap.add_argument('--out', default='curation_analysis.csv')
    ap.add_argument('--fixed_gt_dir', default=None)
    ap.add_argument('--workers', type=int, default=1)
    opt = ap.parse_args()

    names = [l.split()[0] for l in open(opt.list) if l.strip()]
    kept = {osp.splitext(osp.basename(f))[0] for f in glob.glob(osp.join(opt.curated_dir, '*.xz'))}
    cfg = {'orig_dir': opt.orig_dir, 'n_points': opt.n_points}
    with ProcessPoolExecutor(opt.workers, initializer=_init, initargs=(cfg,)) as ex:
        res = list(ex.map(analyse, names, chunksize=8))
    ok = [r for r in res if r['status'] == 'ok']
    print(f'{len(names)} objects listed, {len(ok)} analysed, {len(kept)} curated '
          f'({len(set(names) & kept)} of them in the list)')
    nn = [r for r in ok if r['n_null'] > 0]
    print(f'  {len(nn)} objects have null planes (zero normal), '
          f'{sum(r["n_planes"] == 0 for r in ok)} have no valid plane; '
          f'kept among them: {sum(r["name"] in kept for r in nn)}')

    # which aggregation reproduces the curated subset?
    for agg in ('err_curation', 'err_max', 'err_mean'):
        order = sorted(ok, key=lambda r: r[agg])
        top = {r['name'] for r in order[:len(kept)]}
        print(f'  top-{len(kept)} by {agg}: {len(top & kept)} objects in common with the curated subset')

    kept_err = np.concatenate([r['err_planes'] for r in ok if r['name'] in kept and r['err_planes']])
    tau = float(np.percentile(kept_err, opt.percentile))
    print(f'tau_ok = {opt.percentile:.0f}th percentile of the per-plane errors of kept objects = {tau:.5f}')

    removed = [r['name'] for r in ok if r['name'] not in kept]
    with ProcessPoolExecutor(opt.workers, initializer=_init, initargs=(cfg,)) as ex:
        cls = list(ex.map(classify, [(n, tau) for n in removed], chunksize=2))
    cls_by = {c['name']: c for c in cls}

    counts = {}
    for c in cls:
        counts[c['type']] = counts.get(c['type'], 0) + 1
    print(f'{len(removed)} removed objects:', ', '.join(f'{k}: {v}' for k, v in sorted(counts.items())))

    with open(opt.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['name', 'kept', 'n_planes', 'n_null', 'err_curation', 'err_max', 'err_mean', 'err_planes',
                    'type', 'plane_kinds', 'best_search_err'])
        for r in ok:
            c = cls_by.get(r['name'], {})
            w.writerow([r['name'], int(r['name'] in kept), r['n_planes'], r['n_null'],
                        f"{r['err_curation']:.8f}", f"{r['err_max']:.6f}", f"{r['err_mean']:.6f}",
                        ' '.join(f'{e:.6f}' for e in r['err_planes']),
                        c.get('type', ''), ' '.join(c.get('plane_kinds', [])),
                        '' if c.get('best_search_err') is None else f"{c['best_search_err']:.6f}"])
    print('saved', opt.out)

    if opt.fixed_gt_dir:
        n_fix = 0
        for c in cls:
            if c['fixed']:
                write_planes(osp.join(opt.fixed_gt_dir, 'todo', c['name'] + '-sym.txt'), c['fixed'])
                n_fix += 1
        print(f'corrected annotations written for {n_fix} objects in {opt.fixed_gt_dir}/todo')


if __name__ == '__main__':
    main()
