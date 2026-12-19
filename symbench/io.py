"""
File formats of the benchmark.

Point clouds
  <name>.xz      lzma-compressed text, "x y z" per line (other columns ignored)
  also .ply/.obj/.off (needs trimesh), .npy, .txt/.xyz

Symmetries (ground truth <name>-sym.txt and predictions <name>.sym / <name>_res.txt)
  optional first line with the number of entries, then one entry per line:
    plane nx ny nz px py pz [confidence]     plane with normal n through point p
    axis  ux uy uz cx cy cz angle            rotation axis (Symmetria ground truth)
"""
import lzma
import os

import numpy as np


def read_cloud(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.xz':
        with lzma.open(path, 'rt') as fh:
            return np.loadtxt(fh, usecols=(0, 1, 2), ndmin=2)
    if ext == '.npy':
        return np.load(path)[:, :3]
    if ext in ('.txt', '.xyz', '.pts'):
        return np.loadtxt(path, usecols=(0, 1, 2), ndmin=2)
    if ext in ('.ply', '.obj', '.off', '.stl'):
        import trimesh
        m = trimesh.load(path, force='mesh', process=False)
        if hasattr(m, 'faces') and len(getattr(m, 'faces', [])):
            pts, _ = trimesh.sample.sample_surface(m, 10000, seed=0)
            return np.asarray(pts)
        return np.asarray(m.vertices)
    raise ValueError(f'unknown point-cloud format: {path}')


def read_symmetries(path):
    """-> dict(planes=[(n, p, conf)], axes=[(u, c, angle)]); None if the file is missing."""
    if path is None or not os.path.exists(path):
        return None
    planes, axes = [], []
    with open(path) as fh:
        rows = [l.split() for l in fh if l.strip()]
    if rows and len(rows[0]) == 1:          # count header
        rows = rows[1:1 + int(float(rows[0][0]))]
    for t in rows:
        v = [float(x) for x in t[1:]]
        if t[0] == 'plane':
            planes.append((np.array(v[:3]), np.array(v[3:6]), v[6] if len(v) > 6 else 1.0))
        elif t[0] == 'axis':
            axes.append((np.array(v[:3]), np.array(v[3:6]), v[6] if len(v) > 6 else 0.0))
    return {'planes': planes, 'axes': axes}


def write_symmetries(path, planes, axes=(), header=True):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fh:
        if header:
            fh.write(f'{len(planes) + len(axes)}\n')
        for n, p, *c in planes:
            fh.write('plane ' + ' '.join(f'{x:.6f}' for x in (*n, *p)) +
                     (f' {c[0]:.6f}' if c else '') + '\n')
        for u, c, a in axes:
            fh.write('axis ' + ' '.join(f'{x:.6f}' for x in (*u, *c, a)) + '\n')


def find_prediction(pred, rel):
    """Prediction file of object `rel` ("class/name") under a result folder or file."""
    if os.path.isfile(pred):
        return pred
    cls, name = os.path.split(rel)
    for cand in (os.path.join(pred, cls, name + '.sym'), os.path.join(pred, cls, name + '_res.txt'),
                 os.path.join(pred, name + '.sym'), os.path.join(pred, name + '_res.txt')):
        if os.path.exists(cand):
            return cand
    return None
