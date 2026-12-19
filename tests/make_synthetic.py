#!/usr/bin/env python3
"""
Tiny synthetic benchmark in the layout of the real data, for testing the pipeline
without downloading anything:  <out>/<class>/<name>.xz + <name>-sym.txt

Shapes with known reflective symmetries, each under a random rigid motion:
  box     cuboid with three different side lengths (3 planes)
  chair   seat + back + four legs (1 plane)
  vase    surface of revolution; annotated with 2 planes and its axis
"""
import argparse
import lzma
import os

import numpy as np


def box_surface(rng, n, size, center=(0, 0, 0)):
    s = np.asarray(size, float); a = 2 * (s[1] * s[2] + s[0] * s[2] + s[0] * s[1])
    pts = []
    for ax in range(3):
        k = int(n * 2 * np.prod(np.delete(s, ax)) / a / 2) + 1
        for sign in (-1, 1):
            p = (rng.random((k, 3)) - 0.5) * s
            p[:, ax] = sign * s[ax] / 2
            pts.append(p)
    return np.vstack(pts) + center


def make(kind, rng, n=4000):
    if kind == 'box':
        P = box_surface(rng, n, (1.0, 0.6, 0.35))
        planes = [(e, np.zeros(3)) for e in np.eye(3)]
        axes = []
    elif kind == 'chair':
        parts = [((0.8, 0.08, 0.8), (0, 0, 0)), ((0.8, 0.9, 0.08), (0, 0.45, -0.36))]
        parts += [((0.08, 0.6, 0.08), (x, -0.32, z)) for x in (-0.34, 0.34) for z in (-0.34, 0.34)]
        w = np.array([np.prod(s) ** (2 / 3) for s, _ in parts])
        P = np.vstack([box_surface(rng, int(n * wi / w.sum()), s, c) for (s, c), wi in zip(parts, w)])
        planes = [(np.array([1.0, 0, 0]), np.zeros(3))]
        axes = []
    elif kind == 'vase':
        t = rng.random(n) * 2 * np.pi; h = rng.random(n)
        r = 0.25 + 0.15 * np.sin(np.pi * h * 1.6) + 0.05
        P = np.c_[r * np.cos(t), h - 0.5, r * np.sin(t)]
        planes = [(np.array([1.0, 0, 0]), np.zeros(3)), (np.array([0, 0, 1.0]), np.zeros(3))]
        axes = [(np.array([0, 1.0, 0]), np.zeros(3), 0.0)]
    else:
        raise ValueError(kind)
    # random rigid motion
    q = rng.normal(size=4); q /= np.linalg.norm(q); w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    t = rng.normal(scale=0.05, size=3)
    P = P @ R.T + t + rng.normal(scale=0.002, size=P.shape)
    planes = [(R @ nn, R @ p + t) for nn, p in planes]
    axes = [(R @ u, R @ c + t, a) for u, c, a in axes]
    return P, planes, axes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--per_class', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    opt = ap.parse_args()
    rng = np.random.default_rng(opt.seed)
    for kind in ('box', 'chair', 'vase'):
        os.makedirs(os.path.join(opt.out, kind), exist_ok=True)
        for i in range(opt.per_class):
            P, planes, axes = make(kind, rng)
            base = os.path.join(opt.out, kind, f'{kind}_{i:02d}')
            with lzma.open(base + '.xz', 'wt') as fh:
                np.savetxt(fh, P, fmt='%.6f')
            with open(base + '-sym.txt', 'w') as fh:
                fh.write(f'{len(planes) + len(axes)}\n')
                for nn, p in planes:
                    fh.write('plane ' + ' '.join(f'{v:.6f}' for v in (*nn, *p)) + '\n')
                for u, c, a in axes:
                    fh.write('axis ' + ' '.join(f'{v:.6f}' for v in (*u, *c, a)) + '\n')
    print('synthetic benchmark in', opt.out)


if __name__ == '__main__':
    main()
