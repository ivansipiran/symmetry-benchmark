#!/usr/bin/env python3
"""
Compare two folders of plane predictions object by object (reproducibility check).

For every prediction file in --new (searched recursively, by object name), finds the
file with the same object name in --ref and reports:
  * number of planes in each file,
  * for each plane of the reference, the best matching plane of the new run
    (angle between normals, up to sign, in degrees; offset difference |d - d'|),
  * whether the two files agree (same count, all angles < --ang, all offsets < --off).

Accepted plane lines:  plane nx ny nz px py pz [conf]   (point on the plane)
                       plane nx ny nz d [conf]          (offset)
An optional first line with the plane count is ignored.

  python compare_sym_outputs.py --ref output_shapenet_martinet --new /tmp/repro10_out/martinet
"""
import argparse
import os
import os.path as osp
import re

import numpy as np

SUFFIX = re.compile(r'(_res\.txt|-sym\.txt|\.sym|\.txt)$')


def obj_name(fname):
    return SUFFIX.sub('', fname)


def index(folder):
    out = {}
    for root, _, files in os.walk(folder):
        for f in files:
            if f.endswith(('.sym', '.txt')):
                out.setdefault(obj_name(f), osp.join(root, f))
    return out


def read_planes(path, min_conf=None):
    planes = []
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if not t or t[0] != 'plane':
                continue
            v = np.array(list(map(float, t[1:])))
            if min_conf is not None and len(v) in (5, 7) and v[-1] < min_conf:
                continue
            n = v[:3]
            nn = np.linalg.norm(n)
            if nn == 0:
                continue
            if len(v) >= 6:
                d = -float(n @ v[3:6])
            else:
                d = float(v[3])
            planes.append((n / nn, d / nn))
    return planes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--ang', type=float, default=1.0, help='degrees')
    ap.add_argument('--off', type=float, default=1e-3)
    ap.add_argument('--min_conf', type=float, default=None,
                    help='keep only planes with confidence >= min_conf (last column)')
    opt = ap.parse_args()

    ref, new = index(opt.ref), index(opt.new)
    n_same = n_tot = 0
    for name in sorted(new):
        if name not in ref:
            print(f'{name}: not in reference')
            continue
        a, b = read_planes(ref[name], opt.min_conf), read_planes(new[name], opt.min_conf)
        angs, offs = [], []
        for n1, d1 in a:
            if not b:
                break
            c = [abs(float(n1 @ n2)) for n2, _ in b]
            j = int(np.argmax(c))
            n2, d2 = b[j]
            s = np.sign(float(n1 @ n2)) or 1.0
            angs.append(np.degrees(np.arccos(min(1.0, c[j]))))
            offs.append(abs(d1 - s * d2))
        same = (len(a) == len(b) and all(x < opt.ang for x in angs)
                and all(x < opt.off for x in offs))
        n_tot += 1
        n_same += same
        print(f'{name}: planes ref {len(a)} / new {len(b)}; '
              f'max angle {max(angs, default=0):.3f} deg; max |dd| {max(offs, default=0):.2e}; '
              f'{"SAME" if same else "DIFFERENT"}')
    print(f'>>> {n_same}/{n_tot} objects reproduced')


if __name__ == '__main__':
    main()
