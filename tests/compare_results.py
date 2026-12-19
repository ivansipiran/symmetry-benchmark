#!/usr/bin/env python3
"""
Compares the outputs of the experiments (results/) with the reference values of the paper
(results_paper/, written by release/collect_from_atocha.sh).

  python tests/compare_results.py [--results results] [--reference results_paper] [--tol 0.005]

For every JSON present in both folders, every method and every metric, prints the
differences larger than --tol (absolute; SDE relative), and a final OK / DIFFERENT line.
From the released predictions all numbers must coincide; after --rerun, Heat-Diffusion
on Symmetria may differ by up to ~0.01 (see methods/README.md).
"""
import argparse
import glob
import json
import math
import os

KEYS = ['F_std', 'F_strict', 'AUC_F_combined', 'SDE', 'MAP', 'PHC', 'AM', 'CR']


def flat(d, prefix=''):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, f'{prefix}{k}.')
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield f'{prefix}{k}', float(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--reference', default='results_paper')
    ap.add_argument('--tol', type=float, default=0.005)
    opt = ap.parse_args()
    ref_files = {os.path.basename(f): f for f in glob.glob(os.path.join(opt.reference, '*.json'))}
    ours = {os.path.basename(f): f for f in glob.glob(os.path.join(opt.results, '**', '*.json'), recursive=True)}
    n_cmp, n_bad = 0, 0
    for name in sorted(set(ref_files) & set(ours)):
        a = json.load(open(ours[name]))['methods']
        b = json.load(open(ref_files[name]))['methods']
        bad = []
        if not set(a) & set(b):
            print(f'{name:32s} no common method names: results {sorted(a)} vs paper {sorted(b)}')
            continue
        for m in sorted(set(a) & set(b)):
            va, vb = dict(flat(a[m])), dict(flat(b[m]))
            for k in KEYS:
                if k in va and k in vb and not (math.isnan(va[k]) and math.isnan(vb[k])):
                    n_cmp += 1
                    diff = abs(va[k] - vb[k]) / (max(abs(vb[k]), 1e-9) if k == 'SDE' else 1)
                    if diff > opt.tol:
                        bad.append(f'    {m:22s} {k:15s} {va[k]:.4f} vs paper {vb[k]:.4f}')
        n_bad += len(bad)
        print(f'{name:32s} ' + ('OK' if not bad else f'{len(bad)} differences'))
        print('\n'.join(bad)) if bad else None
    missing = sorted(set(ref_files) - set(ours))
    if missing:
        print('not produced yet:', ', '.join(missing))
    print(f'\n{n_cmp} values compared, {n_bad} differ by more than {opt.tol}: ' + ('OK' if n_bad == 0 else 'DIFFERENT'))


if __name__ == '__main__':
    main()
