#!/usr/bin/env python3
"""
Cross-validated selection of confidence thresholds (revision, point B).

Reads the per-object file written by eval_unified.py for a confidence sweep
(methods named NAME@CONF, e.g. HD@0.95, ZS@0.94) and estimates the F-scores a
method obtains when its threshold is chosen WITHOUT looking at the objects on
which it is evaluated:

  repeated K-fold cross-validation over objects
    for each fold: pick the threshold that maximizes the criterion (F@standard
    by default) on the other K-1 folds, and accumulate the TP/FP/FN of the
    held-out fold at that threshold; the F-scores are computed from the
    accumulated counts (every object is scored with a threshold selected
    without it). Repeated R times with different random splits.

It also reports, for reference, the threshold that is optimal on the whole set
(oracle, i.e. selected on the test set) and the F-scores at any fixed threshold
given with --fixed (e.g. the one used in the submitted paper, or one selected
on an independent validation split).

Usage
  python cv_thresholds.py sn_conf_sweep_objects.csv --fixed HD=0.975 --fixed ZS=0.94
  python cv_thresholds.py sym_conf_sweep_objects.csv --fixed HD=0.70 --fixed ZS=0.90
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

T_STD = [0.05, 0.10, 0.15, 0.20]
T_STRICT = [0.02, 0.04, 0.06, 0.08, 0.10]


def load(path):
    with open(path) as fh:
        rows = list(csv.reader(fh))
    hdr, data = rows[0], rows[1:]
    n_gt = np.array([int(r[1]) for r in data])
    groups = defaultdict(dict)          # base -> conf -> {'m': (N,), 'tp': {tau: (N,)}}
    for j, h in enumerate(hdr):
        if ':' not in h or '@' not in h.split(':')[0]:
            continue
        meth, field = h.split(':', 1)
        base, conf = meth.split('@', 1)
        conf = float(conf)
        d = groups[base].setdefault(conf, {'tp': {}})
        col = np.array([float(r[j]) if r[j] != '' else np.nan for r in data])
        if field == 'n_pred':
            d['m'] = col.astype(int)
        elif field.startswith('tp@'):
            d['tp'][float(field[3:])] = col.astype(int)
    return n_gt, groups


def f_from_counts(tp, m, k):
    p = tp / m if m > 0 else 0.0
    r = tp / k if k > 0 else 0.0
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def f_set(d, idx, n_gt, taus):
    m, k = d['m'][idx].sum(), n_gt[idx].sum()
    return float(np.mean([f_from_counts(d['tp'][t][idx].sum(), m, k) for t in taus]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('objects_csv')
    ap.add_argument('--criterion', choices=['std', 'strict', 'mean'], default='std',
                    help='F-score maximized when selecting the threshold')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fixed', action='append', default=[], help='NAME=CONF')
    ap.add_argument('--out', default=None, help='optional JSON output')
    opt = ap.parse_args()

    n_gt, groups = load(opt.objects_csv)
    N = len(n_gt)
    fixed = {}
    for s in opt.fixed:
        k, _, v = s.partition('=')
        fixed[k] = float(v)

    def crit(d, idx):
        if opt.criterion == 'std':
            return f_set(d, idx, n_gt, T_STD)
        if opt.criterion == 'strict':
            return f_set(d, idx, n_gt, T_STRICT)
        return 0.5 * (f_set(d, idx, n_gt, T_STD) + f_set(d, idx, n_gt, T_STRICT))

    rng = np.random.default_rng(opt.seed)
    allidx = np.arange(N)
    report = {}
    for base, confs in groups.items():
        cs = sorted(confs)
        res = {'grid': cs}
        # oracle: best threshold on the whole set
        scores = [crit(confs[c], allidx) for c in cs]
        c_or = cs[int(np.argmax(scores))]
        res['oracle'] = {'conf': c_or, 'F_std': f_set(confs[c_or], allidx, n_gt, T_STD),
                         'F_strict': f_set(confs[c_or], allidx, n_gt, T_STRICT)}
        # repeated K-fold CV
        f_std, f_str, chosen = [], [], []
        for _ in range(opt.repeats):
            perm = rng.permutation(N)
            folds = np.array_split(perm, opt.folds)
            acc = {t: 0 for t in set(T_STD + T_STRICT)}
            m_acc, k_acc = 0, 0
            for i, test in enumerate(folds):
                train = np.concatenate([f for j, f in enumerate(folds) if j != i])
                c = cs[int(np.argmax([crit(confs[c], train) for c in cs]))]
                chosen.append(c)
                d = confs[c]
                for t in acc:
                    acc[t] += d['tp'][t][test].sum()
                m_acc += d['m'][test].sum()
                k_acc += n_gt[test].sum()
            f_std.append(np.mean([f_from_counts(acc[t], m_acc, k_acc) for t in T_STD]))
            f_str.append(np.mean([f_from_counts(acc[t], m_acc, k_acc) for t in T_STRICT]))
        vals, cnt = np.unique(chosen, return_counts=True)
        res['cv'] = {'F_std_mean': float(np.mean(f_std)), 'F_std_sd': float(np.std(f_std)),
                     'F_strict_mean': float(np.mean(f_str)), 'F_strict_sd': float(np.std(f_str)),
                     'chosen': {float(v): int(c) for v, c in zip(vals, cnt)}}
        if base in fixed:
            c = fixed[base]
            if c not in confs:
                print(f'[warn] {base}: fixed threshold {c} not in the sweep {cs}')
            else:
                res['fixed'] = {'conf': c, 'F_std': f_set(confs[c], allidx, n_gt, T_STD),
                                'F_strict': f_set(confs[c], allidx, n_gt, T_STRICT)}
        report[base] = res

    print(f'{N} objects, criterion = F@{opt.criterion}, {opt.repeats} x {opt.folds}-fold CV\n')
    for base, r in report.items():
        print(f'== {base}   grid: {r["grid"]}')
        o = r['oracle']
        print(f'   oracle (selected on this set) conf={o["conf"]:<6}  '
              f'F_std={o["F_std"]:.3f}  F_strict={o["F_strict"]:.3f}')
        if 'fixed' in r:
            f = r['fixed']
            print(f'   fixed                         conf={f["conf"]:<6}  '
                  f'F_std={f["F_std"]:.3f}  F_strict={f["F_strict"]:.3f}')
        c = r['cv']
        print(f'   cross-validated                             '
              f'F_std={c["F_std_mean"]:.3f}±{c["F_std_sd"]:.3f}  '
              f'F_strict={c["F_strict_mean"]:.3f}±{c["F_strict_sd"]:.3f}')
        print(f'   thresholds chosen in the folds: {c["chosen"]}\n')
    if opt.out:
        with open(opt.out, 'w') as fh:
            json.dump(report, fh, indent=2)


if __name__ == '__main__':
    main()
