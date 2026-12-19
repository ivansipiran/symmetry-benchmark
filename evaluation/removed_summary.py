#!/usr/bin/env python3
"""
Revision R2, point C: curated 850 vs. removed ShapeNet objects.

Reads the per-object files written by eval_unified.py (<out>_objects.csv) and reports,
for every method, the pooled F@std / F@strict on the curated set and on the removed
set (all, and the subsets given with --subset NAME=FILE), with 95% bootstrap CIs over
objects, the change (removed - curated) with its CI, the rank of the method in each
set, and the stability of the ranking: Kendall's tau between the two rankings and,
over paired bootstrap resamples of the removed objects, how often each method is
ranked first.

  python removed_summary.py \
      --kept final_shapenet_objects.csv --kept sn850_e3sym_xz_objects.csv \
      --use "E3Sym=E3Sym-xz" \
      --removed removed_all_objects.csv \
      --subset borderline=removed_borderline.txt --subset corrected=removed_corrected.txt \
      --out removed_summary

--use NEW=OLD takes the column OLD of the kept files under the name NEW (here the
E3Sym run on the .xz clouds, same runner as on the removed objects).
Writes <out>.md (tables for the letter) and <out>.tex (table for the paper).
"""
import argparse
import csv
import os.path as osp
from itertools import combinations

import numpy as np

T_STD = [0.05, 0.10, 0.15, 0.20]
T_STRICT = [0.02, 0.04, 0.06, 0.08, 0.10]
T_SET = sorted(set(T_STD + T_STRICT))


def load(paths):
    """object -> {'k': n_gt, method: (m, tp[T_SET])}; merges several files by object."""
    data = {}
    for p in paths:
        with open(p) as fh:
            rd = csv.reader(fh)
            hdr = next(rd)
            meths = [h.split(':')[0] for h in hdr if h.endswith(':n_pred')]
            for row in rd:
                r = dict(zip(hdr, row))
                o = data.setdefault(osp.basename(r['object']), {'k': int(r['n_gt'])})
                for m in meths:
                    o[m] = (int(r[f'{m}:n_pred']),
                            np.array([int(float(r[f'{m}:tp@{t}'])) for t in T_SET]))
    return data


def arrays(data, names, methods):
    k = np.array([data[n]['k'] for n in names])
    M = {m: np.array([data[n][m][0] for n in names]) for m in methods}
    TP = {m: np.stack([data[n][m][1] for n in names]) for m in methods}
    return k, M, TP


def fscore(tp, m, k, ts):
    idx = [T_SET.index(t) for t in ts]
    tp = tp[idx].astype(float)
    p = np.where(m > 0, tp / max(m, 1), 0.0)
    r = np.where(k > 0, tp / max(k, 1), 0.0)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    return float(f.mean())


def scores(k, M, TP, idx, ts):
    return {m: fscore(TP[m][idx].sum(0), M[m][idx].sum(), k[idx].sum(), ts) for m in M}


def ranks(sc):
    order = sorted(sc, key=lambda m: -sc[m])
    return {m: i + 1 for i, m in enumerate(order)}


def kendall(r1, r2):
    ms = list(r1)
    c = d = 0
    for a, b in combinations(ms, 2):
        s = np.sign(r1[a] - r1[b]) * np.sign(r2[a] - r2[b])
        c += s > 0
        d += s < 0
    return (c - d) / max(c + d, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kept', action='append', required=True)
    ap.add_argument('--removed', required=True)
    ap.add_argument('--subset', action='append', default=[], help='NAME=FILE')
    ap.add_argument('--use', action='append', default=[], help='NEW=OLD column of the kept files')
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='removed_summary')
    ap.add_argument('--names', default='Curated,Removed', help='labels of the two sets')
    opt = ap.parse_args()

    N1, N2 = opt.names.split(',')
    kept, rem = load(opt.kept), load([opt.removed])
    for u in opt.use:
        new, old = u.split('=')
        for o in kept.values():
            if old in o:
                o[new] = o[old]
    methods = [m for m in next(iter(rem.values())) if m != 'k']
    missing = [m for m in methods if m not in next(iter(kept.values()))]
    if missing:
        raise SystemExit(f'methods missing in the kept files: {missing} (use --use)')

    kn, rn = sorted(kept), sorted(rem)
    kK, kM, kT = arrays(kept, kn, methods)
    rK, rM, rT = arrays(rem, rn, methods)
    subsets = {}
    for s in opt.subset:
        name, f = s.split('=')
        ids = {osp.basename(l.strip()) for l in open(f) if l.strip()}
        subsets[name] = np.array([i for i, n in enumerate(rn) if n in ids])

    rng = np.random.default_rng(opt.seed)
    all_k, all_r = np.arange(len(kn)), np.arange(len(rn))
    res = {}
    for ts_name, ts in (('F_std', T_STD), ('F_strict', T_STRICT)):
        sk, sr = scores(kK, kM, kT, all_k, ts), scores(rK, rM, rT, all_r, ts)
        bk = {m: [] for m in methods}
        br = {m: [] for m in methods}
        first = {m: 0 for m in methods}
        taus = []
        rk = ranks(sk)
        for _ in range(opt.B):
            ik = rng.integers(0, len(kn), len(kn))
            ir = rng.integers(0, len(rn), len(rn))
            a, b = scores(kK, kM, kT, ik, ts), scores(rK, rM, rT, ir, ts)
            for m in methods:
                bk[m].append(a[m])
                br[m].append(b[m])
            rb = ranks(b)
            first[min(rb, key=rb.get)] += 1
            taus.append(kendall(rk, rb))
        ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
        res[ts_name] = {
            'kept': sk, 'removed': sr, 'rank_kept': rk, 'rank_removed': ranks(sr),
            'ci_kept': {m: ci(bk[m]) for m in methods},
            'ci_removed': {m: ci(br[m]) for m in methods},
            'delta': {m: sr[m] - sk[m] for m in methods},
            'ci_delta': {m: ci(np.array(br[m]) - np.array(bk[m])) for m in methods},
            'first': {m: first[m] / opt.B for m in methods},
            'tau': kendall(rk, ranks(sr)), 'tau_ci': ci(taus),
            'subsets': {n: scores(rK, rM, rT, idx, ts) for n, idx in subsets.items()},
        }

    # ------------------------------------------------------------- markdown
    L = [f'# {N1} ({len(kn)}) vs. {N2} ({len(rn)})\n']
    for ts_name in ('F_std', 'F_strict'):
        R = res[ts_name]
        L.append(f'## {ts_name}\n')
        hdr = f'| Method | {N1} | {N2} | Δ | Rank | P(first in {N2}) |'
        hdr += ''.join(f' {n} ({len(subsets[n])}) |' for n in subsets)
        L.append(hdr)
        L.append('|' + '---|' * (6 + len(subsets)))
        for m in sorted(methods, key=lambda m: R['rank_kept'][m]):
            ck, cr, cd = R['ci_kept'][m], R['ci_removed'][m], R['ci_delta'][m]
            row = (f"| {m} | {R['kept'][m]:.3f} [{ck[0]:.3f}, {ck[1]:.3f}] "
                   f"| {R['removed'][m]:.3f} [{cr[0]:.3f}, {cr[1]:.3f}] "
                   f"| {R['delta'][m]:+.3f} [{cd[0]:+.3f}, {cd[1]:+.3f}] "
                   f"| {R['rank_kept'][m]} → {R['rank_removed'][m]} | {R['first'][m]:.2f} |")
            row += ''.join(f" {R['subsets'][n][m]:.3f} |" for n in subsets)
            L.append(row)
        L.append(f"\nKendall's tau ({N1} vs. {N2} ranking): {R['tau']:.2f} "
                 f"(bootstrap 95% interval [{R['tau_ci'][0]:.2f}, {R['tau_ci'][1]:.2f}])\n")
    md = '\n'.join(L)
    open(opt.out + '.md', 'w').write(md + '\n')
    print(md)

    # ---------------------------------------------------------------- LaTeX
    S, T = res['F_std'], res['F_strict']
    cols = ['kept_std', 'kept_str', 'rem_std', 'rem_str'] + [f'sub_{n}' for n in subsets]
    vals = {m: [S['kept'][m], T['kept'][m], S['removed'][m], T['removed'][m]]
            + [S['subsets'][n][m] for n in subsets] for m in methods}
    best = [max(vals[m][j] for m in methods) for j in range(len(cols))]
    fmt = lambda v, b: (r'\textbf{%.3f}' % v) if abs(v - b) < 5e-4 else '%.3f' % v
    tex = [r'\begin{table}[t]', r'\centering',
           r'\caption{F-scores on the curated ShapeNet subset (%d objects) and on the %d removed '
           r'objects with usable annotation (%s). Same detectors, parameters, confidence '
           r'thresholds, and evaluation protocol in both sets.}' % (
               len(kn), len(rn), ', '.join(f'{n}: {len(subsets[n])}' for n in subsets)),
           r'\label{Tab:RemovedShapeNet}',
           r'\begin{tabular}{l' + 'c' * len(cols) + '}', r'\toprule',
           r' & \multicolumn{2}{c}{' + N1 + r'} & \multicolumn{2}{c}{' + N2 + r'}'
           + ''.join(r' & %s' % n.capitalize() for n in subsets) + r' \\',
           r'Method & F@std & F@strict & F@std & F@strict' + ' & F@std' * len(subsets) + r' \\',
           r'\midrule']
    for m in sorted(methods, key=lambda m: S['rank_kept'][m]):
        tex.append(m + ' & ' + ' & '.join(fmt(v, b) for v, b in zip(vals[m], best)) + r' \\')
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    open(opt.out + '.tex', 'w').write('\n'.join(tex) + '\n')
    print(f'\nwritten {opt.out}.md and {opt.out}.tex')


if __name__ == '__main__':
    main()
