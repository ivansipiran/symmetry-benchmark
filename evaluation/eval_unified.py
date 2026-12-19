#!/usr/bin/env python3
"""
Unified evaluation of reflective-symmetry detection (revision, point A).

One script, one protocol, for every number of the F-score/SDE family in the
result tables and for the curves of the threshold-agnostic figures:

  main protocol (the one described in Sec. 4.2)
    * predicted and GT normals normalized to unit length;
    * confidence filter (per method; default: keep everything);
    * near-duplicate merging of predictions with e < --merge (default 0.05),
      in file order, used for BOTH the F-score and the SDE;
    * one-to-one matching of maximum cardinality (Hungarian), ties broken by
      the smallest plane distance;
    * counts pooled over the dataset;
    * F@standard, F@strict, AUC_F, AUC_R, AUC_F(angle), AUC_F(offset), SDE.

  diagnosis of the old numbers (--legacy)
    F@standard / F@strict recomputed under the four combinations
    {greedy, optimal} x {raw normals, normalized normals}; "greedy + raw" is
    exactly evaluationFixed_F1.py. The SDE is also recomputed with the old
    merging tolerance (e < 0.2). This isolates what each change does to each
    entry of the tables.

Input formats (same as the previous scripts):
  objects : <gt_path>/<sub>/<name>.xz          (text "x y z" per line, lzma)
  GT      : <gt_path>/<sub>/<name>-sym.txt     ("plane nx ny nz px py pz")
  pred    : <sym_path>/<sub>/<name><prefix>    ("plane nx ny nz px py pz [conf]")
            or, for flat result folders, <sym_path>/<name><prefix>
            (e.g. E3Sym on ShapeNet: --method E3Sym=<dir>,prefix=_res.txt)

Examples
  python eval_unified.py --gt_path /data/Datasets/ShapeNetCurated \
      --method Moments=res/martinet --method Heat-Diffusion=res/diffusion,conf=0.975 \
      --method GISIF=res/gisif --method 3DSymm=res/threedsymm \
      --method E3Sym=res/e3sym --method Zero-shot=res/zeroshot,conf=0.94 \
      --legacy --workers 12 --out results_shapenet

  # same run without any confidence filter (common unfiltered comparison)
  python eval_unified.py ... --ignore_conf --out results_shapenet_nofilter

  # restrict to a list of objects ("class/name" or "name" per line)
  python eval_unified.py ... --subset curated_850.txt

Outputs (prefix --out)
  <out>.json         summary per method (all metrics, counts, settings)
  <out>.npz          curves, compatible with plot_curves.py
  <out>_table.tex    LaTeX rows: F@std & F@strict & AUC_F & SDE(x1e-4)
  <out>_legacy.csv   (with --legacy) old vs new protocol, per method
  <out>_objects.csv  per-object counts (for subset analyses: C, H)
"""
import argparse
import csv
import glob
import json
import lzma
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

T_STD = [0.05, 0.10, 0.15, 0.20]
T_STRICT = [0.02, 0.04, 0.06, 0.08, 0.10]
T_SET = sorted(set(T_STD + T_STRICT))          # exact values, no float grid
BIG = 1e6
LEGACY_SDE_MERGE = 0.2


# ============================================================== parsing / I/O
def parse_method(spec, default_prefix):
    """'NAME=PATH[,conf=C][,prefix=P]' -> dict."""
    head, *opts = spec.split(',')
    if '=' not in head:
        raise ValueError(f'--method must be NAME=PATH, got: {spec}')
    name, path = head.split('=', 1)
    m = {'name': name, 'path': path, 'prefix': default_prefix, 'conf': None}
    for o in opts:
        key, _, val = o.partition('=')
        key = key.strip()
        if key == 'conf':
            m['conf'] = float(val)
        elif key == 'prefix':
            m['prefix'] = val
        else:
            raise ValueError(f'unknown option "{key}" in --method {spec}')
    return m


def list_objects(gt_path, subset_file):
    """Objects are the *.xz under gt_path; the GT file sits next to each .xz.
    'rel' is the sub-folder of the object relative to gt_path (e.g. 'todo' or a
    Symmetria class); predictions are looked up at <sym_path>/<rel>/<name><prefix>,
    falling back to <sym_path>/<name><prefix> for flat result folders."""
    files = sorted(glob.glob(os.path.join(gt_path, '**', '*.xz'), recursive=True))
    objs = []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        rel = os.path.relpath(os.path.dirname(f), gt_path)
        rel = '' if rel == '.' else rel
        objs.append({'cls': rel, 'name': name, 'xz': f,
                     'gt': os.path.join(os.path.dirname(f), name + '-sym.txt')})
    if subset_file:
        with open(subset_file) as fh:
            wanted = {l.strip() for l in fh if l.strip()}
        keep = [o for o in objs
                if f"{o['cls']}/{o['name']}" in wanted or o['name'] in wanted]
        found = {f"{o['cls']}/{o['name']}" for o in keep} | {o['name'] for o in keep}
        missing = [w for w in wanted if w not in found]
        if missing:
            print(f'[warn] {len(missing)} subset entries not found, e.g. {missing[:3]}',
                  file=sys.stderr)
        objs = keep
    return objs


def pred_path(m, obj):
    """Nested (<res>/<rel>/<name><prefix>) or flat (<res>/<name><prefix>) layout."""
    nested = os.path.join(m['path'], obj['cls'], obj['name'] + m['prefix'])
    if os.path.exists(nested):
        return nested
    return os.path.join(m['path'], obj['name'] + m['prefix'])


def _parse_plane(tok):
    v = list(map(float, tok[1:]))
    conf = v[6] if len(v) > 6 else 1.0
    return (np.array(v[:3]), np.array(v[3:6]), conf)


def read_planes_file(path):
    """List of (normal(3), point(3), conf); None if the file does not exist.

    Standard format: a count line followed by that many lines (as the legacy
    scripts read it). Files without the count line (e.g. some GISIF outputs)
    are read line by line; read_planes_file.headerless counts them."""
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        lines = [l.split() for l in fh if l.strip()]
    if not lines:
        return []
    out = []
    if len(lines[0]) == 1:                       # count header
        n = int(float(lines[0][0]))
        for tok in lines[1:1 + n]:
            if tok[0] == 'plane':
                out.append(_parse_plane(tok))
    else:                                        # no header: every plane line
        read_planes_file.headerless += 1
        for tok in lines:
            if tok[0] == 'plane':
                out.append(_parse_plane(tok))
    return out


read_planes_file.headerless = 0


def to_plane(normal, point, normalize):
    n = np.asarray(normal, float)
    if normalize:
        nrm = np.linalg.norm(n)
        if nrm > 0:
            n = n / nrm
    return np.array([n[0], n[1], n[2], -float(np.dot(point, n))])


def plane_dist(a, b):
    return min(np.linalg.norm(a - b), np.linalg.norm(a + b))


def filter_merge(raw, conf_thr, merge, normalize, with_conf=False, strict=False):
    """Confidence cut + near-duplicate merging in file order (legacy rule).
    merge=None disables merging; strict=True keeps conf > thr (run_evaluation.py)."""
    kept, confs = [], []
    for n, p, c in raw:
        if (c <= conf_thr) if strict else (c < conf_thr):
            continue
        q = to_plane(n, p, normalize)
        if merge is None or all(plane_dist(q, k) > merge for k in kept):
            kept.append(q)
            confs.append(c)
    P = np.array(kept).reshape(-1, 4)
    return (P, np.array(confs, float)) if with_conf else P


def load_points(xz):
    with lzma.open(xz, 'rt') as fh:
        pts = np.loadtxt(fh, usecols=(0, 1, 2), ndmin=2)
    return pts


# =================================================================== metrics
def error_matrices(P, G):
    if len(P) == 0 or len(G) == 0:
        z = np.zeros((len(P), len(G)))
        return z, z, z
    diff = np.linalg.norm(P[:, None, :] - G[None, :, :], axis=2)
    summ = np.linalg.norm(P[:, None, :] + G[None, :, :], axis=2)
    comb = np.minimum(diff, summ)
    dot = P[:, :3] @ G[:, :3].T
    nrm = (np.linalg.norm(P[:, None, :3], axis=2) *
           np.linalg.norm(G[None, :, :3], axis=2))
    ang = np.degrees(np.arccos(np.clip(np.abs(dot) / np.maximum(nrm, 1e-12), 0, 1)))
    s = np.where(dot >= 0, 1.0, -1.0)
    off = np.abs(P[:, None, 3] - s * G[None, :, 3])
    return comb, ang, off


def count_tp(valid, cost, matching):
    m, k = valid.shape
    if m == 0 or k == 0 or not valid.any():
        return 0
    if matching == 'greedy':   # evaluationFixed_F1.py: first free GT, file order
        used = np.zeros(k, bool)
        tp = 0
        for i in range(m):
            for j in range(k):
                if not used[j] and valid[i, j]:
                    used[j] = True
                    tp += 1
                    break
        return tp
    r, c = linear_sum_assignment(np.where(valid, cost, BIG))
    return int(valid[r, c].sum())


def sde_values(points, planes, rng, n_sample=1000):
    """One-sided squared Chamfer from the reflected cloud to a 1000-point sample
    (Eq. sde); one value per plane. Normals must be unit."""
    if len(planes) == 0:
        return []
    S = points if len(points) <= n_sample else \
        points[rng.choice(len(points), n_sample, replace=False)]
    tree = cKDTree(S)
    vals = []
    for pl in planes:
        n, d = pl[:3], pl[3]
        refl = points - 2.0 * (points @ n + d)[:, None] * n[None, :]
        dist, _ = tree.query(refl, k=1)
        vals.append(float(np.mean(dist ** 2)))
    return vals



# --------------------------------------------- MAP / PHC (Symmetria protocol)
def map_phc(P, confs, G, G_pts, diag, eps, theta):
    """Port of get_match_sequence_plane_symmetry + calculate_metrics (eval_script.py).
    Predictions are ranked by decreasing confidence (stable: ties keep file order);
    each one is matched to the first unmatched GT plane with
        1 - |n_p . n_g| < theta   and   |n_p . c_g + d_p| < eps * diag,
    where c_g is the point stored with the GT plane and diag the bounding-box
    diagonal of the cloud. AP = mean precision at the hits (0 if no hit);
    PHC = 1 if the top-ranked prediction is a hit. No GT and no prediction -> 1, 1."""
    m, k = len(P), len(G)
    if m == 0 and k == 0:
        return 1.0, 1.0
    order = sorted(range(m), key=lambda i: -confs[i])
    free = list(range(k))
    hits = []
    for i in order:
        n_p, d_p = P[i, :3], P[i, 3]
        match = -1
        for j in free:
            ang = 1.0 - abs(float(np.dot(n_p, G[j, :3])))
            dist = abs(float(np.dot(n_p, G_pts[j]) + d_p))
            if ang < theta and dist < eps * diag:
                match = j
                break
        if match >= 0:
            free.remove(match)
        hits.append(match >= 0)
    if not any(hits):
        return 0.0, 0.0
    prec, nh = [], 0
    for r, h in enumerate(hits):
        if h:
            nh += 1
            prec.append(nh / (r + 1))
    return float(np.mean(prec)), float(hits[0])


# ------------------------------------- AM / CR (port of evaluation_AM.py, Je et al.)
def _reflect(pts, plane, legacy_sign=False):
    n, d = plane[:3], plane[3]
    if legacy_sign:   # evaluation_AM.py: p - 2 (p.n - d) n  (sign bug, raw normal)
        return pts - 2.0 * (pts @ n - d)[:, None] * n[None, :]
    t = (pts @ n + d) / float(np.dot(n, n))
    return pts - 2.0 * t[:, None] * n[None, :]


def _reflection_support(cts, plane, delta):
    """Points of cts whose reflection has a neighbour in cts closer than delta
    (vectorized get_reflection_infos_3d)."""
    dist, _ = cKDTree(cts).query(_reflect(cts, plane), k=1)
    return dist < delta


def _space_used(compressed):
    if compressed[0] is None:
        return compressed[2].size * compressed[2].itemsize + sys.getsizeof(compressed)
    return sys.getsizeof(compressed) + _space_used(compressed[1]) + _space_used(compressed[2])


def _compress(planes, points, delta):
    """Greedy recursive compression of evaluation_AM.py (compress_3d)."""
    if points.shape[0] < 10:
        return [None, None, points]
    supp = [_reflection_support(points, pl, delta) for pl in planes]
    order = sorted(range(len(planes)), key=lambda i: -int(supp[i].sum()))
    best = order[0]
    if supp[best].sum() < 10:
        return [None, None, points]
    plane, mask = planes[best], supp[best]
    sel = points[mask]
    side = sel @ plane[:3] + plane[3]
    A = sel[side >= 0]
    remaining = points[~mask]
    rest = planes[1:]                          # as in compress_3d: drops the first plane
    if len(planes) == 1:                       # of the input list, not the one just used
        return [plane, (None, None, A), (None, None, remaining)]
    return [plane, _compress(rest, A, delta), _compress(rest, remaining, delta)]


def am_cr(P, sample, delta, legacy=False):
    """AM: for each plane, fraction a of sample points whose reflection lies within
    delta of the sample; AM = area under t -> fraction of planes with a > t,
    t in [0,1] (100 steps), i.e. approximately the mean of a over the planes.
    CR: size of the greedy symmetry-based encoding / size of the sample (bytes).
    No plane -> AM = 0, CR = 1."""
    if len(P) == 0:
        return 0.0, 1.0
    planes = [P[i] for i in range(len(P))]
    comp = _compress(planes, sample, delta)
    cr = _space_used(comp) / sample.nbytes
    tree = cKDTree(sample)
    counts = []
    for pl in planes:
        dist, _ = tree.query(_reflect(sample, pl, legacy_sign=legacy), k=1)
        counts.append(int((dist <= delta).sum()))
    counts = np.array(counts)
    ts = np.linspace(0, 1, 100)
    scores = [(counts > t * len(sample)).sum() / len(counts) for t in ts]
    return float(_TRAPZ(scores, ts)), float(cr)


# ============================================================ per-object work
_CFG = {}


def _init(cfg):
    _CFG.update(cfg)


def eval_object(obj):
    cfg = _CFG
    raw_gt = read_planes_file(obj['gt']) or []
    G_n = np.array([to_plane(n, p, True) for n, p, _ in raw_gt]).reshape(-1, 4)
    G_r = np.array([to_plane(n, p, False) for n, p, _ in raw_gt]).reshape(-1, 4)
    G_pts = np.array([p for _, p, _ in raw_gt]).reshape(-1, 3)
    k = len(G_n)

    need_pts = cfg['sde'] or cfg['map'] or cfg['am']
    pts = load_points(obj['xz']) if need_pts else None
    seed = [cfg['seed'], zlib.crc32(f"{obj['cls']}/{obj['name']}".encode())]
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0))) if need_pts else None
    sample = None
    if cfg['am']:
        rs = np.random.default_rng(seed + [1])
        sample = pts if len(pts) <= cfg['am_sample'] else \
            pts[rs.choice(len(pts), cfg['am_sample'], replace=False)]

    res = {'id': f"{obj['cls']}/{obj['name']}", 'k': k, 'methods': {}}
    for m in cfg['methods']:
        before = read_planes_file.headerless
        try:
            raw = read_planes_file(pred_path(m, obj))
        except Exception as exc:                 # unreadable file: report, count as empty
            print(f"[warn] {m['name']} {obj['cls']}/{obj['name']}: {exc}", file=sys.stderr)
            raw = []
        headerless = read_planes_file.headerless > before
        missing = raw is None
        raw = raw or []
        conf = 0.0 if cfg['ignore_conf'] else (m['conf'] if m['conf'] is not None
                                               else cfg['default_conf'])
        if cfg['top_k'] and m['name'] in cfg['top_k']:
            raw = raw[:cfg['top_k'][m['name']]]

        P, C = filter_merge(raw, conf, cfg['merge'], True, with_conf=True)
        comb, ang, off = error_matrices(P, G_n)
        r = {'missing': missing, 'headerless': headerless, 'm': len(P)}
        r['tp_set'] = [count_tp(comb < t, comb, 'optimal') for t in T_SET]
        r['tp_comb'] = [count_tp(comb < t, comb, 'optimal') for t in cfg['taus']]
        r['tp_ang'] = [count_tp(ang < t, comb, 'optimal') for t in cfg['taus_a']]
        r['tp_off'] = [count_tp(off < t, comb, 'optimal') for t in cfg['taus_o']]
        if cfg['sde']:
            r['sde'] = sde_values(pts, P, np.random.default_rng(seed))
        if cfg['map']:
            r['map'], r['phc'] = map_phc(P, C, G_n, G_pts, diag, cfg['map_eps'], cfg['map_theta'])
        if cfg['am']:
            delta = cfg['am_delta'] * (diag if cfg['am_relative'] else 1.0)
            r['am'], r['cr'] = am_cr(P, sample, delta)

        if cfg['legacy']:
            leg = {}
            for norm in (False, True):
                Pv = filter_merge(raw, conf, cfg['merge'], norm)
                Gv = G_n if norm else G_r
                cv, _, _ = error_matrices(Pv, Gv)
                for match in ('greedy', 'optimal'):
                    key = f"{match}_{'norm' if norm else 'raw'}"
                    leg[key] = {'m': len(Pv),
                                'tp': [count_tp(cv < t, cv, match) for t in T_SET]}
            r['legacy'] = leg
            if cfg['sde']:
                P02 = filter_merge(raw, conf, LEGACY_SDE_MERGE, True)
                r['sde_merge02'] = sde_values(pts, P02, np.random.default_rng(seed))
            if cfg['map']:   # run_evaluation.py: conf > thr, no merging, raw normals
                Pl, Cl = filter_merge(raw, conf, None, False, with_conf=True, strict=True)
                r['map_legacy'], r['phc_legacy'] = map_phc(Pl, Cl, G_r, G_pts, diag,
                                                           cfg['map_eps'], cfg['map_theta'])
            if cfg['am']:    # evaluation_AM.py: merge 0.2, raw normals, sign bug, skip missing
                Pa = filter_merge(raw, conf, LEGACY_SDE_MERGE, False)
                r['am_legacy'], r['cr_legacy'] = (None, None) if missing else \
                    am_cr(Pa, sample, cfg['am_delta'], legacy=True)
        res['methods'][m['name']] = r
    return res


# =============================================================== aggregation
def prf(tp, fp, fn):
    tp, fp, fn = (np.asarray(x, float) for x in (tp, fp, fn))
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f


_TRAPZ = getattr(np, 'trapezoid', None) or np.trapz     # numpy >= 2.0 / < 2.0


def auc(y, taus):
    x = np.concatenate([[0.0], taus])
    y = np.concatenate([[0.0], y])
    return float(_TRAPZ(y, x) / x[-1])


def set_f(TP_set, m_tot, k_tot, thresholds):
    idx = [T_SET.index(t) for t in thresholds]
    tp = TP_set[idx]
    return float(prf(tp, m_tot - tp, k_tot - tp)[2].mean())


def summarize(name, per_obj, cfg):
    rows = [o['methods'][name] for o in per_obj]
    k = np.array([o['k'] for o in per_obj])
    m = np.array([r['m'] for r in rows])
    TPs = np.array([r['tp_set'] for r in rows])
    TPc = np.array([r['tp_comb'] for r in rows])
    TPa = np.array([r['tp_ang'] for r in rows])
    TPo = np.array([r['tp_off'] for r in rows])
    M, K = m.sum(), k.sum()

    out = {'n_objects': len(rows), 'n_missing_pred_files': int(sum(r['missing'] for r in rows)),
           'n_files_without_count_line': int(sum(r['headerless'] for r in rows)),
           'n_gt': int(K), 'n_pred': int(M)}
    out['F_std'] = set_f(TPs.sum(0), M, K, T_STD)
    out['F_strict'] = set_f(TPs.sum(0), M, K, T_STRICT)
    curves = {}
    for key, TP, grid in (('combined', TPc, cfg['taus']), ('angle', TPa, cfg['taus_a']),
                          ('offset', TPo, cfg['taus_o'])):
        tp = TP.sum(0)
        p, r, f = prf(tp, M - tp, K - tp)
        curves[key] = (grid, p, r, f)
        out[f'AUC_F_{key}'] = auc(f, grid)
        if key == 'combined':
            out['AUC_R_combined'] = auc(r, grid)
    if cfg['sde']:
        s = np.concatenate([np.asarray(r['sde'], float) for r in rows]) if rows else np.zeros(0)
        out['SDE'] = float(s.mean()) if len(s) else float('nan')
        out['SDE_n_planes'] = int(len(s))
    for key in ('map', 'phc', 'am', 'cr'):
        if key in rows[0]:
            out[key.upper()] = float(np.mean([r[key] for r in rows]))
    if cfg['legacy']:
        for key in ('map_legacy', 'phc_legacy', 'am_legacy', 'cr_legacy'):
            if key in rows[0]:
                v = [r[key] for r in rows if r[key] is not None]
                out[key.upper()] = float(np.mean(v)) if v else float('nan')
        leg = {}
        for key in rows[0]['legacy']:
            mm = np.array([r['legacy'][key]['m'] for r in rows]).sum()
            tt = np.array([r['legacy'][key]['tp'] for r in rows]).sum(0)
            leg[key] = {'F_std': set_f(tt, mm, K, T_STD),
                        'F_strict': set_f(tt, mm, K, T_STRICT), 'n_pred': int(mm)}
        out['legacy'] = leg
        if cfg['sde']:
            s2 = np.concatenate([np.asarray(r['sde_merge02'], float) for r in rows])
            out['SDE_merge02'] = float(s2.mean()) if len(s2) else float('nan')
    if cfg['bootstrap']:
        rng = np.random.default_rng(cfg['seed'])
        B, N = cfg['bootstrap'], len(rows)
        bs = {'F_std': [], 'F_strict': [], 'AUC_F_combined': []}
        for _ in range(B):
            i = rng.integers(0, N, N)
            Mi, Ki = m[i].sum(), k[i].sum()
            bs['F_std'].append(set_f(TPs[i].sum(0), Mi, Ki, T_STD))
            bs['F_strict'].append(set_f(TPs[i].sum(0), Mi, Ki, T_STRICT))
            tp = TPc[i].sum(0)
            bs['AUC_F_combined'].append(auc(prf(tp, Mi - tp, Ki - tp)[2], cfg['taus']))
        out['CI95'] = {key: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                       for key, v in bs.items()}
    return out, curves


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt_path', required=True)
    ap.add_argument('--method', action='append', required=True,
                    help='NAME=SYM_PATH[,conf=C][,prefix=P] (repeatable)')
    ap.add_argument('--prefix', default='.sym')
    ap.add_argument('--threshold_confidence', type=float, default=0.0,
                    help='confidence threshold for methods without conf= (default: keep all)')
    ap.add_argument('--ignore_conf', action='store_true',
                    help='keep every prediction of every method (unfiltered comparison)')
    ap.add_argument('--top_k', action='append', default=[],
                    help='NAME=K: keep only the first K planes of a method, in file order')
    ap.add_argument('--merge', type=float, default=0.05,
                    help='near-duplicate merging tolerance, for F-score and SDE')
    ap.add_argument('--subset', default=None, help='file with "class/name" or "name" per line')
    ap.add_argument('--tau_max', type=float, default=0.20)
    ap.add_argument('--n_tau', type=int, default=100)
    ap.add_argument('--angle_max', type=float, default=15.0)
    ap.add_argument('--offset_max', type=float, default=0.20)
    ap.add_argument('--no_sde', action='store_true')
    ap.add_argument('--no_map', action='store_true', help='skip MAP/PHC')
    ap.add_argument('--no_am', action='store_true', help='skip AM/CR')
    ap.add_argument('--map_eps', type=float, default=0.01,
                    help='MAP/PHC: offset tolerance, fraction of the bbox diagonal')
    ap.add_argument('--map_theta', type=float, default=0.01,
                    help='MAP/PHC: angular tolerance on 1-|cos| (0.01 ~ 8.1 deg)')
    ap.add_argument('--am_delta', type=float, default=0.03,
                    help='AM/CR: absolute distance tolerance (as in evaluation_AM.py)')
    ap.add_argument('--am_sample', type=int, default=1000)
    ap.add_argument('--am_relative', action='store_true',
                    help='AM/CR: delta = am_delta x bbox diagonal (scale-invariant); '
                         'legacy values always use the absolute delta')
    ap.add_argument('--legacy', action='store_true',
                    help='also report greedy/raw variants and SDE with merge 0.2')
    ap.add_argument('--bootstrap', type=int, default=0, help='resamples for 95%% CIs')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default='results')
    opt = ap.parse_args()

    methods = [parse_method(s, opt.prefix) for s in opt.method]
    top_k = {}
    for s in opt.top_k:
        n, _, v = s.partition('=')
        top_k[n] = int(v)
    cfg = {
        'methods': methods, 'ignore_conf': opt.ignore_conf,
        'default_conf': opt.threshold_confidence, 'top_k': top_k, 'merge': opt.merge,
        'taus': np.linspace(opt.tau_max / opt.n_tau, opt.tau_max, opt.n_tau),
        'taus_a': np.linspace(opt.angle_max / opt.n_tau, opt.angle_max, opt.n_tau),
        'taus_o': np.linspace(opt.offset_max / opt.n_tau, opt.offset_max, opt.n_tau),
        'sde': not opt.no_sde, 'legacy': opt.legacy, 'seed': opt.seed,
        'map': not opt.no_map, 'am': not opt.no_am, 'map_eps': opt.map_eps,
        'map_theta': opt.map_theta, 'am_delta': opt.am_delta, 'am_sample': opt.am_sample,
        'am_relative': opt.am_relative,
        'bootstrap': opt.bootstrap,
    }

    objs = list_objects(opt.gt_path, opt.subset)
    if not objs:
        sys.exit(f'no objects found under {opt.gt_path}')
    print(f'{len(objs)} objects, {len(methods)} methods', file=sys.stderr)

    if opt.workers > 1:
        with ProcessPoolExecutor(opt.workers, initializer=_init, initargs=(cfg,)) as ex:
            per_obj = list(ex.map(eval_object, objs, chunksize=16))
    else:
        _init(cfg)
        per_obj = []
        for i, o in enumerate(objs):
            per_obj.append(eval_object(o))
            if (i + 1) % 500 == 0:
                print(f'  {i + 1}/{len(objs)}', file=sys.stderr)

    summary, npz = {}, {}
    for m in methods:
        s, curves = summarize(m['name'], per_obj, cfg)
        s['threshold_confidence'] = 0.0 if opt.ignore_conf else (
            m['conf'] if m['conf'] is not None else opt.threshold_confidence)
        s['top_k'] = top_k.get(m['name'])
        s['merge'] = opt.merge
        summary[m['name']] = s
        for key, (grid, p, r, f) in curves.items():
            npz[f"{m['name']}/{key}/tau"] = grid
            npz[f"{m['name']}/{key}/P"] = p
            npz[f"{m['name']}/{key}/R"] = r
            npz[f"{m['name']}/{key}/F"] = f

    with open(opt.out + '.json', 'w') as fh:
        json.dump({'settings': {k: v for k, v in vars(opt).items()}, 'methods': summary},
                  fh, indent=2)
    np.savez(opt.out + '.npz', **npz, summary=json.dumps(summary))

    with open(opt.out + '_table.tex', 'w') as fh:
        fh.write('% Method & F@std & F@strict & AUC_F & SDE (x1e-4) & mAP & PHC & AM & CR\n')
        for name, s in summary.items():
            g = lambda k, f='{:.2f}', sc=1.0: f.format(sc * s[k]) if k in s else '--'
            fh.write(f"{name} & {s['F_std']:.2f} & {s['F_strict']:.2f} & "
                     f"{s['AUC_F_combined']:.2f} & {g('SDE', '{:.2f}', 1e4)} & {g('MAP')} & "
                     f"{g('PHC')} & {g('AM')} & {g('CR')} \\\\\n")

    if opt.legacy:
        with open(opt.out + '_legacy.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['method', 'variant', 'F_std', 'F_strict', 'n_pred'])
            for name, s in summary.items():
                for key, v in s['legacy'].items():
                    w.writerow([name, key, f"{v['F_std']:.4f}", f"{v['F_strict']:.4f}",
                                v['n_pred']])
                if 'SDE' in s:
                    w.writerow([name, 'SDE_merge005_x1e4', f"{1e4 * s['SDE']:.3f}", '', ''])
                    w.writerow([name, 'SDE_merge02_x1e4', f"{1e4 * s['SDE_merge02']:.3f}",
                                '', ''])

    with open(opt.out + '_objects.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        hdr = ['object', 'n_gt']
        for m in methods:
            hdr += [f"{m['name']}:n_pred"] + [f"{m['name']}:tp@{t}" for t in T_SET]
            if cfg['sde']:
                hdr += [f"{m['name']}:sde_mean"]
            for key in ('map', 'phc', 'am', 'cr'):
                if cfg['map' if key in ('map', 'phc') else 'am']:
                    hdr += [f"{m['name']}:{key}"]
        w.writerow(hdr)
        for o in per_obj:
            row = [o['id'], o['k']]
            for m in methods:
                r = o['methods'][m['name']]
                row += [r['m']] + r['tp_set']
                if cfg['sde']:
                    row += [f"{np.mean(r['sde']):.6g}" if r['sde'] else '']
                for key in ('map', 'phc', 'am', 'cr'):
                    if key in r:
                        row += [f"{r[key]:.6g}"]
            w.writerow(row)

    # console summary
    print(f"\n{'method':<16}{'F_std':>7}{'F_str':>7}{'AUC_F':>7}{'AUC_R':>7}"
          f"{'SDE e-4':>9}{'mAP':>7}{'PHC':>7}{'AM':>7}{'CR':>7}"
          f"{'#pred':>7}{'#gt':>7}{'miss':>6}{'nohdr':>6}")
    for name, s in summary.items():
        sde = f"{1e4 * s['SDE']:.2f}" if 'SDE' in s else '--'
        print(f"{name:<16}{s['F_std']:>7.3f}{s['F_strict']:>7.3f}{s['AUC_F_combined']:>7.3f}"
              f"{s['AUC_R_combined']:>7.3f}{sde:>9}"
              + ''.join(f"{s[k]:>7.3f}" if k in s else f"{'--':>7}" for k in ('MAP', 'PHC', 'AM', 'CR'))
              + f"{s['n_pred']:>7}{s['n_gt']:>7}"
              f"{s['n_missing_pred_files']:>6}{s['n_files_without_count_line']:>6}")
    if opt.legacy:
        print('\nF_std / F_strict under each protocol (greedy_raw = old evaluationFixed_F1.py)')
        for name, s in summary.items():
            parts = [f"{k}: {v['F_std']:.3f}/{v['F_strict']:.3f}" for k, v in s['legacy'].items()]
            extra = (f"  SDE(e<0.05)={1e4 * s['SDE']:.2f}  SDE(e<0.2)={1e4 * s['SDE_merge02']:.2f}"
                     if 'SDE' in s else '')
            print(f"  {name:<16}" + '  '.join(parts) + extra)
            lg = [f"{k.split('_')[0]}={s[k]:.3f}" for k in
                  ('MAP_LEGACY', 'PHC_LEGACY', 'AM_LEGACY', 'CR_LEGACY') if k in s]
            if lg:
                print(f"  {'':<16}old scripts: " + '  '.join(lg))
    print(f'\nsaved {opt.out}.json, .npz, _table.tex, _objects.csv'
          + (', _legacy.csv' if opt.legacy else ''))


if __name__ == '__main__':
    main()
