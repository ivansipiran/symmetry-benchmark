"""
3DSymm: Robust and Accurate 3D Reflection Symmetry Detection
Adapted for the Symmetria dataset  –  v3 (sphere-parameterized normals).

Key insight: parameterize the symmetry plane directly by its unit normal n
on the upper hemisphere, using S = I - 2nn^T.  This avoids the pole
singularity of the (θx, θy) Euler-angle parameterisation and gives uniform
grid coverage of all possible orientations.

Based on: Nagar & Raman (2020), Pattern Recognition 107, 107483.

Usage (CLI):
  python threedsymm.py <pointclouds_dir> --gt_dir <groundtruth_dir>
"""

from __future__ import annotations
import os, glob, argparse
import numpy as np
from typing import Optional

try:
    from scipy.spatial import KDTree
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_point_cloud(path: str) -> np.ndarray:
    """Load (N,3) float64 array.  Accepts 'x y z' or 'x y z ...' per line."""
    pts = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 3:
                pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.array(pts, dtype=np.float64)


def load_ground_truth(path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load Symmetria GT file:  N \\n (nx ny nz px py pz) × N."""
    with open(path) as fh:
        lines = [l.strip() for l in fh if l.strip() and not l.startswith('#')]
    n_planes = int(lines[0])
    planes = []
    for i in range(1, 1 + n_planes):
        v = list(map(float, lines[i].split()))
        n = np.array(v[:3], dtype=np.float64)
        nrm = np.linalg.norm(n)
        if nrm > 1e-12:
            n /= nrm
        p = np.array(v[3:6], dtype=np.float64)
        planes.append((n, p))
    return planes


def save_results(path: str, planes: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Write predictions in Symmetria format."""
    with open(path, 'w') as fh:
        fh.write(f'{len(planes)}\n')
        for normal, point in planes:
            fh.write(' '.join(f'{v:.6f}' for v in
                              np.concatenate([normal, point])) + '\n')


# ---------------------------------------------------------------------------
# Nearest-neighbour (KDTree when available)
# ---------------------------------------------------------------------------

def _nn(query: np.ndarray, source: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
    """Return (distances, indices) of NN in *source* for each *query* row."""
    if _HAS_SCIPY:
        tree = KDTree(source)
        d, idx = tree.query(query, workers=-1)
        return d.astype(np.float64), idx
    diff  = query[:, np.newaxis, :] - source[np.newaxis, :, :]
    dists = np.sqrt((diff ** 2).sum(axis=2))
    idx   = dists.argmin(axis=1)
    return dists[np.arange(len(query)), idx], idx


# ---------------------------------------------------------------------------
# Sphere grid: normals uniformly sampled from upper hemisphere
# ---------------------------------------------------------------------------

def _hemisphere_grid(n_phi: int = 10, n_theta: int = 20
                     ) -> np.ndarray:
    """Return (n_phi * n_theta, 3) array of unit normals on the upper
    hemisphere, uniformly spaced in solid angle.

    φ ∈ [0, π/2],   θ ∈ [0, 2π).
    """
    phi   = np.linspace(0, np.pi / 2, n_phi,   endpoint=True)
    theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    pp, tt = np.meshgrid(phi, theta)
    pp = pp.ravel(); tt = tt.ravel()
    normals = np.column_stack([
        np.sin(pp) * np.cos(tt),
        np.sin(pp) * np.sin(tt),
        np.cos(pp),
    ])
    return normals.astype(np.float64)


# ---------------------------------------------------------------------------
# Core: reflection operations
# ---------------------------------------------------------------------------

def _S_from_normal(n: np.ndarray) -> np.ndarray:
    """Reflection matrix S = I - 2 n n^T (det = -1)."""
    return np.eye(3, dtype=np.float64) - 2.0 * np.outer(n, n)


def _reflect(P: np.ndarray, S: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Reflect cloud P: Pr = S(P - c) + c."""
    return (S @ (P - c).T).T + c


def _residual(P: np.ndarray, S: np.ndarray, c: np.ndarray) -> float:
    """Mean NN-distance between reflected cloud and original."""
    Pr = _reflect(P, S, c)
    d, _ = _nn(Pr, P)
    return float(d.mean())


def _S_to_normal(S: np.ndarray) -> np.ndarray:
    """Extract unit normal from S = I - 2nn^T  (eigenvector for λ = -1)."""
    eigvals, eigvecs = np.linalg.eigh(S)
    n = eigvecs[:, int(np.argmin(eigvals))].copy()
    nrm = np.linalg.norm(n)
    if nrm > 1e-12:
        n /= nrm
    # canonical: first non-negligible component positive
    for v in n:
        if abs(v) > 1e-6:
            if v < 0:
                n = -n
            break
    return n


# ---------------------------------------------------------------------------
# Closed-form optimisation step
# ---------------------------------------------------------------------------

def _update_S_from_correspondences(P_in: np.ndarray,
                                   P_nn: np.ndarray,
                                   c:    np.ndarray
                                   ) -> np.ndarray:
    """Procrustes step: best S (det=-1) fitting P_in ↔ P_nn."""
    Pi = (P_in - c).T   # (3, k)
    Pj = (P_nn - c).T
    W  = Pi @ Pj.T      # (3, 3)
    try:
        U, _, Vt = np.linalg.svd(W)
    except np.linalg.LinAlgError:
        return _S_from_normal(np.array([0., 0., 1.]))
    V  = Vt.T
    d  = np.linalg.det(V @ U.T)
    S  = V @ np.diag([1.0, 1.0, d]) @ U.T
    if np.linalg.det(S) > 0:          # must be reflection (det=-1)
        S[:, -1] *= -1
    return S


def _update_c(P_in: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Closed-form optimal c given correspondences and S."""
    I   = np.eye(3, dtype=np.float64)
    B   = I - S
    A   = (S @ P_in.T - P_in.T)
    rhs = 0.5 * B @ A.sum(axis=1) / P_in.shape[0]
    try:
        return np.linalg.solve(B, rhs)
    except np.linalg.LinAlgError:
        return P_in.mean(axis=0)


# ---------------------------------------------------------------------------
# Alternating optimisation (refine one symmetry plane)
# ---------------------------------------------------------------------------

def _refine_one(P:        np.ndarray,
                S_init:   np.ndarray,
                c_init:   np.ndarray,
                max_iter: int   = 8,
                trim_frac: float = 0.65,
                ) -> tuple[np.ndarray, np.ndarray, float]:
    """Iterative refinement for one symmetry plane.

    Returns (S_opt, c_opt, residual).
    """
    S = S_init.copy()
    c = c_init.copy()
    N = P.shape[0]
    n_keep = max(6, int(trim_frac * N))

    for _ in range(max_iter):
        Pr = _reflect(P, S, c)
        res, idx = _nn(Pr, P)

        # Trim outliers
        keep = np.argsort(res)[:n_keep]
        P_in = P[keep]
        P_nn = P[idx[keep]]

        c = P_in.mean(axis=0)
        S = _update_S_from_correspondences(P_in, P_nn, c)
        c = _update_c(P_in, S)

    return S, c, _residual(P, S, c)


# ---------------------------------------------------------------------------
# Multi-plane detection
# ---------------------------------------------------------------------------

def detect_multiple_symmetries(
    P:                      np.ndarray,
    max_planes:             int   = 6,
    n_phi:                  int   = 10,
    n_theta:                int   = 20,
    max_iter:               int   = 8,
    trim_frac:              float = 0.65,
    n_random_restarts:      int   = 20,
    residual_threshold_frac: float = 0.04,
    normal_dedup_thresh:    float = 0.97,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Detect up to `max_planes` reflection planes.

    Parameterises the search directly on the upper hemisphere
    (n_phi × n_theta grid) to avoid the pole singularity of Euler angles.

    Parameters
    ----------
    P                        : (N, 3) point cloud.
    max_planes               : hard cap on returned planes.
    n_phi, n_theta           : hemisphere grid resolution.
    max_iter                 : alternating-opt iterations per start.
    trim_frac                : inlier fraction per trimming step.
    n_random_restarts        : additional random hemisphere samples.
    residual_threshold_frac  : accept planes whose residual is below
                               this fraction of the bbox diagonal.
    normal_dedup_thresh      : |cos α| threshold to call two planes duplicates.
    """
    N   = P.shape[0]
    rng = np.random.default_rng(0)
    c0  = P.mean(axis=0)
    bbox_diag  = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
    res_thresh = residual_threshold_frac * bbox_diag

    # ── 1. Build candidate normals ────────────────────────────────────────
    grid_normals = _hemisphere_grid(n_phi, n_theta)  # (n_phi*n_theta, 3)

    # Random normals from upper hemisphere (uniform on sphere cap)
    rand_phi   = np.arccos(rng.uniform(0, 1, n_random_restarts))  # φ ∈ [0,π/2]
    rand_theta = rng.uniform(0, 2 * np.pi, n_random_restarts)
    rand_normals = np.column_stack([
        np.sin(rand_phi) * np.cos(rand_theta),
        np.sin(rand_phi) * np.sin(rand_theta),
        np.cos(rand_phi),
    ])
    all_normals = np.vstack([grid_normals, rand_normals])

    # ── 2. Quick proxy score on subsample ─────────────────────────────────
    idx_sub = rng.choice(N, size=min(400, N), replace=False)
    P_sub   = P[idx_sub]
    c_sub   = P_sub.mean(axis=0)

    scores = []
    for n_vec in all_normals:
        S    = _S_from_normal(n_vec)
        Pr   = _reflect(P_sub, S, c_sub)
        d, _ = _nn(Pr, P_sub)
        scores.append(float(d.mean()))

    # ── 3. Select top-k for full refinement ───────────────────────────────
    k_top = min(max_planes * 10, len(all_normals))
    top_idx = np.argsort(scores)[:k_top]
    selected = all_normals[top_idx]

    # ── 4. Full alternating optimisation ──────────────────────────────────
    candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
    for n_vec in selected:
        S_init = _S_from_normal(n_vec)
        S, c, res = _refine_one(P, S_init, c0.copy(), max_iter, trim_frac)
        normal = _S_to_normal(S)
        point  = c - np.dot(normal, c) * normal
        candidates.append((res, normal, point))

    candidates.sort(key=lambda x: x[0])

    # ── 5. Greedy selection of distinct planes ────────────────────────────
    planes: list[tuple[np.ndarray, np.ndarray]] = []
    for res, normal, point in candidates:
        if res > res_thresh and planes:
            break
        if len(planes) >= max_planes:
            break
        dup = any(abs(float(np.dot(normal, n))) > normal_dedup_thresh
                  for n, _ in planes)
        if not dup:
            planes.append((normal, point))

    if not planes and candidates:
        _, normal, point = candidates[0]
        planes.append((normal, point))

    return planes


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _plane_match(ne, pe, ng, pg, tau_a, tau_d, bbox):
    dot = min(abs(float(np.dot(ne, ng))), 1.0)
    if np.degrees(np.arccos(dot)) > tau_a:
        return False
    return abs(float(np.dot(ne, pg - pe))) <= tau_d * bbox


def evaluate_single(
    estimated:    list[tuple[np.ndarray, np.ndarray]],
    ground_truth: list[tuple[np.ndarray, np.ndarray]],
    P:            np.ndarray,
    tau_angle_deg: float = 10.0,
    tau_dist_frac: float = 0.10,
) -> dict[str, float]:
    """Precision, recall, F1 for one shape."""
    if not ground_truth:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    bbox  = float(np.linalg.norm(P.max(axis=0) - P.min(axis=0)))
    gt_m  = [False] * len(ground_truth)
    est_m = [False] * len(estimated)
    for i, (ne, pe) in enumerate(estimated):
        for j, (ng, pg) in enumerate(ground_truth):
            if gt_m[j]:
                continue
            if _plane_match(ne, pe, ng, pg, tau_angle_deg, tau_dist_frac, bbox):
                gt_m[j] = True
                est_m[i] = True
                break
    tp = sum(est_m); fp = len(estimated) - tp; fn = sum(not m for m in gt_m)
    P_ = tp / (tp + fp) if (tp + fp) else 0.0
    R_ = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * P_ * R_ / (P_ + R_) if (P_ + R_) else 0.0
    return {'precision': P_, 'recall': R_, 'f1': f1}


# ---------------------------------------------------------------------------
# Dataset runner
# ---------------------------------------------------------------------------

def run_on_dataset(
    data_dir:   str,
    gt_dir:     Optional[str] = None,
    output_dir: Optional[str] = None,
    pc_ext:     str   = '.txt',
    gt_ext:     str   = '.txt',
    max_planes: int   = 6,
    n_phi:      int   = 10,
    n_theta:    int   = 20,
    max_iter:   int   = 8,
    tau_angle:  float = 10.0,
    tau_dist:   float = 0.10,
    verbose:    bool  = True,
) -> dict:
    """Run 3DSymm on every point cloud in *data_dir*.

    Parameters
    ----------
    data_dir   : directory with point-cloud files.
    gt_dir     : ground-truth directory (optional, enables evaluation).
    output_dir : save per-shape predictions here (optional).
    pc_ext / gt_ext : file extensions.
    max_planes : max planes detected per shape.
    n_phi / n_theta : hemisphere grid resolution.
    max_iter   : optimisation iterations.
    tau_angle  : evaluation angle threshold (degrees).
    tau_dist   : evaluation distance threshold (fraction of bbox diagonal).
    verbose    : print per-shape summary.
    """
    pc_files = sorted(glob.glob(os.path.join(data_dir, f'*{pc_ext}')))
    if not pc_files:
        raise FileNotFoundError(f'No *{pc_ext} files in {data_dir}')
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    all_results, prec, rec, f1s = [], [], [], []

    for pc_path in pc_files:
        stem = os.path.splitext(os.path.basename(pc_path))[0]
        P = load_point_cloud(pc_path)
        if len(P) < 10:
            continue

        try:
            planes = detect_multiple_symmetries(
                P, max_planes=max_planes,
                n_phi=n_phi, n_theta=n_theta, max_iter=max_iter)
        except Exception as e:
            if verbose:
                print(f'[ERROR] {stem}: {e}')
            planes = []

        if output_dir:
            save_results(os.path.join(output_dir, stem + gt_ext), planes)

        result = {'name': stem, 'n_pts': len(P),
                  'n_detected': len(planes),
                  'planes': [(n.tolist(), p.tolist()) for n, p in planes]}

        if gt_dir:
            gt_path = os.path.join(gt_dir, stem + gt_ext)
            if os.path.exists(gt_path):
                gt = load_ground_truth(gt_path)
                m  = evaluate_single(planes, gt, P, tau_angle, tau_dist)
                result.update(m); result['n_gt'] = len(gt)
                prec.append(m['precision']); rec.append(m['recall'])
                f1s.append(m['f1'])
                if verbose:
                    print(f'{stem:40s}  det={len(planes)} gt={len(gt)}  '
                          f'P={m["precision"]:.3f} R={m["recall"]:.3f} '
                          f'F1={m["f1"]:.3f}')
            elif verbose:
                print(f'{stem:40s}  det={len(planes)}  (no GT)')
        elif verbose:
            print(f'{stem:40s}  det={len(planes)}')

        all_results.append(result)

    agg = {'results': all_results}
    if prec:
        agg['mean_precision'] = float(np.mean(prec))
        agg['mean_recall']    = float(np.mean(rec))
        agg['mean_f1']        = float(np.mean(f1s))
        if verbose:
            print(f'\n  Mean P={agg["mean_precision"]:.4f}  '
                  f'R={agg["mean_recall"]:.4f}  '
                  f'F1={agg["mean_f1"]:.4f}')
    return agg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description='3DSymm on Symmetria dataset (hemisphere-parameterised)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('data_dir',
                    help='Directory with point-cloud .txt files')
    ap.add_argument('--gt_dir',     default=None,
                    help='Ground-truth directory (enables evaluation)')
    ap.add_argument('--output_dir', default=None,
                    help='Save per-shape predictions here')
    ap.add_argument('--max_planes', type=int,   default=6)
    ap.add_argument('--n_phi',      type=int,   default=10,
                    help='Hemisphere grid: polar resolution')
    ap.add_argument('--n_theta',    type=int,   default=20,
                    help='Hemisphere grid: azimuthal resolution')
    ap.add_argument('--max_iter',   type=int,   default=8)
    ap.add_argument('--tau_angle',  type=float, default=10.0,
                    help='Evaluation angle threshold (degrees)')
    ap.add_argument('--tau_dist',   type=float, default=0.10,
                    help='Evaluation distance threshold (fraction of bbox)')
    ap.add_argument('--pc_ext',     default='.txt')
    ap.add_argument('--gt_ext',     default='.txt')
    ap.add_argument('--json_out',   default=None,
                    help='Save results as JSON')
    args = ap.parse_args()

    results = run_on_dataset(
        data_dir=args.data_dir, gt_dir=args.gt_dir, output_dir=args.output_dir,
        pc_ext=args.pc_ext, gt_ext=args.gt_ext,
        max_planes=args.max_planes, n_phi=args.n_phi, n_theta=args.n_theta,
        max_iter=args.max_iter, tau_angle=args.tau_angle, tau_dist=args.tau_dist,
        verbose=True)

    if args.json_out:
        import json
        with open(args.json_out, 'w') as fh:
            json.dump(results, fh, indent=2)
        print(f'Results saved to {args.json_out}')


if __name__ == '__main__':
    main()
