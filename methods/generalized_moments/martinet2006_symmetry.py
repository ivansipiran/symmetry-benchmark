"""
Implementation of:
    "Accurate Detection of Symmetries in 3D Shapes"
    A. Martinet, C. Soler, N. Holzschuch, F. X. Sillion
    ACM Transactions on Graphics, 25(2), 439-464, 2006

adapted to operate on POINT CLOUDS (instead of meshes) and focused on
GLOBAL REFLECTIVE SYMMETRIES (single fixed point = centroid).

The paper's machinery in a nutshell:
    1. Define the generalized moment functions
            M_{2p}(omega) = integral_S || s x omega ||^{2p} ds
    2. Theorem 1: any symmetry of S is a symmetry of M_{2p} and zeroes
       its gradient.  Hence axes of symmetry sit at common gradient zeros
       of M_{2p} for multiple values of p.
    3. Candidates from the gradient analysis are verified back on the
       actual shape.

Adaptation to point clouds:
    The surface integral becomes a discrete sum,
            M_{2p}(omega) ~ sum_i || s_i x omega ||^{2p}
    Each point contributes as a unit-weight sample.  Using the identity
            || s x omega ||^2 = ||s||^2 * (1 - (s_hat . omega)^2)
    (assuming ||omega|| = 1), the moment and its 3D gradient have simple
    closed forms.  No spherical-harmonic decomposition is necessary
    because direct evaluation over a Fibonacci sphere sample is cheap
    for point clouds of a few thousand points.

Pipeline:
    - Center the cloud at its centroid (fixed point of every global
      symmetry).
    - Sample directions on the upper hemisphere (M_{2p} is centrally
      symmetric, so we only need half).
    - Score each direction by the sum of squared tangent gradients of
      M_{2p} for p in {2, 3, 4} (i.e. M_4, M_6, M_8), each normalised by
      M_{2p}(omega)^2 to make the orders comparable.
    - Take the lowest-score candidates as seeds, refine each via gradient
      descent on the sphere.
    - De-duplicate by angular proximity.
    - Verify each candidate as a reflective plane through the centroid
      using a symmetric nearest-neighbour distance.
    - Optionally cap the result to the top-N best candidates (e.g.
      max 3 for ShapeNet).

The CLI / output conventions mirror those used in mitra2006_symmetry.py
and threedsymm.py so this module can be plugged into the same pipeline.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Sphere sampling
# ---------------------------------------------------------------------------

def fibonacci_sphere(n: int) -> np.ndarray:
    """`n` points approximately uniformly distributed on the unit sphere."""
    indices = np.arange(0, n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * indices
    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1)


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-12:
        return v
    return v / n


# ---------------------------------------------------------------------------
# Moment functions and their gradients
# ---------------------------------------------------------------------------
#
# For a unit direction omega and centered points s_i with norms r_i and
# unit directions s_hat_i,
#
#     M_{2p}(omega) = sum_i r_i^{2p} * (1 - (s_hat_i . omega)^2)^p
#
#     grad M_{2p}(omega) = -2p * sum_i r_i^{2p}
#                          * (1 - (s_hat_i . omega)^2)^(p-1)
#                          * (s_hat_i . omega)
#                          * s_hat_i
#
# The tangent gradient on the sphere is obtained by removing the radial
# component:  grad_tan = grad - (grad . omega) * omega.


def compute_moment_value(omega: np.ndarray,
                         points_unit: np.ndarray,
                         points_r2p: np.ndarray,
                         p: int) -> float:
    dots = points_unit @ omega
    return float(np.sum(points_r2p * (1.0 - dots * dots) ** p))


def compute_moment_gradient(omega: np.ndarray,
                            points_unit: np.ndarray,
                            points_r2p: np.ndarray,
                            p: int) -> np.ndarray:
    dots = points_unit @ omega
    base = np.clip(1.0 - dots * dots, 0.0, None)
    if p == 1:
        weights = -2.0 * points_r2p * dots
    else:
        weights = -2.0 * p * points_r2p * (base ** (p - 1)) * dots
    return weights @ points_unit  # (3,)


def tangent_gradient(grad: np.ndarray, omega: np.ndarray) -> np.ndarray:
    return grad - np.dot(grad, omega) * omega


# ---------------------------------------------------------------------------
# Multi-order objective: normalised sum of squared tangent gradients.
#
# Following Theorem 1, a symmetry axis must zero the gradient of every
# M_{2p}.  We therefore look for directions that simultaneously minimise
# the (squared, tangent) gradient across several orders.  Each term is
# divided by M_{2p}(omega)^2 so that the orders contribute on a
# comparable scale.
# ---------------------------------------------------------------------------


def objective_value(omega: np.ndarray,
                    points_unit: np.ndarray,
                    points_r2p_list: list,
                    p_list: tuple) -> float:
    total = 0.0
    for p, points_r2p in zip(p_list, points_r2p_list):
        m_val = compute_moment_value(omega, points_unit, points_r2p, p)
        if abs(m_val) < 1e-18:
            continue
        g = compute_moment_gradient(omega, points_unit, points_r2p, p)
        g_t = tangent_gradient(g, omega)
        total += float(np.dot(g_t, g_t)) / (m_val * m_val)
    return total


# ---------------------------------------------------------------------------
# Refinement via gradient descent on the sphere (steepest descent in the
# tangent plane, followed by projection back onto the sphere).
# Uses numerical derivatives because they are robust and the objective
# already contains analytic gradients of the moments.
# ---------------------------------------------------------------------------


def refine_minimum(omega_init: np.ndarray,
                   points_unit: np.ndarray,
                   points_r2p_list: list,
                   p_list: tuple,
                   n_iter: int = 40,
                   lr_init: float = 0.05,
                   eps: float = 1e-4) -> tuple:
    omega = _normalize(omega_init.copy())
    f_prev = objective_value(omega, points_unit, points_r2p_list, p_list)
    lr = lr_init

    for _ in range(n_iter):
        # Tangent basis (any two orthogonal directions to omega).
        ref = np.array([0.0, 0.0, 1.0]) if abs(omega[2]) < 0.9 \
              else np.array([1.0, 0.0, 0.0])
        t1 = _normalize(np.cross(omega, ref))
        t2 = _normalize(np.cross(omega, t1))

        # Central finite differences in the tangent plane.
        f_t1p = objective_value(_normalize(omega + eps * t1),
                                points_unit, points_r2p_list, p_list)
        f_t1m = objective_value(_normalize(omega - eps * t1),
                                points_unit, points_r2p_list, p_list)
        f_t2p = objective_value(_normalize(omega + eps * t2),
                                points_unit, points_r2p_list, p_list)
        f_t2m = objective_value(_normalize(omega - eps * t2),
                                points_unit, points_r2p_list, p_list)
        gt1 = (f_t1p - f_t1m) / (2.0 * eps)
        gt2 = (f_t2p - f_t2m) / (2.0 * eps)

        step = -lr * (gt1 * t1 + gt2 * t2)
        omega_new = _normalize(omega + step)
        f_new = objective_value(omega_new, points_unit, points_r2p_list, p_list)

        if f_new < f_prev:
            omega = omega_new
            f_prev = f_new
            lr = min(lr * 1.1, lr_init * 4.0)
        else:
            lr *= 0.5
            if lr < 1e-8:
                break

    return omega, f_prev


# ---------------------------------------------------------------------------
# De-duplication and verification
# ---------------------------------------------------------------------------


def dedup_directions(candidates: list, angle_deg: float = 8.0) -> list:
    """Greedy merge of (omega, score) pairs by angular proximity.

    For reflective planes, omega and -omega define the same plane, so the
    angular distance is measured by |cos|.
    """
    cos_thresh = np.cos(np.deg2rad(angle_deg))
    candidates = sorted(candidates, key=lambda c: c[1])
    kept: list = []
    for om, score in candidates:
        dup = False
        for om_k, _ in kept:
            if abs(np.dot(om, om_k)) > cos_thresh:
                dup = True
                break
        if not dup:
            kept.append((om, score))
    return kept


def verify_reflective_symmetry(points_centered: np.ndarray,
                               normal: np.ndarray,
                               diag: float) -> tuple:
    """Symmetric nearest-neighbour distance after reflecting `points`
    across the plane (normal, through origin).

    The paper (Sec. 5.3) thresholds the Hausdorff-like quantity
        d_A(S) = max(d_M(S, AS), d_M(AS, S))
    with d_M(S, R) = max_p min_q ||p - q||.  Using the strict max on a
    discretely sampled cloud is very noise-sensitive — a single outlier
    point can spoil a true symmetry.  We therefore expose three
    summary statistics: the mean, the 95-th percentile, and the strict
    max of the per-point nearest-neighbour distances, all expressed as
    a fraction of the bounding-box diagonal.  Callers can threshold
    whichever fits the noise level of their data; the runner uses the
    95-th percentile by default because it is stricter than the mean
    (which is trivially small for any dense cloud) and more robust than
    the strict max.
    """
    dots = points_centered @ normal
    reflected = points_centered - 2.0 * dots[:, None] * normal[None, :]

    tree_p = cKDTree(points_centered)
    d1, _ = tree_p.query(reflected, k=1)
    tree_r = cKDTree(reflected)
    d2, _ = tree_r.query(points_centered, k=1)

    mean_err = max(float(d1.mean()), float(d2.mean())) / diag
    p95_err  = max(float(np.percentile(d1, 95)),
                   float(np.percentile(d2, 95))) / diag
    max_err  = max(float(d1.max()),  float(d2.max()))  / diag
    return mean_err, p95_err, max_err


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def detect_symmetries(points: np.ndarray,
                      p_list: tuple = (2, 3, 4),
                      n_sphere_samples: int = 2000,
                      n_seeds: int = 60,
                      error_thresh: float = 0.05,
                      angle_dedup_deg: float = 8.0,
                      max_symmetries: int | None = None,
                      verbose: bool = False) -> list:
    """Detect global reflective symmetries in a point cloud.

    Parameters
    ----------
    points : (N, 3) ndarray
        Input point cloud.  Will be centred at its centroid internally.
    p_list : tuple of int
        Moment orders used (a value `p` corresponds to M_{2p}).  The
        paper recommends p in {2, 3, 4}, i.e. M_4, M_6, M_8.
    n_sphere_samples : int
        Number of directions used for the initial coarse evaluation of
        the objective on the sphere.  Only the upper hemisphere is kept
        thanks to the central symmetry of M_{2p}.
    n_seeds : int
        Number of lowest-objective directions kept as seeds for the
        local refinement step.
    error_thresh : float
        Maximum symmetric mean nearest-neighbour distance (as a fraction
        of the bounding-box diagonal) for accepting a candidate plane.
    angle_dedup_deg : float
        Angular threshold (degrees) used to merge duplicate candidate
        directions (both before and after verification).
    max_symmetries : int or None
        If given, return at most this many planes (best first).  Useful
        for ShapeNet (at most 3 global reflective symmetries) and
        analogous datasets.
    verbose : bool
        Print progress information.

    Returns
    -------
    list of (normal, plane_point) tuples, where `plane_point` is the
    centroid of the input cloud (the fixed point of every global
    symmetry).
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("`points` must have shape (N, 3)")

    centroid = points.mean(axis=0)
    centered = points - centroid

    # Drop points exactly at the origin (would have undefined direction).
    r = np.linalg.norm(centered, axis=1)
    keep = r > 1e-10
    centered = centered[keep]
    r = r[keep]
    if len(centered) < 4:
        if verbose:
            print("  Not enough non-degenerate points to detect symmetries.")
        return []

    points_unit = centered / r[:, None]
    points_r2p_list = [r ** (2 * p) for p in p_list]

    bbox = centered.max(axis=0) - centered.min(axis=0)
    diag = float(np.linalg.norm(bbox))
    if diag < 1e-12:
        return []

    # ---- Step 1: coarse sphere evaluation ---------------------------------
    omegas = fibonacci_sphere(n_sphere_samples)
    # Upper hemisphere (z > 0), plus the equator handled by taking z >= 0.
    omegas = omegas[omegas[:, 2] >= 0.0]
    if verbose:
        print(f"  Coarse evaluation on {len(omegas)} directions...")

    scores = np.empty(len(omegas))
    for i, om in enumerate(omegas):
        scores[i] = objective_value(om, points_unit, points_r2p_list, p_list)

    # ---- Step 2: take lowest-score seeds and refine each ------------------
    n_seeds = min(n_seeds, len(omegas))
    seed_idx = np.argsort(scores)[:n_seeds]
    if verbose:
        print(f"  Refining {n_seeds} seed directions...")

    refined: list = []
    for idx in seed_idx:
        om0 = omegas[idx]
        om_r, score_r = refine_minimum(om0, points_unit,
                                       points_r2p_list, p_list)
        # Normalise sign (we treat omega and -omega as the same plane).
        if om_r[2] < 0.0 or (om_r[2] == 0.0 and om_r[0] < 0.0):
            om_r = -om_r
        refined.append((om_r, score_r))

    # ---- Step 3: de-duplicate candidates ----------------------------------
    candidates = dedup_directions(refined, angle_deg=angle_dedup_deg)
    if verbose:
        print(f"  Unique candidates after dedup: {len(candidates)}")

    # ---- Step 4: verify each on the actual point cloud --------------------
    # Hybrid criterion: 95th percentile under error_thresh AND strict max
    # under 2*error_thresh.  The p95 catches the bulk of asymmetries while
    # the max catches localised ones (e.g. a small bump that breaks an
    # otherwise good plane).  Both are expressed as fractions of the
    # bounding-box diagonal.
    verified: list = []
    for om, _score in candidates:
        mean_err, p95_err, max_err = verify_reflective_symmetry(
            centered, om, diag)
        if p95_err < error_thresh and max_err < 2.0 * error_thresh:
            # Score for ranking: the p95 (the harder-to-pass criterion).
            verified.append((om, p95_err))

    if verbose:
        print(f"  Verified planes: {len(verified)} "
              f"(p95 < {error_thresh:.4f}, max < {2.0*error_thresh:.4f})")

    # ---- Step 5: sort, dedup again on verified set, optional cap ----------
    verified.sort(key=lambda c: c[1])
    # A tighter dedup on the verified planes catches near-duplicates that
    # passed the broader refinement-time threshold.
    verified = dedup_directions(verified, angle_deg=angle_dedup_deg)

    if max_symmetries is not None and len(verified) > max_symmetries:
        verified = verified[:max_symmetries]

    # Plane point is the centroid (in original coordinates).
    return [(om.astype(np.float64), centroid.astype(np.float64))
            for om, _ in verified]


# ---------------------------------------------------------------------------
# CLI helper (for quick single-file experimentation)
# ---------------------------------------------------------------------------


def _load_xz_pointcloud(path: str) -> np.ndarray:
    """Load a Symmetria .xz point cloud (plain-text x y z lines)."""
    import lzma
    with lzma.open(path, "rb") as f:
        text = f.read().decode("utf-8")
    rows = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) >= 3:
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.asarray(rows, dtype=np.float64)


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Run Martinet 2006 symmetry detection on a single "
                    "point cloud file (.xz Symmetria format).")
    parser.add_argument("input", help="Path to the .xz point cloud.")
    parser.add_argument("--output", "-o", default=None,
                        help="Where to write the .sym file (default: stdout).")
    parser.add_argument("--n-samples", type=int, default=2000,
                        help="Sphere sampling resolution.")
    parser.add_argument("--error-thresh", type=float, default=0.05,
                        help="Max mean NN distance (relative to bbox diag).")
    parser.add_argument("--max-symmetries", type=int, default=None,
                        help="Cap on the number of returned planes.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    pts = _load_xz_pointcloud(args.input)
    if args.verbose:
        print(f"Loaded {len(pts)} points from {args.input}")

    # Normalise (centre + scale 2/diag) to match the Mitra/3DSymm pipeline.
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    bbox = centered.max(axis=0) - centered.min(axis=0)
    diag = float(np.linalg.norm(bbox))
    scale = 2.0 / diag if diag > 0 else 1.0
    normalised = centered * scale

    syms = detect_symmetries(
        normalised,
        n_sphere_samples=args.n_samples,
        error_thresh=args.error_thresh,
        max_symmetries=args.max_symmetries,
        verbose=args.verbose,
    )

    # Convert plane points back to original coordinates.
    out_lines = [str(len(syms))]
    for n, _p_norm in syms:
        # plane point in original coordinates is the original centroid
        out_lines.append("plane {:.8f} {:.8f} {:.8f} {:.8f} {:.8f} {:.8f}"
                         .format(n[0], n[1], n[2],
                                 centroid[0], centroid[1], centroid[2]))
    out_text = "\n".join(out_lines) + "\n"

    if args.output:
        with open(args.output, "w") as f:
            f.write(out_text)
    else:
        sys.stdout.write(out_text)
