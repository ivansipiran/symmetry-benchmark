"""
Spectral Global Intrinsic Symmetry Invariant Functions (GISIFs) for
reflective symmetry detection in point clouds.

Adapted from:
    Wang, Simari, Su, Zhang (2014).
    "Spectral Global Intrinsic Symmetry Invariant Functions".
    Graphics Interface 2014.

The original paper defines GISIFs as invariants under intrinsic (geodesic-
preserving) self-homeomorphisms, and uses them for symmetry-aware
segmentation and symmetry orbits. Here we bridge from the intrinsic
domain to extrinsic reflective planes: the SFE (symmetry-factored
embedding) provides candidate point-to-point symmetric correspondences,
each of which votes for a reflection plane. We then cluster the normals
on the hemisphere and verify each candidate by the standard
reflection-distance score.

Output convention matches the Mitra 2006 / 3DSymm runners used in the
Symmetria benchmark: each plane is reported by its normal and a point
that lies on it (the object centroid, per the Symmetria ground-truth
convention).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Step 1: discrete Laplace-Beltrami on a point cloud
# ---------------------------------------------------------------------------

def build_pointcloud_laplacian(
    points: np.ndarray,
    k_neighbors: int = 10,
    bandwidth_scale: float = 2.0,
) -> tuple[csr_matrix, csr_matrix]:
    """Build a Belkin-Sun-Wang style Laplace-Beltrami operator.

    For each point p the heat-kernel weights to its k nearest neighbours
    are used as edge weights:

        w(p, q) = exp(-||p - q||^2 / (4 h))

    with bandwidth ``h`` chosen automatically from the mean nearest-
    neighbour distance. The discrete operator is returned as the
    generalised eigenvalue problem ``L f = lambda M f``, with
    ``L = D - W`` (un-normalised) and ``M = D`` (lumped mass).

    Parameters
    ----------
    points : (n, 3) array
    k_neighbors : int
        Size of the kNN graph used to build the operator.
    bandwidth_scale : float
        ``h = (bandwidth_scale * mean_nn_dist)**2``.

    Returns
    -------
    L, M : sparse (n, n) matrices for the generalised eigenproblem.
    """
    n = len(points)
    tree = cKDTree(points)

    # kNN distances (column 0 is self -> drop it)
    dists, idxs = tree.query(points, k=k_neighbors + 1)
    nn_dists = dists[:, 1:]
    nn_idxs = idxs[:, 1:]

    mean_nn = float(nn_dists[:, 0].mean())
    h = (bandwidth_scale * mean_nn) ** 2
    h = max(h, 1e-12)

    rows = np.repeat(np.arange(n), k_neighbors)
    cols = nn_idxs.ravel()
    weights = np.exp(-(nn_dists.ravel() ** 2) / (4.0 * h))

    W = csr_matrix((weights, (rows, cols)), shape=(n, n))
    # Symmetrise: edge weight = max of both directions (stable against
    # asymmetric kNN graphs).
    W = W.maximum(W.T)

    degree = np.asarray(W.sum(axis=1)).ravel()
    degree = np.where(degree > 1e-12, degree, 1e-12)
    D = diags(degree)

    L = (D - W).tocsr()
    M = D.tocsr()
    return L, M


# ---------------------------------------------------------------------------
# Step 2: eigendecomposition and grouping of repeated eigenvalues
# ---------------------------------------------------------------------------

def compute_eigendecomposition(
    L: csr_matrix,
    M: csr_matrix,
    n_eigs: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Smallest ``n_eigs`` eigenpairs of the generalised problem L f = λ M f."""
    n_eigs = min(n_eigs, L.shape[0] - 2)
    # shift-invert around 0 is the canonical way to get smallest eigenvalues
    # of a positive semidefinite Laplacian.
    try:
        eigvals, eigvecs = eigsh(L, k=n_eigs, M=M, sigma=0.0, which="LM")
    except Exception:
        # Fallback: 'SM' is slower but more forgiving for ill-conditioned ops.
        eigvals, eigvecs = eigsh(L, k=n_eigs, M=M, which="SM")

    order = np.argsort(eigvals)
    return eigvals[order], eigvecs[:, order]


def group_repeated_eigenvalues(
    eigvals: np.ndarray,
    epsilon: float = 0.05,
) -> list[list[int]]:
    """Group nearly-equal consecutive eigenvalues.

    Two consecutive eigenvalues λ_i, λ_{i+1} are considered "repeated" if
    their relative gap is below ``epsilon``. The first (near-zero)
    eigenvalue is dropped since its eigenfunction is constant and carries
    no symmetry information.
    """
    if len(eigvals) == 0:
        return []

    # Skip the first eigenvalue (corresponds to the constant function).
    indices = list(range(1, len(eigvals)))
    if not indices:
        return []

    groups: list[list[int]] = [[indices[0]]]
    for idx in indices[1:]:
        prev = groups[-1][-1]
        gap = eigvals[idx] - eigvals[prev]
        scale = max(abs(eigvals[idx]), abs(eigvals[prev]), 1e-12)
        if gap / scale < epsilon:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    return groups


# ---------------------------------------------------------------------------
# Step 3: spectral GISIFs and the Symmetry-Factored Embedding
# ---------------------------------------------------------------------------

def compute_gisifs(
    eigvecs: np.ndarray,
    groups: list[list[int]],
) -> np.ndarray:
    """Equation (7) of Wang 2014: f_{i,i+k}(v) = Σ_j φ_{i+j}^2(v)."""
    gisifs = np.empty((eigvecs.shape[0], len(groups)), dtype=eigvecs.dtype)
    for g_idx, group in enumerate(groups):
        gisifs[:, g_idx] = np.sum(eigvecs[:, group] ** 2, axis=1)
    return gisifs


def normalize_gisifs(gisifs: np.ndarray, areas: np.ndarray | None = None) -> np.ndarray:
    """Per-column L2 normalisation that approximates the integral over M."""
    if areas is None:
        areas = np.full(gisifs.shape[0], 1.0 / gisifs.shape[0])
    norms = np.sqrt(np.sum(gisifs ** 2 * areas[:, None], axis=0))
    norms = np.where(norms > 1e-12, norms, 1.0)
    return gisifs / norms[None, :]


# ---------------------------------------------------------------------------
# Step 4: intrinsic correspondences -> extrinsic reflective planes
# ---------------------------------------------------------------------------

def find_symmetric_candidates(
    points: np.ndarray,
    sfe: np.ndarray,
    centroid: np.ndarray,
    k_candidates: int = 5,
    radial_tol: float = 0.1,
) -> list[tuple[int, int, float]]:
    """For each point, propose candidate symmetric partners.

    A pair (p, q) is kept only if their distances to the centroid agree
    within ``radial_tol`` (relative). For an exact reflection through the
    centroid, ||p - c|| must equal ||q - c||.
    """
    n = len(points)
    radii = np.linalg.norm(points - centroid, axis=1)
    radii_safe = np.where(radii > 1e-12, radii, 1e-12)

    tree = cKDTree(sfe)
    sfd, idxs = tree.query(sfe, k=min(k_candidates + 1, n))

    pairs: list[tuple[int, int, float]] = []
    for i in range(n):
        # idxs[i, 0] is self.
        for col in range(1, idxs.shape[1]):
            j = int(idxs[i, col])
            if j <= i:  # avoid duplicates & self-pairs
                continue
            rel_gap = abs(radii[i] - radii[j]) / max(radii_safe[i], radii_safe[j])
            if rel_gap < radial_tol:
                pairs.append((i, j, float(sfd[i, col])))
    return pairs


def _canonicalize_hemisphere(n: np.ndarray) -> np.ndarray:
    """Pick the representative of ±n with non-negative first nonzero component."""
    for v in n:
        if v > 1e-12:
            return n
        if v < -1e-12:
            return -n
    return n


def cluster_planes(
    points: np.ndarray,
    pairs: list[tuple[int, int, float]],
    centroid: np.ndarray,
    angular_threshold_deg: float = 15.0,
    midpoint_tol: float = 0.05,
) -> list[dict]:
    """Greedy angular clustering of candidate plane normals on the hemisphere.

    A pair (p, q) yields a candidate reflection plane with normal
    ``n = (p - q) / ||p - q||``. We require the pair midpoint to lie close
    to the plane through the centroid (the Symmetria convention), which
    enforces that the reflection actually maps p to q across that plane.
    Weights are ``exp(-SFD)`` so that the most coherent intrinsic
    correspondences carry the most vote.
    """
    normals = []
    weights = []

    for i, j, sfd in pairs:
        diff = points[i] - points[j]
        d = float(np.linalg.norm(diff))
        if d < 1e-9:
            continue
        n_hat = diff / d

        midpoint = 0.5 * (points[i] + points[j])
        offset = float(abs(n_hat @ (midpoint - centroid)))
        scale = max(d, float(np.linalg.norm(midpoint - centroid)), 1e-12)
        if offset / scale > midpoint_tol:
            continue

        normals.append(_canonicalize_hemisphere(n_hat))
        weights.append(np.exp(-sfd))

    if not normals:
        return []

    normals = np.asarray(normals)
    weights = np.asarray(weights)
    cos_thr = np.cos(np.deg2rad(angular_threshold_deg))

    clusters: list[dict] = []
    remaining = np.ones(len(normals), dtype=bool)

    while remaining.any():
        rem_idx = np.where(remaining)[0]
        # Score each remaining normal by the weighted support within the cone.
        rem_normals = normals[rem_idx]
        # |cos| because n and -n represent the same plane.
        cos_mat = np.abs(rem_normals @ rem_normals.T)
        masks = cos_mat > cos_thr
        scores = (masks * weights[rem_idx][None, :]).sum(axis=1)
        best_local = int(np.argmax(scores))
        seed = rem_normals[best_local]

        cos_to_seed = np.abs(normals @ seed)
        support_mask = remaining & (cos_to_seed > cos_thr)
        support_idx = np.where(support_mask)[0]
        if len(support_idx) == 0:
            break

        aligned = normals[support_idx].copy()
        flip = (aligned @ seed) < 0
        aligned[flip] = -aligned[flip]
        avg = np.average(aligned, axis=0, weights=weights[support_idx])
        avg /= max(np.linalg.norm(avg), 1e-12)
        avg = _canonicalize_hemisphere(avg)

        clusters.append({
            "normal": avg,
            "score": float(weights[support_idx].sum()),
            "n_pairs": int(len(support_idx)),
        })
        remaining[support_idx] = False

    clusters.sort(key=lambda c: c["score"], reverse=True)
    return clusters


# ---------------------------------------------------------------------------
# Step 5: extrinsic verification (Mitra-style reflection-distance score)
# ---------------------------------------------------------------------------

def verify_plane(
    points: np.ndarray,
    normal: np.ndarray,
    plane_point: np.ndarray,
    threshold: float | None = None,
) -> tuple[float, float]:
    """Return (support fraction, mean reflection distance) for a plane."""
    offsets = points - plane_point
    proj = offsets @ normal
    reflected = points - 2.0 * proj[:, None] * normal

    tree = cKDTree(points)
    dists, _ = tree.query(reflected, k=1)

    if threshold is None:
        # Twice the mean nearest-neighbour spacing of the cloud.
        nn_d, _ = tree.query(points, k=2)
        threshold = 2.0 * float(nn_d[:, 1].mean())

    support = float((dists < threshold).mean())
    mean_dist = float(dists.mean())
    return support, mean_dist


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------

def detect_symmetries(
    points: np.ndarray,
    n_eigs: int = 100,
    k_neighbors: int = 10,
    bandwidth_scale: float = 2.0,
    epsilon_repeated: float = 0.05,
    n_gisifs: int = 15,
    k_candidates: int = 5,
    radial_tol: float = 0.1,
    angular_threshold_deg: float = 15.0,
    midpoint_tol: float = 0.05,
    max_symmetries: int | None = 3,
    verify: bool = True,
    min_support: float = 0.3,
) -> list[dict]:
    """End-to-end reflective symmetry detection on a 3D point cloud.

    Parameters
    ----------
    points : (n, 3) array of points.
    n_eigs : number of smallest eigenpairs of the Laplace-Beltrami to compute.
    k_neighbors : kNN size used to build the point-cloud Laplacian.
    bandwidth_scale : scales the heat-kernel bandwidth (see
        ``build_pointcloud_laplacian``).
    epsilon_repeated : relative gap below which consecutive eigenvalues are
        grouped as repeated.
    n_gisifs : number of GISIF groups kept to build the SFE (Wang 2014
        recommends ~15).
    k_candidates : per-point nearest neighbours in SFE space to consider as
        candidate symmetric partners.
    radial_tol : reject pairs whose distances to the centroid disagree by
        more than this relative tolerance.
    angular_threshold_deg : angular cone size for clustering plane normals.
    midpoint_tol : relative tolerance for the pair midpoint lying on the
        candidate plane through the centroid.
    max_symmetries : cap on the number of returned planes (None for no cap).
    verify : whether to score each plane by reflection distance and drop
        those below ``min_support``.

    Returns
    -------
    A list of dicts (sorted by score), each with keys:
        ``normal`` : (3,) unit normal of the reflective plane.
        ``point``  : (3,) point on the plane (the object centroid).
        ``score``  : aggregated vote weight from supporting correspondences.
        ``support``: fraction of reflected points whose nearest original
                     point is within the spacing threshold (only if
                     ``verify=True``).
        ``mean_reflection_distance``: only if ``verify=True``.
        ``n_pairs``: number of pair votes supporting this normal.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected (n, 3) points, got {points.shape}")

    centroid = points.mean(axis=0)

    L, M = build_pointcloud_laplacian(
        points, k_neighbors=k_neighbors, bandwidth_scale=bandwidth_scale
    )
    eigvals, eigvecs = compute_eigendecomposition(L, M, n_eigs=n_eigs)

    groups = group_repeated_eigenvalues(eigvals, epsilon=epsilon_repeated)
    groups = groups[:n_gisifs]
    if not groups:
        return []

    gisifs = compute_gisifs(eigvecs, groups)
    sfe = normalize_gisifs(gisifs)

    pairs = find_symmetric_candidates(
        points, sfe, centroid,
        k_candidates=k_candidates, radial_tol=radial_tol,
    )
    clusters = cluster_planes(
        points, pairs, centroid,
        angular_threshold_deg=angular_threshold_deg,
        midpoint_tol=midpoint_tol,
    )

    if verify:
        verified = []
        for c in clusters:
            support, mean_d = verify_plane(points, c["normal"], centroid)
            if support >= min_support:
                c2 = dict(c)
                c2["support"] = support
                c2["mean_reflection_distance"] = mean_d
                verified.append(c2)
        # Re-sort by extrinsic support, then by intrinsic vote weight.
        verified.sort(key=lambda c: (c["support"], c["score"]), reverse=True)
        clusters = verified

    for c in clusters:
        c["point"] = centroid

    if max_symmetries is not None:
        clusters = clusters[:max_symmetries]
    return clusters


if __name__ == "__main__":
    # Smoke test: a noisy unit cube has three orthogonal reflective planes.
    rng = np.random.default_rng(0)
    n = 2000
    box = rng.uniform(-1.0, 1.0, size=(n, 3))
    box += 0.005 * rng.standard_normal(box.shape)

    syms = detect_symmetries(box, max_symmetries=3)
    print(f"Found {len(syms)} reflective planes:")
    for k, s in enumerate(syms):
        print(
            f"  [{k}] n=({s['normal'][0]:+.3f}, {s['normal'][1]:+.3f}, "
            f"{s['normal'][2]:+.3f})  "
            f"score={s['score']:.2f}  pairs={s['n_pairs']}  "
            f"support={s.get('support', float('nan')):.3f}"
        )
