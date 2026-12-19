"""Plane geometry with the conventions of evaluation/eval_unified.py."""
import numpy as np


def to_nd(n, p):
    """Plane (unit normal n, point p) -> [nx, ny, nz, d] with n.x + d = 0."""
    n = np.asarray(n, float)
    n = n / max(np.linalg.norm(n), 1e-12)
    return np.array([*n, -float(np.dot(p, n))])


def plane_dist(a, b):
    """Distance e between two planes in [n, d] form, invariant to the sign of the normal."""
    return min(np.linalg.norm(a - b), np.linalg.norm(a + b))


def filter_merge(planes, conf=None, top_k=None, merge=0.05):
    """Same pre-processing as the evaluation: confidence cut (c >= conf), first top_k
    planes in file order, near-duplicate merging (e < merge) in file order.
    planes: [(n, p, conf)] -> list of (nd, conf, (n, p))."""
    raw = list(planes)
    if top_k:
        raw = raw[:top_k]
    kept = []
    for n, p, c in raw:
        if conf is not None and c < conf:
            continue
        q = to_nd(n, p)
        if merge is None or all(plane_dist(q, k[0]) > merge for k in kept):
            kept.append((q, c, (n, p)))
    return kept


def match_to_gt(pred_nd, gt_nd):
    """Error e of each predicted plane to its closest ground-truth plane (inf if no GT)."""
    if not gt_nd:
        return [np.inf] * len(pred_nd)
    return [min(plane_dist(q, g) for g in gt_nd) for q in pred_nd]
