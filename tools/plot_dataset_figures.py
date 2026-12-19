#!/usr/bin/env python3
"""
Figures of Section 4: examples of ShapeNet and Symmetria with their
ground-truth planes, and one ShapeNet object with an annotation error.

Same rendering settings as plot_shape.py (unit-sphere normalization,
y up, camera at (2, 2, 2), white background, shadow on the ground, points in
(97, 149, 243), planes with transparency 0.8).

  * ShapeNet: each object is rotated so that one of its GT planes becomes the
    plane x = 0 (the objects of the benchmark are randomly rotated).
  * Symmetria: rendered as they are.
  * Error: the annotated (wrong) plane in red and the actual symmetry plane
    of the object in green; the object is aligned so that the actual plane is
    x = 0.

Edit the CONFIG block below and run:
    python plot_dataset_figures.py                # saves PNGs in figs_dataset/
    python plot_dataset_figures.py --show         # opens each object in the viewer
    python plot_dataset_figures.py --only error   # shapenet | symmetria | error

Python 3.9 compatible.
"""
import argparse
import lzma
import os
import os.path as osp

import numpy as np
import polyscope as ps
from scipy.spatial import cKDTree

# =============================================================================
# CONFIG
# =============================================================================
# (geometry file, GT file, index of the GT plane aligned to x = 0, roll in deg)
# The roll rotates the object about the x axis (keeps the plane at x = 0):
# use 90 / 180 / 270 if an object appears lying down or upside down.
SHAPENET = [
    ("/data/Datasets/ShapeNet850/airplane/XXXX.xz", "/data/Datasets/ShapeNet850/airplane/XXXX-sym.txt", 0, 0),
    ("/data/Datasets/ShapeNet850/chair/XXXX.xz",    "/data/Datasets/ShapeNet850/chair/XXXX-sym.txt",    0, 0),
    ("/data/Datasets/ShapeNet850/table/XXXX.xz",    "/data/Datasets/ShapeNet850/table/XXXX-sym.txt",    0, 0),
]
# (geometry file, GT file)
SYMMETRIA = [
    ("/data/Datasets/Symmetria/Sym-Easy-10K/CLASS/XXXX.xz", "/data/Datasets/Symmetria/Sym-Easy-10K/CLASS/XXXX-sym.txt"),
    ("/data/Datasets/Symmetria/Sym-Easy-10K/CLASS/XXXX.xz", "/data/Datasets/Symmetria/Sym-Easy-10K/CLASS/XXXX-sym.txt"),
    ("/data/Datasets/Symmetria/Sym-Easy-10K/CLASS/XXXX.xz", "/data/Datasets/Symmetria/Sym-Easy-10K/CLASS/XXXX-sym.txt"),
]
# (geometry file (.obj or .xz), GT file, index of the wrong GT plane, roll in deg)
ERROR = ("/data/ShapeNet1000/367fbaea8743ec1cc98452c8fce6b43.obj",
         "/data/ShapeNet1000/367fbaea8743ec1cc98452c8fce6b43.txt", 0, 0)

POINT_COLOR = (97 / 255, 149 / 255, 243 / 255)
PLANE_TRANSPARENCY = 0.8
WRONG_COLOR = (0.85, 0.15, 0.15)
RIGHT_COLOR = (0.20, 0.65, 0.30)
N_SAMPLES_OBJ = 10000          # points sampled on .obj meshes (for the search)


# =============================================================================
# I/O
# =============================================================================
def load_xz(path):
    with lzma.open(path, "rb") as f:
        return np.loadtxt(f)[:, :3]


def load_obj(path):
    try:
        import trimesh
        m = trimesh.load(path, force="mesh")
        return np.asarray(m.vertices, float), np.asarray(m.faces, int)
    except ImportError:
        V, F = [], []
        with open(path, errors="ignore") as f:
            for line in f:
                if line.startswith("v "):
                    V.append([float(t) for t in line.split()[1:4]])
                elif line.startswith("f "):
                    idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                    F += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
        return np.asarray(V, float), np.asarray(F, int)


def sample_mesh(V, F, n, seed=0):
    rng = np.random.default_rng(seed)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    t = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
    return (1 - r1) * A[t] + r1 * (1 - r2) * B[t] + r1 * r2 * C[t]


def load_shape(path):
    """Returns (points, faces or None)."""
    if path.lower().endswith(".obj"):
        return load_obj(path)
    if path.endswith(".xz"):
        return load_xz(path), None
    return np.loadtxt(path)[:, :3], None


def read_planes(path):
    """GT planes as (unit normal, point). Lines 'plane nx ny nz px py pz',
    'nx ny nz px py pz' or 'a b c d'; an optional first line with the count."""
    planes = []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if tok and tok[0] == "plane":
                tok = tok[1:]
            try:
                v = np.array([float(t) for t in tok])
            except ValueError:
                continue
            if len(v) >= 6:
                n, p = v[:3], v[3:6]
            elif len(v) == 4:
                n = v[:3]
                p = -v[3] * n / (n @ n)
            else:
                continue
            planes.append((n / np.linalg.norm(n), p))
    return planes


# =============================================================================
# Geometry
# =============================================================================
def normalize(X):
    """As plot_shape.py --normalize: centroid at the origin, unit sphere."""
    c = X.mean(0)
    s = np.linalg.norm(X - c, axis=1).max()
    return c, s


def align_to_x0(X, n, p, roll_deg=0.0, second_normal=None):
    """Rigid motion (R, t) with x' = R (x - t) that maps the plane (n, p) to
    x = 0. The in-plane orientation uses a second GT plane if available
    (its normal becomes z), otherwise the main direction of the object
    inside the plane (becomes y); then an optional roll about x."""
    n = n / np.linalg.norm(n)
    if second_normal is not None and abs(second_normal @ n) < 0.9:
        z = second_normal - (second_normal @ n) * n
        z /= np.linalg.norm(z)
        y = np.cross(z, n)
    else:
        P = X - np.outer((X - p) @ n, n)
        P = P - P.mean(0)
        y = np.linalg.eigh(P.T @ P)[1][:, -1]
        y = y - (y @ n) * n
        y /= np.linalg.norm(y)
        z = np.cross(n, y)
    R = np.stack([n, y, z])
    if roll_deg:
        a = np.radians(roll_deg)
        Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        R = Rx @ R
    # translation: plane to x = 0, object centred in y and z
    t = p.copy()
    m = (X - t) @ R.T
    t = t + R[1] * m[:, 1].mean() + R[2] * m[:, 2].mean()
    return R, t


def transform_plane(n, p, R, t):
    return R @ n, R @ (p - t)


def reflect(X, n, d):
    return X - 2.0 * (X @ n + d)[:, None] * n[None, :]


def refl_error(X, n, d, tree):
    return tree.query(reflect(X, n, d))[0].mean()


def refine(X, n, d, tree, iters=40, trim=0.8):
    for _ in range(iters):
        dist, j = tree.query(reflect(X, n, d))
        keep = dist <= np.quantile(dist, trim)
        A, B = X[keep], X[j[keep]]
        D = A - B
        D[(D @ n) < 0] *= -1
        w = np.linalg.eigh(D.T @ D)[1][:, -1]
        n = w if w @ n >= 0 else -w
        d = -float(((A + B) / 2 @ n).mean())
    return n, d


def best_symmetry(X, n0, p0, n_dirs=150, n_refine=6):
    """Actual symmetry plane of X: refined from the annotation, from the
    annotated normal through the centroid, and from the best of n_dirs
    normals through the centroid. Returns (normal, point)."""
    tree = cKDTree(X)
    c = X.mean(0)
    starts = [(n0, -n0 @ p0), (n0, -n0 @ c)]
    i = np.arange(n_dirs) + 0.5
    z, phi = i / n_dirs, np.pi * (1 + 5 ** 0.5) * i
    dirs = np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)
    errs = [refl_error(X, u, -u @ c, tree) for u in dirs]
    starts += [(dirs[k], -dirs[k] @ c) for k in np.argsort(errs)[:n_refine]]
    best = min((refine(X, n, d, tree) for n, d in starts),
               key=lambda nd: refl_error(X, nd[0], nd[1], tree))
    n, d = best
    return n, -d * n


def plane_mesh(n, p, size=1.2):
    """Square patch centred at the projection of the origin on the plane
    (equivalent to SymmetryPlane.coords / trianglesBase in plot_shape.py)."""
    a = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, a); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = p - (p @ n) * n                       # closest point of the plane to the origin
    h = size / 2
    V = np.array([c - h * u - h * v, c + h * u - h * v, c + h * u + h * v, c - h * u + h * v])
    return V, np.array([[0, 1, 2], [0, 2, 3]])


# =============================================================================
# Rendering
# =============================================================================
def setup(args):
    if args.backend:
        ps.set_allow_headless_backends(True)
        ps.init(args.backend)
    else:
        ps.init()
    ps.set_up_dir("y_up")
    ps.set_background_color((1, 1, 1))
    ps.set_ground_plane_mode("shadow_only")
    ps.set_transparency_mode("pretty")
    ps.set_window_size(args.size, args.size)


def draw(X, F, planes, out, args):
    """planes: list of (normal, point, color or None)."""
    ps.remove_all_structures()
    if F is not None:
        ps.register_surface_mesh("mesh", X, F, color=POINT_COLOR)
    else:
        ps.register_point_cloud("PC", X, color=POINT_COLOR)
    for i, (n, p, col) in enumerate(planes):
        V, T = plane_mesh(n, p, args.plane_size)
        m = ps.register_surface_mesh(f"sym_plane_{i}", V, T, color=col)
        m.set_transparency(PLANE_TRANSPARENCY)
        m.set_back_face_policy("identical")
    ps.look_at((2.0, 2.0, 2.0), (0.0, 0.0, 0.0))
    if args.show:
        ps.show()
    else:
        os.makedirs(osp.dirname(out), exist_ok=True)
        ps.screenshot(out, transparent_bg=True)
        print("saved", out)


def figure_shapenet(args):
    for k, (geom, gt, idx, roll) in enumerate(SHAPENET):
        X, F = load_shape(geom)
        c, s = normalize(X)
        X = (X - c) / s
        planes = [(n, (p - c) / s) for n, p in read_planes(gt)]
        n0, p0 = planes[idx]
        other = next((n for j, (n, _) in enumerate(planes) if j != idx), None)
        R, t = align_to_x0(X, n0, p0, roll, other)
        X = (X - t) @ R.T
        planes = [transform_plane(n, p, R, t) + (None,) for n, p in planes]
        draw(X, F, planes, osp.join(args.out, f"shapenet_{k}.png"), args)


def figure_symmetria(args):
    for k, (geom, gt) in enumerate(SYMMETRIA):
        X, F = load_shape(geom)
        c, s = normalize(X)
        X = (X - c) / s
        planes = [(n, (p - c) / s, None) for n, p in read_planes(gt)]
        draw(X, F, planes, osp.join(args.out, f"symmetria_{k}.png"), args)


def figure_error(args):
    geom, gt, idx, roll = ERROR
    V, F = load_shape(geom)
    c, s = normalize(V)
    V = (V - c) / s
    n_gt, p_gt = read_planes(gt)[idx]
    p_gt = (p_gt - c) / s
    pts = sample_mesh(V, F, N_SAMPLES_OBJ) if F is not None else V
    n_ok, p_ok = best_symmetry(pts, n_gt, p_gt)
    tree = cKDTree(pts)
    h = tree.query(pts, k=2)[0][:, 1].mean()             # point spacing
    e_gt = refl_error(pts, n_gt, -n_gt @ p_gt, tree) / h
    e_ok = refl_error(pts, n_ok, -n_ok @ p_ok, tree) / h
    ang = np.degrees(np.arccos(min(1.0, abs(n_gt @ n_ok))))
    print(f"reflection error (in point spacings): annotated {e_gt:.1f}, actual {e_ok:.1f}; "
          f"angle between planes {ang:.1f} deg")
    R, t = align_to_x0(pts, n_ok, p_ok, roll)              # actual plane -> x = 0
    V = (V - t) @ R.T
    planes = [transform_plane(n_gt, p_gt, R, t) + (WRONG_COLOR,)]
    if not args.no_actual:
        planes.append(transform_plane(n_ok, p_ok, R, t) + (RIGHT_COLOR,))
    draw(V, F, planes, osp.join(args.out, "shapenet_error.png"), args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["shapenet", "symmetria", "error"], default=None)
    ap.add_argument("--out", default="figs_dataset")
    ap.add_argument("--show", action="store_true", help="open the viewer instead of saving")
    ap.add_argument("--no_actual", action="store_true",
                    help="error figure: do not draw the actual symmetry plane")
    ap.add_argument("--plane_size", type=float, default=1.2)
    ap.add_argument("--size", type=int, default=1200, help="window size (pixels)")
    ap.add_argument("--backend", default=None, help="e.g. openGL3_egl on a headless server")
    args = ap.parse_args()
    setup(args)
    if args.only in (None, "shapenet"):
        figure_shapenet(args)
    if args.only in (None, "symmetria"):
        figure_symmetria(args)
    if args.only in (None, "error"):
        figure_error(args)


if __name__ == "__main__":
    main()
