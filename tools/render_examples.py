#!/usr/bin/env python3
"""
Polyscope renderings of ShapeNet / Symmetria objects with their ground-truth
reflective planes, and diagnosis of ground-truth annotation errors.

Data layout (same as the evaluation scripts):
    <root>/<class>/<name>.xz          plain-text "x y z" per line (lzma)
    <root>/<class>/<name>-sym.txt     "<n>\\n plane nx ny nz px py pz" per line

Modes
-----
catalog   List every object with its number of GT planes and the reflection
          error of each plane (CSV). Use it to choose the objects to render.

render    Render the given objects: point cloud + GT planes (one color per
          plane). One PNG per object (transparent background), plus an
          optional grid.

errors    For each GT plane, reflect the cloud across it and measure how well
          the reflection matches the cloud (symmetric Chamfer distance, in
          units of the bounding-box diagonal). The plane is then refined by a
          symmetric ICP started from the annotation. Writes a CSV with a
          tentative label per plane:
              shifted     refinement fixes it with a small rotation (< --angle)
              misaligned  refinement fixes it but rotates the normal
              asymmetric  no nearby plane explains the shape
          and renders the selected (or the worst) objects: cloud in gray,
          reflected cloud in red, annotated plane in red, refined plane in
          green (only if it is an actual symmetry).

Examples
--------
# 1) catalogs to choose objects
python render_examples.py catalog --root /data/Datasets/ShapeNet850 --csv shapenet_catalog.csv
python render_examples.py catalog --root /data/Datasets/Symmetria/Sym-Easy-10K --csv symmetria_catalog.csv

# 2) dataset examples with GT planes
python render_examples.py render --root /data/Datasets/ShapeNet850 --out fig_shapenet \\
    --objects airplane/xxxx chair/yyyy table/zzzz car/wwww --grid shapenet_examples.png
python render_examples.py render --root /data/Datasets/Symmetria/Sym-Easy-10K --out fig_symmetria \\
    --random 8 --seed 0 --grid symmetria_examples.png

# 3) annotation errors in the original 1,000-object ShapeNet set,
#    restricted to the 150 objects removed by the curation (--exclude)
python render_examples.py errors --root /data/Datasets/ShapeNet1000 \\
    --exclude /data/Datasets/ShapeNet850 --csv gt_errors.csv --out fig_errors --top 12

Headless servers: add --backend openGL3_egl (default: auto).
Python 3.9 compatible.
"""
import argparse
import csv
import glob
import lzma
import os
import os.path as osp
import random
import sys

import numpy as np
from scipy.spatial import cKDTree


# --------------------------------------------------------------------------- I/O
def load_xz(path):
    with lzma.open(path, "rb") as f:
        return np.loadtxt(f)[:, :3].astype(np.float64)


def read_gt(path):
    """Returns list of (unit normal, point on plane)."""
    planes = []
    if not osp.exists(path):
        return planes
    with open(path) as f:
        n = int(f.readline().strip())
        for _ in range(n):
            tok = f.readline().split()
            if not tok or tok[0] != "plane":
                continue
            v = np.array(list(map(float, tok[1:7])))
            nrm = v[:3] / (np.linalg.norm(v[:3]) + 1e-12)
            planes.append((nrm, v[3:6]))
    return planes


def list_objects(root):
    files = sorted(glob.glob(osp.join(root, "**", "*.xz"), recursive=True))
    out = []
    for f in files:
        name = osp.basename(f)[:-3]
        cls = osp.basename(osp.dirname(f))
        out.append((cls, name, f, osp.join(osp.dirname(f), name + "-sym.txt")))
    return out


def normalize(X):
    """Centre at the bbox centre and scale the bbox diagonal to 1."""
    lo, hi = X.min(0), X.max(0)
    c = (lo + hi) / 2
    s = float(np.linalg.norm(hi - lo)) or 1.0
    return (X - c) / s, c, s


def to_nd(normal, point):
    return normal, -float(np.dot(normal, point))


# ----------------------------------------------------------------- geometry
def reflect(X, n, d):
    return X - 2.0 * (X @ n + d)[:, None] * n[None, :]


def chamfer(X, Y, tx=None, ty=None):
    """Symmetric Chamfer distance (mean NN distance, both directions)."""
    tx = tx or cKDTree(X)
    ty = ty or cKDTree(Y)
    return 0.5 * (ty.query(X)[0].mean() + tx.query(Y)[0].mean())


def reflection_error(X, n, d, tree=None):
    tree = tree or cKDTree(X)
    return chamfer(X, reflect(X, n, d), tx=tree)


def refine_plane(X, n, d, iters=40, trim=0.8, tree=None):
    """Symmetric ICP: pair each point with the nearest neighbour of its
    reflection, re-estimate the plane from the pairs, repeat."""
    tree = tree or cKDTree(X)
    n, d = n.copy(), float(d)
    for _ in range(iters):
        dist, j = tree.query(reflect(X, n, d))
        keep = dist <= np.quantile(dist, trim)
        A, B = X[keep], X[j[keep]]
        D = A - B
        D[(D @ n) < 0] *= -1                      # orient the pair vectors
        w = np.linalg.eigh(D.T @ D)[1][:, -1]     # dominant direction
        n_new = w if w @ n >= 0 else -w
        d_new = -float(((A + B) / 2 @ n_new).mean())
        if np.linalg.norm(n_new - n) < 1e-7 and abs(d_new - d) < 1e-7:
            n, d = n_new, d_new
            break
        n, d = n_new, d_new
    return n, d


def subsample(X, k, rng):
    return X if len(X) <= k else X[rng.choice(len(X), k, replace=False)]


def plane_quad(n, d, X, margin=1.15):
    """Square patch of the plane covering the projection of the cloud."""
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = X.mean(0)
    c = c - (c @ n + d) * n                       # centre projected on the plane
    pu, pv = (X - c) @ u, (X - c) @ v
    hu = margin * max(abs(pu.min()), abs(pu.max()))
    hv = margin * max(abs(pv.min()), abs(pv.max()))
    V = np.array([c - hu * u - hv * v, c + hu * u - hv * v,
                  c + hu * u + hv * v, c - hu * u + hv * v])
    F = np.array([[0, 1, 2], [0, 2, 3]])
    return V, F


# ----------------------------------------------------------------- rendering
PLANE_COLORS = [(0.84, 0.15, 0.16), (0.12, 0.47, 0.71), (0.17, 0.63, 0.17),
                (1.00, 0.50, 0.05), (0.58, 0.40, 0.74), (0.55, 0.34, 0.29),
                (0.89, 0.47, 0.76), (0.50, 0.50, 0.50), (0.74, 0.74, 0.13),
                (0.09, 0.75, 0.81), (0.35, 0.35, 0.75), (0.75, 0.35, 0.35)]
POINT_COLOR = (0.62, 0.66, 0.72)
REFLECT_COLOR = (0.85, 0.20, 0.18)
REFINED_COLOR = (0.15, 0.62, 0.25)


class Renderer:
    def __init__(self, args):
        import polyscope as ps
        self.ps, self.args = ps, args
        if args.backend != "auto":
            ps.set_allow_headless_backends(True)
            ps.init(args.backend)
        else:
            ps.set_allow_headless_backends(True)
            ps.init()
        ps.set_window_size(args.size, args.size)
        ps.set_up_dir(args.up)
        ps.set_front_dir(args.front)
        ps.set_ground_plane_mode("shadow_only" if args.shadow else "none")
        ps.set_transparency_mode("pretty")
        ps.set_SSAA_factor(args.ssaa)
        ps.set_background_color((1.0, 1.0, 1.0))

    def clear(self):
        self.ps.remove_all_structures()

    def points(self, name, X, color, radius):
        pc = self.ps.register_point_cloud(name, X, color=color,
                                          material=self.args.material)
        pc.set_radius(radius, relative=True)

    def plane(self, name, n, d, X, color, transparency):
        V, F = plane_quad(n, d, X)
        m = self.ps.register_surface_mesh(name, V, F, color=color,
                                          transparency=transparency,
                                          edge_width=1.0, edge_color=color,
                                          material="flat")
        m.set_back_face_policy("identical")

    def shot(self, path):
        a = self.args
        cam = np.array(a.view, float)
        cam = cam / np.linalg.norm(cam) * a.distance
        self.ps.look_at(tuple(cam), (0.0, 0.0, 0.0))
        os.makedirs(osp.dirname(path) or ".", exist_ok=True)
        self.ps.screenshot(path, transparent_bg=a.transparent)


def make_grid(paths, titles, out, ncols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    nrows = int(np.ceil(len(paths) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.9 * nrows))
    axs = np.atleast_1d(axs).ravel()
    for ax in axs:
        ax.axis("off")
    for ax, p, t in zip(axs, paths, titles):
        img = mpimg.imread(p)
        if img.shape[-1] == 4:                       # crop transparent margin
            ys, xs = np.where(img[..., 3] > 0.01)
            if len(ys):
                pad = 4
                img = img[max(ys.min() - pad, 0):ys.max() + pad,
                          max(xs.min() - pad, 0):xs.max() + pad]
        ax.imshow(img)
        ax.set_title(t, fontsize=9)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("grid written to", out)


# --------------------------------------------------------------------- modes
def select(objs, args):
    if args.objects:
        idx = {f"{c}/{n}": o for o in objs for (c, n) in [(o[0], o[1])]}
        miss = [k for k in args.objects if k not in idx]
        if miss:
            sys.exit(f"objects not found: {miss[:5]}")
        return [idx[k] for k in args.objects]
    if args.random:
        return sorted(random.Random(args.seed).sample(objs, min(args.random, len(objs))))
    return objs


def mode_catalog(args):
    objs = list_objects(args.root)
    rng = np.random.default_rng(0)
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object", "n_points", "n_planes", "max_reflection_error"])
        for cls, name, xz, gt in objs:
            planes = read_gt(gt)
            Xo = load_xz(xz)
            Xn, c, s = normalize(Xo)
            Xs = subsample(Xn, args.max_eval, rng)
            tree = cKDTree(Xs)
            errs = [reflection_error(Xs, nrm, -(nrm @ ((p - c) / s)), tree)
                    for nrm, p in planes]
            w.writerow([f"{cls}/{name}", len(Xo), len(planes),
                        f"{max(errs):.5f}" if errs else ""])
    print(f"{len(objs)} objects written to {args.csv}")


def mode_render(args):
    objs = select(list_objects(args.root), args)
    R = Renderer(args)
    rng = np.random.default_rng(args.seed)
    paths, titles = [], []
    for cls, name, xz, gt in objs:
        X, c, s = normalize(load_xz(xz))
        Xr = subsample(X, args.max_points, rng)
        planes = read_gt(gt)
        R.clear()
        R.points("cloud", Xr, POINT_COLOR, args.radius)
        tr = args.plane_alpha if len(planes) <= 4 else args.plane_alpha_many
        for i, (nrm, p) in enumerate(planes):
            nn, dd = to_nd(nrm, (p - c) / s)
            R.plane(f"gt{i}", nn, dd, Xr, PLANE_COLORS[i % len(PLANE_COLORS)], tr)
        out = osp.join(args.out, cls, name + ".png")
        R.shot(out)
        paths.append(out)
        titles.append(f"{cls} ({len(planes)} plane{'s' if len(planes) != 1 else ''})")
        print(out, len(planes), "planes")
    if args.grid:
        make_grid(paths, titles, args.grid, args.ncols)


def mode_errors(args):
    objs = list_objects(args.root)
    if args.exclude:
        kept = {(c, n) for c, n, _, _ in list_objects(args.exclude)}
        objs = [o for o in objs if (o[0], o[1]) not in kept]
        print(f"{len(objs)} objects not in {args.exclude}")
    rng = np.random.default_rng(args.seed)
    rows = []
    for cls, name, xz, gt in objs:
        X, c, s = normalize(load_xz(xz))
        Xs = subsample(X, args.max_eval, rng)
        tree = cKDTree(Xs)
        for i, (nrm, p) in enumerate(read_gt(gt)):
            n0, d0 = to_nd(nrm, (p - c) / s)
            e0 = reflection_error(Xs, n0, d0, tree)
            n1, d1 = refine_plane(Xs, n0, d0, tree=tree)
            e1 = reflection_error(Xs, n1, d1, tree)
            ang = np.degrees(np.arccos(np.clip(abs(n0 @ n1), 0, 1)))
            off = abs(d1 - np.sign(n0 @ n1) * d0)
            if e1 > args.good:
                label = "asymmetric"
            elif e0 <= args.good:
                label = "ok"
            elif ang < args.angle:
                label = "shifted"
            else:
                label = "misaligned"
            rows.append(dict(object=f"{cls}/{name}", plane=i, err_gt=e0,
                             err_refined=e1, angle_deg=ang, offset=off,
                             label=label, n=n0, d=d0, n1=n1, d1=d1, xz=xz))
    rows.sort(key=lambda r: -r["err_gt"])
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object", "plane", "err_gt", "err_refined", "angle_deg",
                    "offset", "label"])
        for r in rows:
            w.writerow([r["object"], r["plane"], f"{r['err_gt']:.5f}",
                        f"{r['err_refined']:.5f}", f"{r['angle_deg']:.1f}",
                        f"{r['offset']:.4f}", r["label"]])
    counts = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    print(f"{len(rows)} planes written to {args.csv}: {counts}")

    # objects to render: explicit list, or the worst planes
    if args.objects:
        sel = [r for r in rows if r["object"] in set(args.objects)]
    else:
        sel = [r for r in rows if r["label"] != "ok"][:args.top]
    if not sel:
        return
    R = Renderer(args)
    paths, titles = [], []
    for r in sel:
        X, _, _ = normalize(load_xz(r["xz"]))
        Xr = subsample(X, args.max_points, rng)
        R.clear()
        R.points("cloud", Xr, POINT_COLOR, args.radius)
        R.points("reflected", reflect(Xr, r["n"], r["d"]), REFLECT_COLOR,
                 args.radius * 0.8)
        R.plane("annotated", r["n"], r["d"], Xr, REFLECT_COLOR, args.plane_alpha)
        if r["label"] in ("shifted", "misaligned"):
            R.plane("refined", r["n1"], r["d1"], Xr, REFINED_COLOR, args.plane_alpha)
        cls, name = r["object"].split("/", 1)
        out = osp.join(args.out, cls, f"{name}_p{r['plane']}.png")
        R.shot(out)
        paths.append(out)
        titles.append(f"{r['label']}  (CD {r['err_gt']:.3f} → {r['err_refined']:.3f})")
        print(out, r["label"])
    if args.grid:
        make_grid(paths, titles, args.grid, args.ncols)


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["catalog", "render", "errors"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="renders")
    ap.add_argument("--csv", default="catalog.csv")
    ap.add_argument("--objects", nargs="+", default=None, help="class/name ...")
    ap.add_argument("--random", type=int, default=0, help="render N random objects")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", default=None,
                    help="errors: skip objects present in this root (e.g. the 850 kept)")
    ap.add_argument("--top", type=int, default=12, help="errors: render the N worst planes")
    ap.add_argument("--good", type=float, default=0.01,
                    help="errors: reflection error (fraction of the bbox diagonal) "
                         "below which a plane is considered a symmetry")
    ap.add_argument("--angle", type=float, default=5.0,
                    help="errors: max rotation (deg) to call a plane 'shifted'")
    ap.add_argument("--grid", default=None, help="also compose a grid PNG")
    ap.add_argument("--ncols", type=int, default=4)
    # appearance
    ap.add_argument("--view", type=float, nargs=3, default=[1.6, 1.0, 2.2],
                    help="camera direction (looking at the origin)")
    ap.add_argument("--distance", type=float, default=1.9)
    ap.add_argument("--up", default="y_up")
    ap.add_argument("--front", default="z_front")
    ap.add_argument("--size", type=int, default=1200)
    ap.add_argument("--ssaa", type=int, default=2)
    ap.add_argument("--radius", type=float, default=0.0035)
    ap.add_argument("--max_points", type=int, default=6000)
    ap.add_argument("--max_eval", type=int, default=5000)
    ap.add_argument("--plane_alpha", type=float, default=0.45)
    ap.add_argument("--plane_alpha_many", type=float, default=0.22,
                    help="plane opacity when an object has more than 4 planes")
    ap.add_argument("--material", default="clay")
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--transparent", action="store_true", default=True)
    ap.add_argument("--backend", default="auto",
                    help="polyscope backend, e.g. openGL3_egl on headless servers")
    args = ap.parse_args()
    {"catalog": mode_catalog, "render": mode_render, "errors": mode_errors}[args.mode](args)


if __name__ == "__main__":
    main()
