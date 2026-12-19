#!/usr/bin/env python3
"""
Viewer: a point cloud with its ground-truth symmetries and/or the planes predicted by
one or more methods.

Outputs
  --html FILE   interactive page (rotate, zoom, hover a plane to see its confidence and
                its error e to the closest ground-truth plane; a menu shows the ground
                truth alone, each method against the ground truth, or everything)
  --png FILE    static figure: one panel for the ground truth and one per method;
                with several objects, one row per object
  --polyscope   interactive desktop window (needs `pip install polyscope`)
Without any of them, writes view_<object>.html in the current folder.

Predicted planes are shown after the same pre-processing as the evaluation (confidence
threshold, top-k, near-duplicate merging, e < 0.05); a plane is drawn with a solid edge
when its error e to the closest ground-truth plane is at most --tol (default 0.05, the
first tolerance of T_std) and with a red dashed edge otherwise.

Examples
  # one object of the released benchmark, all six methods with the paper's settings
  python tools/view_symmetry.py --preset shapenet850 --object todo/<name> --html v.html
  python tools/view_symmetry.py --preset symmetria_test --object citrus/<name> \
      --methods Zero-shot E3Sym --png v.png
  # a grid of 6 random objects
  python tools/view_symmetry.py --preset symmetria_test --random 6 --png grid.png
  # any cloud and any prediction files
  python tools/view_symmetry.py --cloud obj.xz --gt obj-sym.txt \
      --pred "Mine=out/obj.sym,conf=0.9" --html v.html
"""
import argparse
import glob
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from symbench import read_cloud, read_symmetries, find_prediction, filter_merge, to_nd, match_to_gt  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DATA = os.environ.get('DATA', os.path.join(REPO, 'data'))
PRED = os.environ.get('PRED', os.path.join(DATA, 'predictions'))

# dataset root, prediction sub-folder, and per-method settings used in the paper
METHODS = ['Generalized moments', 'Heat-Diffusion', 'GISIF', '3DSymm', 'E3Sym', 'Zero-shot']
FOLDER = {'Generalized moments': 'generalized_moments', 'Heat-Diffusion': 'heat_diffusion',
          'GISIF': 'gisif', '3DSymm': '3dsymm', 'E3Sym': 'e3sym', 'Zero-shot': 'zero_shot'}
PRESETS = {
    'shapenet850':      (os.path.join(DATA, 'shapenet850'), 'shapenet850',
                         {'Heat-Diffusion': (0.97, None), 'Zero-shot': (0.94, None), '3DSymm': (None, 2)}),
    'shapenet_removed': (os.path.join(DATA, 'shapenet_removed'), 'shapenet_removed',
                         {'Heat-Diffusion': (0.97, None), 'Zero-shot': (0.94, None), '3DSymm': (None, 2)}),
    'symmetria_test':   (os.path.join(DATA, 'symmetria', 'sym-easy-10k', 'test'), 'symmetria_test',
                         {'Heat-Diffusion': (0.60, None), 'Zero-shot': (0.90, None), '3DSymm': (None, 4)}),
    'symmetria_rot200': (os.path.join(DATA, 'symmetria_rot200'), 'symmetria_rot200',
                         {'Heat-Diffusion': (0.60, None), 'Zero-shot': (0.90, None), '3DSymm': (None, 4)}),
}
COLORS = {'Generalized moments': '#2a78d6', 'Heat-Diffusion': '#eb6834', 'GISIF': '#1baf7a',
          '3DSymm': '#eda100', 'E3Sym': '#e87ba4', 'Zero-shot': '#4a3aa7'}
EXTRA = ['#008300', '#e34948', '#52514e', '#8c564b']
GT_COLOR, WRONG = '#5b6b7c', '#d62728'


# ------------------------------------------------------------------ geometry for drawing
def plane_patch(nd, pts):
    """Rectangle of the plane covering the projection of the cloud onto it."""
    n, d = nd[:3], nd[3]
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = pts.mean(0); c0 = c - (np.dot(n, c) + d) * n
    q = pts - c0
    pu, pv = q @ u, q @ v
    m = 0.06 * max(np.ptp(pu), np.ptp(pv))
    (u0, u1), (v0, v1) = (pu.min() - m, pu.max() + m), (pv.min() - m, pv.max() + m)
    return np.array([c0 + u0 * u + v0 * v, c0 + u1 * u + v0 * v, c0 + u1 * u + v1 * v, c0 + u0 * u + v1 * v])


def axis_segment(u, c, pts):
    u = np.asarray(u, float); u /= np.linalg.norm(u)
    t = (pts - c) @ u
    m = 0.15 * np.ptp(t)
    return np.array([c + (t.min() - m) * u, c + (t.max() + m) * u])


# ------------------------------------------------------------------ loading
class Layer:
    def __init__(self, name, color, planes, axes=(), errors=None, confs=None, is_gt=False):
        self.name, self.color, self.planes, self.axes = name, color, planes, list(axes)
        self.errors, self.confs, self.is_gt = errors, confs, is_gt


def load_object(cloud_path, gt_path, preds, tol, max_points, seed=0):
    pts = read_cloud(cloud_path)
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    layers = []
    gt = read_symmetries(gt_path) if gt_path else None
    gt_nd = [to_nd(n, p) for n, p, _ in gt['planes']] if gt else []
    if gt:
        layers.append(Layer('Ground truth', GT_COLOR, gt_nd, [(u, c) for u, c, _ in gt['axes']], is_gt=True))
    for k, (name, path, conf, top_k) in enumerate(preds):
        if path is None:
            layers.append(Layer(name, COLORS.get(name, EXTRA[k % 4]), [], errors=[], confs=[]))
            continue
        s = read_symmetries(path) or {'planes': []}
        kept = filter_merge(s['planes'], conf=conf, top_k=top_k)
        nd = [q for q, _, _ in kept]
        err = match_to_gt(nd, gt_nd) if gt else None
        layers.append(Layer(name, COLORS.get(name, EXTRA[k % 4]), nd, errors=err, confs=[c for _, c, _ in kept]))
    return pts, layers


# ------------------------------------------------------------------ outputs
def to_html(title, pts, layers, out, tol, offline=False):
    import plotly.graph_objects as go
    fig = go.Figure()
    owner = []          # layer index of each trace (-1: points)
    z = pts[:, 2]
    fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode='markers', name='points',
                               marker=dict(size=1.8, color=z, colorscale='Greys', cmin=z.min() - 0.6 * np.ptp(z),
                                           cmax=z.max(), opacity=0.9), hoverinfo='skip', showlegend=False))
    owner.append(-1)
    for li, L in enumerate(layers):
        first = True
        for j, nd in enumerate(L.planes):
            P = plane_patch(nd, pts)
            ok = L.is_gt or (L.errors is not None and L.errors[j] <= tol)
            info = f'{L.name}, plane {j + 1}<br>n = ({nd[0]:.3f}, {nd[1]:.3f}, {nd[2]:.3f}), d = {nd[3]:.3f}'
            if L.confs is not None:
                info += f'<br>confidence {L.confs[j]:.3f}'
            if L.errors is not None and not L.is_gt:
                e = L.errors[j]
                info += f'<br>e to closest GT plane {e:.3f} ' + ('(correct)' if e <= tol else '(wrong)')
            fig.add_trace(go.Mesh3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], i=[0, 0], j=[1, 2], k=[2, 3],
                                    color=L.color, opacity=0.30 if L.is_gt else 0.38, name=L.name,
                                    legendgroup=L.name, showlegend=first, hovertext=info, hoverinfo='text'))
            owner.append(li)
            Q = np.vstack([P, P[:1]])
            fig.add_trace(go.Scatter3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], mode='lines', legendgroup=L.name,
                                       showlegend=False, hoverinfo='skip',
                                       line=dict(color=L.color if ok else WRONG, width=4,
                                                 dash='solid' if ok else 'dash')))
            owner.append(li)
            first = False
        for u, c in L.axes:
            S = axis_segment(u, c, pts)
            fig.add_trace(go.Scatter3d(x=S[:, 0], y=S[:, 1], z=S[:, 2], mode='lines', legendgroup=L.name,
                                       name=L.name + ' (axis)', showlegend=first, hoverinfo='name',
                                       line=dict(color=L.color, width=6, dash='dashdot')))
            owner.append(li)
            first = False
        if not L.planes and not L.axes:
            fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='markers', name=L.name + ' (no planes)',
                                       marker=dict(color=L.color)))
            owner.append(li)
    gt_idx = [i for i, L in enumerate(layers) if L.is_gt]
    views = [('All', set(range(len(layers))))] + ([('Ground truth', set(gt_idx))] if gt_idx else [])
    views += [(f'{L.name} vs. GT' if gt_idx else L.name, set(gt_idx) | {i})
              for i, L in enumerate(layers) if not L.is_gt]
    buttons = [dict(label=lab, method='restyle',
                    args=[{'visible': [o == -1 or o in keep for o in owner]}]) for lab, keep in views]
    fig.update_layout(title=dict(text=title, x=0.01), margin=dict(l=0, r=0, t=40, b=0),
                      scene=dict(aspectmode='data', xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
                                 camera=dict(eye=dict(x=1.4, y=0.9, z=1.4), up=dict(x=0, y=1, z=0))),
                      legend=dict(itemsizing='constant'),
                      updatemenus=[dict(buttons=buttons, direction='down', x=0.01, y=0.95, xanchor='left')])
    fig.write_html(out, include_plotlyjs=True if offline else 'cdn')


def draw_panel(ax, pts, L, tol, elev, azim):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.4, c='#6e6e6e', alpha=0.55, linewidths=0, depthshade=True)
    if L is not None:
        for j, nd in enumerate(L.planes):
            P = plane_patch(nd, pts)
            ok = L.is_gt or (L.errors is not None and L.errors[j] <= tol)
            ax.add_collection3d(Poly3DCollection([P], facecolor=L.color, alpha=0.28,
                                                 edgecolor=L.color if ok else WRONG,
                                                 linestyle='-' if ok else '--', linewidth=1.2))
        for u, c in L.axes:
            S = axis_segment(u, c, pts)
            ax.plot(S[:, 0], S[:, 1], S[:, 2], color=L.color, lw=1.6, ls='-.')
    lo, hi = pts.min(0), pts.max(0); c, r = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=elev, azim=azim, vertical_axis='y'); ax.set_axis_off()


def to_png(rows, out, tol, elev, azim, panel=2.2):
    """rows: list of (title, pts, layers); one row per object, one column per layer."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ncol = max(len(ls) for _, _, ls in rows)
    fig = plt.figure(figsize=(panel * ncol, panel * len(rows) + 0.3))
    for r, (title, pts, layers) in enumerate(rows):
        for k in range(ncol):
            ax = fig.add_subplot(len(rows), ncol, r * ncol + k + 1, projection='3d')
            L = layers[k] if k < len(layers) else None
            draw_panel(ax, pts, L, tol, elev, azim)
            if L is not None:
                lab = L.name
                if not L.is_gt and L.errors is not None:
                    lab += f'\n{sum(e <= tol for e in L.errors)}/{len(L.planes)} planes within e<={tol:g}'
                ax.set_title(lab, fontsize=7, color=L.color, pad=0)
            if k == 0:
                ax.text2D(-0.02, 0.5, title, transform=ax.transAxes, rotation=90, va='center', ha='right', fontsize=6)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.95, bottom=0.01, wspace=0.0, hspace=0.12)
    fig.savefig(out, dpi=200)


def to_polyscope(pts, layers, tol):
    import polyscope as ps
    ps.init()
    ps.register_point_cloud('points', pts, radius=0.003, color=(0.55, 0.55, 0.55))
    for L in layers:
        for j, nd in enumerate(L.planes):
            P = plane_patch(nd, pts)
            col = tuple(int(L.color[i:i + 2], 16) / 255 for i in (1, 3, 5))
            m = ps.register_surface_mesh(f'{L.name} {j + 1}', P, np.array([[0, 1, 2, 3]]), color=col)
            m.set_transparency(0.4)
    ps.show()


# ------------------------------------------------------------------ main
def parse_pred(spec):
    head, *opts = spec.split(',')
    name, path = head.split('=', 1)
    o = dict(x.split('=') for x in opts)
    return name, path, (float(o['conf']) if 'conf' in o else None), (int(o['top_k']) if 'top_k' in o else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group('objects')
    src.add_argument('--preset', choices=sorted(PRESETS), help='released dataset + the six methods')
    src.add_argument('--root', help='dataset root (<root>/<class>/<name>.xz); overrides the preset')
    src.add_argument('--object', nargs='+', default=[], help='"class/name" of objects under the root')
    src.add_argument('--random', type=int, default=0, help='N random objects of the root')
    src.add_argument('--seed', type=int, default=0)
    src.add_argument('--cloud', help='a point-cloud file (instead of --root/--object)')
    src.add_argument('--gt', default='auto', help='"auto" (<name>-sym.txt next to the cloud), a file, or "none"')
    m = ap.add_argument_group('predictions')
    m.add_argument('--pred', action='append', default=[],
                   help='NAME=FILE_OR_FOLDER[,conf=C][,top_k=K] (repeatable)')
    m.add_argument('--pred_root', default=PRED, help='folder of the released predictions (presets)')
    m.add_argument('--methods', nargs='+', help='subset of the preset methods, in this order')
    m.add_argument('--tol', type=float, default=0.05, help='e tolerance for "correct" planes')
    o = ap.add_argument_group('output')
    o.add_argument('--html'); o.add_argument('--png'); o.add_argument('--polyscope', action='store_true')
    o.add_argument('--offline', action='store_true', help='embed plotly.js in the HTML (works without internet)')
    o.add_argument('--max_points', type=int, default=6000)
    o.add_argument('--view', type=float, nargs=2, default=[20, -60], metavar=('ELEV', 'AZIM'))
    opt = ap.parse_args()

    root, preds_spec = opt.root, []
    if opt.preset:
        proot, sub, settings = PRESETS[opt.preset]
        root = root or proot
        for name in (opt.methods or METHODS):
            conf, k = settings.get(name, (None, None))
            preds_spec.append((name, os.path.join(opt.pred_root, sub, FOLDER[name]), conf, k))
    preds_spec += [parse_pred(s) for s in opt.pred]

    objs = []
    if opt.cloud:
        gt = None if opt.gt == 'none' else (opt.cloud.rsplit('.', 1)[0] + '-sym.txt' if opt.gt == 'auto' else opt.gt)
        objs.append((os.path.basename(opt.cloud).rsplit('.', 1)[0], opt.cloud, gt, None))
    else:
        if not root:
            ap.error('give --cloud, or --root/--preset with --object or --random')
        names = list(opt.object)
        if opt.random:
            allf = sorted(glob.glob(os.path.join(root, '**', '*.xz'), recursive=True))
            names += [os.path.relpath(f, root)[:-3] for f in random.Random(opt.seed).sample(allf, opt.random)]
        for rel in names:
            cloud = os.path.join(root, rel + '.xz')
            gt = None if opt.gt == 'none' else (cloud[:-3] + '-sym.txt' if opt.gt == 'auto' else opt.gt)
            objs.append((rel, cloud, gt, rel))
    if not objs:
        ap.error('no objects selected')

    rows = []
    for title, cloud, gt, rel in objs:
        preds = []
        for name, path, conf, k in preds_spec:
            f = path if (os.path.isfile(path) or rel is None) else find_prediction(path, rel)
            if f is None:
                print(f'  {name}: no prediction for {rel} in {path}', file=sys.stderr)
            preds.append((name, f, conf, k))
        pts, layers = load_object(cloud, gt, preds, opt.tol, opt.max_points)
        rows.append((title, pts, layers))
        for L in layers:
            if not L.is_gt and L.errors is not None:
                ok = sum(e <= opt.tol for e in L.errors)
                print(f'{title}  {L.name}: {len(L.planes)} planes, {ok} within e <= {opt.tol:g}')

    if not (opt.html or opt.png or opt.polyscope):
        opt.html = f'view_{rows[0][0].replace("/", "_")}.html'
    if opt.html:
        if len(rows) > 1:
            print('--html shows one object: writing the first one', file=sys.stderr)
        to_html(rows[0][0], rows[0][1], rows[0][2], opt.html, opt.tol, opt.offline)
        print('wrote', opt.html)
    if opt.png:
        to_png(rows, opt.png, opt.tol, *opt.view)
        print('wrote', opt.png)
    if opt.polyscope:
        to_polyscope(rows[0][1], rows[0][2], opt.tol)


if __name__ == '__main__':
    main()
