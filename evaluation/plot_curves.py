"""
Figures from evaluation_curves.py output.

  python plot_curves.py curves.npz --out fig_curves.pdf
  python plot_curves.py curves.npz --methods E3Sym Zero_shot GISIF --out fig.pdf
  python plot_curves.py curves.npz --legend right --out fig.pdf
  python plot_curves.py curves.npz --methods A B C --exclude B --out fig.pdf  # C keeps its color
  python plot_curves.py curves.npz --map2d E3Sym --out fig_map_e3sym.pdf

Panel (a): F-score vs. combined tolerance (--thresholds marks legacy T_std / T_strict).
Panel (b): recall vs. angular tolerance (cumulative angular error distribution).
Both panels share one legend, placed outside the plotting area and sorted by AUC_F.
Colors and line styles follow the order given in --methods (or in the .npz), so a
method keeps its appearance across figures regardless of its rank.
"""
import argparse
import json
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator

# categorical order from the reference palette (fixed order, never cycled)
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4',
          '#008300', '#4a3aa7', '#e34948']
STYLES = ['-', (0, (5, 2)), (0, (5, 1.5, 1, 1.5)), (0, (1, 1.5)),
          (0, (8, 2)), (0, (3, 1, 1, 1, 1, 1)), '-', (0, (5, 2))]
T_STD = [0.05, 0.10, 0.15, 0.20]
T_STRICT = [0.02, 0.04, 0.06, 0.08, 0.10]
INK, INK2, RULE, GRID = '#0b0b0b', '#52514e', '#8a8984', '#ecebe6'

plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': RULE, 'axes.linewidth': 0.6,
    'axes.labelcolor': INK, 'axes.titlecolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,  # embed TrueType fonts (journal requirement)
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


# Display names, consistent with the tables of the paper
DISPLAY = {'Diffusion': 'Heat-Diffusion', 'Heat_Diffusion': 'Heat-Diffusion',
           'Zero_shot': 'Zero-shot', 'Zero shot': 'Zero-shot', 'Zeroshot': 'Zero-shot',
           'Martinet': 'Generalized moments', 'Generalized_moments': 'Generalized moments',
           'Wang': 'GISIF'}


def pretty(name):
    return DISPLAY.get(name, name.replace('_', ' '))


def mark_thresholds(ax):
    """Legacy tolerance sets as short ticks on the top edge instead of full-height lines."""
    for x in T_STRICT:
        ax.plot([x, x], [0.97, 1.0], transform=ax.get_xaxis_transform(),
                color=RULE, lw=0.8, clip_on=False, zorder=1)
    for x in T_STD:
        ax.plot([x, x], [0.94, 1.0], transform=ax.get_xaxis_transform(),
                color=INK2, lw=1.0, clip_on=False, zorder=3)


def curves(data, methods, legend='bottom', thresholds=False, width=7.0, exclude=()):
    summary = json.loads(str(data['summary']))
    style = {m: dict(color=COLORS[i % 8], ls=STYLES[i % 8], lw=1.4,
                     solid_capstyle='round', dash_capstyle='round')
             for i, m in enumerate(methods)}
    methods = [m for m in methods if m not in exclude]  # styles already fixed above

    fig, (a, b) = plt.subplots(1, 2, figsize=(width, 2.45), layout='constrained')
    for m in methods:
        t, f = data[f'{m}/combined/tau'], data[f'{m}/combined/F']
        a.plot(np.r_[0, t], np.r_[0, f], **style[m])
        t, r = data[f'{m}/angle/tau'], data[f'{m}/angle/R']
        b.plot(np.r_[0, t], np.r_[0, r], **style[m])

    a.set(xlabel=r'Tolerance $\tau$', ylabel='F-score', ylim=(0, 1.0), xlim=(0, None))
    b.set(xlabel='Angular tolerance (degrees)', ylabel='Recall', ylim=(0, 1.0), xlim=(0, None))
    a.set_title('(a) F-score vs. tolerance', loc='left')
    b.set_title('(b) Cumulative angular error', loc='left')
    a.xaxis.set_major_locator(MultipleLocator(0.05))
    b.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    for ax in (a, b):
        ax.margins(x=0)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
    if thresholds:
        mark_thresholds(a)

    # one shared legend, ordered by AUC (best first); appearance stays tied to the method
    order = sorted(methods, key=lambda m: -summary[m]['AUC_F_combined'])
    handles = [Line2D([], [], **style[m]) for m in order]
    labels = [f"{pretty(m)}  {summary[m]['AUC_F_combined']:.3f}" for m in order]
    title = r'Method  AUC$_F$'
    if legend == 'right':
        fig.legend(handles, labels, loc='outside right center', title=title,
                   alignment='left', handlelength=2.6, labelspacing=0.6)
    else:
        n = len(methods)
        ncol = n if n <= 4 else math.ceil(n / 2)
        fig.legend(handles, labels, loc='outside lower center', ncol=ncol,
                   title=title, handlelength=2.6, columnspacing=1.8,
                   labelspacing=0.4)
    return fig


def map2d(data, m):
    F = data[f'{m}/map2d/F']
    ga, go = data[f'{m}/map2d/angle'], data[f'{m}/map2d/offset']
    fig, ax = plt.subplots(figsize=(3.4, 2.8), layout='constrained')
    im = ax.pcolormesh(go, ga, F, cmap='Blues', vmin=0, vmax=1, shading='nearest')
    cs = ax.contour(go, ga, F, levels=[0.25, 0.5, 0.75], colors=INK, linewidths=0.6)
    ax.clabel(cs, fmt='%.2f', fontsize=6)
    ax.grid(False)
    ax.set(xlabel='Offset tolerance', ylabel='Angular tolerance (degrees)')
    ax.set_title(pretty(m), loc='left')
    fig.colorbar(im, ax=ax, label='F-score')
    return fig


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('npz')
    ap.add_argument('--methods', nargs='*', help='subset and order (fixes colors)')
    ap.add_argument('--exclude', nargs='*', default=[],
                    help='hide these methods but keep the colors of the others')
    ap.add_argument('--legend', choices=['bottom', 'right'], default='bottom')
    ap.add_argument('--thresholds', action='store_true',
                    help='mark the legacy T_std / T_strict values on panel (a)')
    ap.add_argument('--width', type=float, default=7.0,
                    help='figure width in inches (7.0 ~ two-column text width)')
    ap.add_argument('--map2d')
    ap.add_argument('--out', default='fig_curves.pdf')
    opt = ap.parse_args()
    data = np.load(opt.npz)
    if opt.map2d:
        fig = map2d(data, opt.map2d)
    else:
        methods = opt.methods or list(json.loads(str(data['summary'])).keys())
        fig = curves(data, methods, opt.legend, opt.thresholds, opt.width, opt.exclude)
    fig.savefig(opt.out, dpi=300)
    print('saved', opt.out)