#!/usr/bin/env python3
"""
LaTeX result tables (Tables 2 and 4) and the old-vs-new table of the response
letter (Table R1), generated from the JSON written by eval_unified.py.

  python make_tables.py final_shapenet.json  --dataset shapenet  > table_shapenet.tex
  python make_tables.py final_symmetria.json --dataset symmetria > table_symmetria.tex
  python make_tables.py final_shapenet.json  --dataset shapenet  --r1 > r1_shapenet.md

Best value per column in bold (ties at the displayed precision are all bold).
"""
import argparse
import json

CITE = {'Generalized moments': 'Martinet2006', 'Heat-Diffusion': 'Sipiran2014',
        'GISIF': 'Wang2014', '3DSymm': 'Nagar2020', 'E3Sym': 'Li2023',
        'Zero-shot': 'Aguirre2025_back'}

# key, header, higher-is-better, scale, decimals
COLS = {
    'F_std': (r'\makecell{F-Score$\,\uparrow$ \\ @standard}', True, 1, 2),
    'F_strict': (r'\makecell{F-Score$\,\uparrow$ \\ @strict}', True, 1, 2),
    'AUC_F_combined': (r'AUC$_F\,\uparrow$', True, 1, 2),
    'SDE': (r'SDE$\,\downarrow$', False, 1e4, 2),
    'MAP': (r'mAP$\,\uparrow$', True, 1, 2),
    'PHC': (r'PHC$\,\uparrow$', True, 1, 2),
    'AM': (r'AM$\,\uparrow$', True, 1, 2),
    'CR': (r'CR$\,\downarrow$', False, 1, 2),
}

# values of the submitted manuscript (first revision), for Table R1
SUBMITTED = {
    'shapenet': {
        'Generalized moments': [0.45, 0.40, 0.41, 5.32, 0.66, 0.65, 0.59, 0.56],
        'Heat-Diffusion': [0.71, 0.68, 0.67, 3.75, 0.70, 0.67, 0.69, 0.58],
        'GISIF': [0.51, 0.38, 0.44, 14.82, 0.81, 0.76, 0.58, 0.43],
        '3DSymm': [0.13, 0.06, 0.10, 37.18, 0.20, 0.16, 0.35, 0.67],
        'E3Sym': [0.79, 0.71, 0.72, 10.34, 0.81, 0.76, 0.83, 0.53],
        'Zero-shot': [0.78, 0.78, 0.76, 2.79, 0.96, 0.94, 0.69, 0.59],
    },
    'symmetria': {
        'Generalized moments': [0.65, 0.53, 0.58, 55.4, 1.00, 1.00],
        'Heat-Diffusion': [0.71, 0.62, 0.64, 32.6, 0.85, 0.86],
        'GISIF': [0.59, 0.41, 0.50, 88.8, 0.95, 0.95],
        '3DSymm': [0.42, 0.28, 0.36, 221.3, 0.66, 0.65],
        'Zero-shot': [0.87, 0.85, 0.83, 35.0, 1.00, 1.00],
    },
}

CAPTION = {
    'shapenet': (r'Symmetry detection results on the curated 850-object ShapeNet subset. '
                 r'F-Score@standard and F-Score@strict use the standard and strict threshold sets, '
                 r'respectively, and AUC$_F$ is the normalized area under the F-score curve for '
                 r'$\tau \in (0, 0.20]$ (Eq.~\ref{eq:aucf}). SDE values are reported in units of $10^{-4}$. '
                 r'All metrics are computed from the same set of predictions per method, after the '
                 r'confidence filtering and merging of Section~\ref{Sec:Methods}. '
                 r'Arrows indicate whether higher ($\uparrow$) or lower ($\downarrow$) values are better. '
                 r'Best result per column in \textbf{bold}.'),
    'symmetria': (r'Symmetry detection results on the test split of \texttt{Sym-Easy-10K} '
                  r'(1{,}002 objects). Columns as in Table~\ref{Tab:ResultsShapeNet}; SDE values '
                  r'are reported in units of $10^{-4}$. E3Sym is evaluated with the weights trained on '
                  r'ShapeNet, without retraining (cross-dataset evaluation). '
                  r'Best result per column in \textbf{bold}.'),
}
LABEL = {'shapenet': 'Tab:ResultsShapeNet', 'symmetria': 'Tab:ResultsSymmetria'}


def fmt(v, dec):
    return f'{v:.{dec}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json')
    ap.add_argument('--dataset', choices=['shapenet', 'symmetria'], required=True)
    ap.add_argument('--columns', nargs='+', default=None)
    ap.add_argument('--r1', action='store_true', help='markdown old-vs-new table instead')
    opt = ap.parse_args()

    data = json.load(open(opt.json))['methods']
    cols = opt.columns or [c for c in COLS if all(c in data[n] for n in data)]
    names = list(data)

    shown = {c: {n: fmt(COLS[c][2] * data[n][c], COLS[c][3]) for n in names} for c in cols}

    if opt.r1:
        old = SUBMITTED[opt.dataset]
        names_md = {'F_std': 'F@std', 'F_strict': 'F@strict', 'AUC_F_combined': 'AUC_F',
                    'SDE': 'SDE (1e-4)', 'MAP': 'mAP', 'PHC': 'PHC', 'AM': 'AM', 'CR': 'CR'}
        hdr = [names_md[c] for c in cols]
        print('| Method | ' + ' | '.join(hdr) + ' |')
        print('|---' * (len(hdr) + 1) + '|')
        for n in names:
            cells = []
            for i, c in enumerate(cols):
                ov = old.get(n, [])
                o = ov[i] if i < len(ov) else None
                o = '--' if o is None else fmt(o, COLS[c][3])
                new = shown[c][n]
                cells.append(new if o == new else f'{o} → **{new}**')
            print(f'| {n} | ' + ' | '.join(cells) + ' |')
        return

    best = {}
    for c in cols:
        vals = {n: float(shown[c][n]) for n in names}
        b = max(vals.values()) if COLS[c][1] else min(vals.values())
        best[c] = {n for n, v in vals.items() if v == b}

    print(r'\begin{table*}[t]')
    print(r'\centering')
    print(r'\caption{' + CAPTION[opt.dataset] + '}')
    print(r'\label{' + LABEL[opt.dataset] + '}')
    print(r'\begin{tabular}{l' + 'c' * len(cols) + '}')
    print(r'\toprule')
    print(r'\textbf{Method} & ' + ' & '.join(r'\textbf{' + COLS[c][0] + '}' for c in cols) + r' \\')
    print(r'\midrule')
    for n in names:
        cells = []
        for c in cols:
            v = shown[c][n]
            cells.append(r'\textbf{' + v + '}' if n in best[c] else v)
        label = n + (r'~\cite{' + CITE[n] + '}' if n in CITE else '')
        print(label + ' & ' + ' & '.join(cells) + r' \\')
    print(r'\bottomrule')
    print(r'\end{tabular}')
    print(r'\end{table*}')


if __name__ == '__main__':
    main()
