"""
Per-shape runtime and memory logging for the symmetry benchmark.

Usage inside any runner (wrap ONLY the detection call, not file I/O):

    from runtime_timer import ShapeTimer
    timer = ShapeTimer('runtime_e3sym_shapenet.csv', method='E3Sym', dataset='ShapeNet')
    ...
    with timer.measure(name, n_points=len(points)):
        planes = detect_symmetries(points)          # or the model forward pass
    ...
    timer.close()

Optional stage breakdown (e.g., for the zero-shot pipeline):

    with timer.measure(name, n_points=len(points)) as t:
        views = render(points);            t.lap('render')
        feats = dinov2(views);             t.lap('features')
        pf = backproject(feats, points);   t.lap('backprojection')
        save_tmp(pf); pf = load_tmp();     t.skip()     # excluded from the total
        planes = search_planes(pf);        t.lap('plane_search')

Rules for fair timing:
  * run the runner with a single worker (no ProcessPoolExecutor) on an idle machine;
  * the first `warmup` shapes are logged but excluded from the summary;
  * GPU timings are synchronized before reading the clock.

Summary:
    python runtime_timer.py runtime_*.csv
"""
import csv
import os
import resource
import sys
import time
from contextlib import contextmanager

try:
    import torch
    _CUDA = torch.cuda.is_available()
except Exception:  # torch not installed or no GPU
    torch, _CUDA = None, False


def _sync():
    if _CUDA:
        torch.cuda.synchronize()


class _Laps:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.last = self.t0
        self.stages = {}
        self.excluded = 0.0

    def skip(self):
        """Exclude the time since the last lap (e.g. intermediate file I/O)."""
        _sync()
        now = time.perf_counter()
        self.excluded += now - self.last
        self.last = now

    def lap(self, stage):
        _sync()
        now = time.perf_counter()
        self.stages[stage] = self.stages.get(stage, 0.0) + now - self.last
        self.last = now


class ShapeTimer:
    FIELDS = ['method', 'dataset', 'shape', 'n_points', 'seconds',
              'gpu_peak_mb', 'cpu_peak_rss_mb', 'stages']

    def __init__(self, path, method, dataset, warmup=5):
        new = not os.path.exists(path)
        self.f = open(path, 'a', newline='')
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if new:
            self.w.writeheader()
        self.method, self.dataset = method, dataset
        self.warmup, self.count = warmup, 0

    @contextmanager
    def measure(self, shape, n_points=None):
        if _CUDA:
            torch.cuda.reset_peak_memory_stats()
        _sync()
        laps = _Laps()
        yield laps
        _sync()
        elapsed = time.perf_counter() - laps.t0 - laps.excluded
        gpu = torch.cuda.max_memory_allocated() / 2**20 if _CUDA else ''
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB -> MB (Linux)
        self.count += 1
        self.w.writerow({
            'method': self.method, 'dataset': self.dataset, 'shape': shape,
            'n_points': n_points if n_points is not None else '',
            'seconds': f'{elapsed:.6f}',
            'gpu_peak_mb': f'{gpu:.1f}' if gpu != '' else '',
            'cpu_peak_rss_mb': f'{rss:.1f}',
            'stages': ';'.join(f'{k}={v:.6f}' for k, v in laps.stages.items()),
        })
        self.f.flush()

    def close(self):
        self.f.close()


def summarize(paths, warmup=5):
    import statistics as st
    rows = {}
    for p in paths:
        with open(p) as f:
            for i, r in enumerate(csv.DictReader(f)):
                rows.setdefault((r['method'], r['dataset']), []).append(r)
    print(f"{'method':<22}{'dataset':<11}{'n':>5}{'median s':>11}{'IQR s':>16}"
          f"{'GPU MB':>9}{'RSS MB':>9}  stages (median s)")
    for (m, d), rs in sorted(rows.items()):
        rs = rs[warmup:] if len(rs) > warmup else rs
        t = sorted(float(r['seconds']) for r in rs)
        q = st.quantiles(t, n=4, method='inclusive') if len(t) > 1 else [t[0], t[0], t[0]]
        if len(t) < 20:
            print(f'[warning] {m}/{d}: only {len(t)} shapes after warm-up')
        gpu = [float(r['gpu_peak_mb']) for r in rs if r['gpu_peak_mb']]
        rss = max(float(r['cpu_peak_rss_mb']) for r in rs)
        stages = {}
        for r in rs:
            for kv in filter(None, r['stages'].split(';')):
                k, v = kv.split('=')
                stages.setdefault(k, []).append(float(v))
        stg = ', '.join(f'{k}={st.median(v):.3f}' for k, v in stages.items())
        print(f"{m:<22}{d:<11}{len(t):>5}{st.median(t):>11.3f}"
              f"{f'[{q[0]:.3f}, {q[2]:.3f}]':>16}"
              f"{(max(gpu) if gpu else float('nan')):>9.0f}{rss:>9.0f}  {stg}")


if __name__ == '__main__':
    summarize(sys.argv[1:])