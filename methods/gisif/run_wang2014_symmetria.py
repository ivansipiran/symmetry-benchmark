#!/usr/bin/env python
"""Batch-run the Wang 2014 spectral-GISIF detector over the Symmetria dataset.

Drop-in replacement for ``run_mitra_symmetria.py`` and
``run_threedsymm_symmetria.py``. It mirrors their CLI, input/output formats,
and parallelism so results are directly interchangeable in the comparative
evaluation.

Input
-----
Symmetria layout: ``<dataset_dir>/<class>/<object>.xz``
Each ``.xz`` is an lzma-compressed pickle of a NumPy ``(n, 3)`` point cloud.

Output
------
For each input ``<class>/<object>.xz``, a sibling file
``<output_dir>/<class>/<object>.sym`` is written, with one line per
detected reflective plane::

    plane nx ny nz px py pz

The plane point ``(px, py, pz)`` is the object centroid, matching the
Symmetria ground-truth convention. Symmetries are listed in decreasing
order of confidence.
"""
from __future__ import annotations

import argparse
import logging
import lzma
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wang2014_gisif import detect_symmetries

try:
    from tqdm.auto import tqdm
    try:
        from tqdm.contrib.logging import logging_redirect_tqdm
    except ImportError:  # tqdm < 4.42
        from contextlib import nullcontext as logging_redirect_tqdm  # type: ignore
    _HAS_TQDM = True
except ImportError:  # graceful fallback if tqdm isn't installed
    _HAS_TQDM = False
    from contextlib import nullcontext as logging_redirect_tqdm  # type: ignore

    def tqdm(iterable=None, **kw):  # type: ignore
        return iterable if iterable is not None else iter(())


LOG = logging.getLogger("wang2014_symmetria")


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _coerce_xyz(arr: np.ndarray, path: Path) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 3:
        return arr[:, :3]  # ignore extra cols (e.g. normals, rgb)
    if arr.ndim == 2 and arr.shape[0] == 3 and arr.shape[1] != 3:
        return arr.T
    raise ValueError(f"{path}: expected an (n, >=3) point cloud, got {arr.shape}")


def load_pointcloud(path: Path) -> np.ndarray:
    """Load a point cloud from an lzma-compressed file (Symmetria ``.xz``).

    Autodetects the inner format: NumPy ``.npy``, Python ``pickle``, or
    whitespace-separated text (one ``x y z`` per line, with optional extra
    columns and ``#`` comments).
    """
    import io

    with lzma.open(path, "rb") as f:
        raw = f.read()

    # 1) NumPy .npy magic bytes.
    if raw[:6] == b"\x93NUMPY":
        return _coerce_xyz(np.load(io.BytesIO(raw)), path)

    # 2) Pickle (protocol 2+ starts with 0x80; older protocols start with
    #    ASCII opcodes such as '(', 'c', '}', etc.). Try and fall through
    #    silently on failure.
    if raw[:1] in (b"\x80", b"(", b"c", b"}", b"]", b"d", b"l", b"."):
        try:
            return _coerce_xyz(np.asarray(pickle.loads(raw)), path)
        except Exception:
            pass

    # 3) Plain text: one (x, y, z[, ...]) row per line.
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as e:
        raise ValueError(
            f"{path}: unrecognised payload (not .npy, not pickle, not utf-8 text)"
        ) from e

    try:
        arr = np.loadtxt(io.StringIO(text), comments="#")
    except Exception as e:
        raise ValueError(f"{path}: could not parse as text point cloud — {e}") from e
    return _coerce_xyz(arr, path)


def write_sym_file(path: Path, planes: list[dict]) -> None:
    """Write a Symmetria ``.sym`` file: one ``plane nx ny nz px py pz`` per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for p in planes:
        n = p["normal"]
        c = p["point"]
        lines.append(
            f"plane {n[0]:.8f} {n[1]:.8f} {n[2]:.8f} "
            f"{c[0]:.8f} {c[1]:.8f} {c[2]:.8f}"
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


# ---------------------------------------------------------------------------
# Per-object worker
# ---------------------------------------------------------------------------

def process_one(args: tuple) -> tuple[str, bool, str]:
    """Worker entry point: load → detect → write. Returns (rel_path, ok, message)."""
    in_path, out_path, params = args
    try:
        pts = load_pointcloud(in_path)
        planes = detect_symmetries(pts, **params)
        write_sym_file(out_path, planes)
        return str(in_path), True, f"{len(planes)} planes"
    except Exception as e:  # noqa: BLE001 - want all failures surfaced, not crash the pool
        return str(in_path), False, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Dataset traversal
# ---------------------------------------------------------------------------

def collect_jobs(
    dataset_dir: Path,
    output_dir: Path,
    skip_existing: bool,
) -> list[tuple[Path, Path]]:
    """Walk the Symmetria layout and return (input, output) path pairs."""
    jobs: list[tuple[Path, Path]] = []
    for xz_path in sorted(dataset_dir.glob("*/*.xz")):
        rel = xz_path.relative_to(dataset_dir)
        out_path = output_dir / rel.with_suffix(".sym")
        if skip_existing and out_path.exists():
            continue
        jobs.append((xz_path, out_path))
    return jobs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Spectral GISIF (Wang 2014) reflective symmetry detection "
                    "on the Symmetria dataset.",
    )
    p.add_argument("--dataset-dir", type=Path, required=True,
                   help="Root of the Symmetria dataset (contains <class>/*.xz).")
    p.add_argument("--output-dir", type=Path, required=True,
                   help="Where to write the .sym files (mirrors the input layout).")
    p.add_argument("--max-symmetries", type=int, default=3,
                   help="Cap on the number of planes reported per object "
                        "(ShapeNet objects have at most 3 global reflective "
                        "symmetries; default: 3).")
    p.add_argument("--skip-existing", action="store_true",
                   help="Do not re-process objects that already have a .sym file.")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel worker processes (default: 4).")

    # Algorithm hyper-parameters (mirrored from wang2014_gisif.detect_symmetries).
    p.add_argument("--n-eigs", type=int, default=100)
    p.add_argument("--k-neighbors", type=int, default=10)
    p.add_argument("--bandwidth-scale", type=float, default=2.0)
    p.add_argument("--epsilon-repeated", type=float, default=0.05)
    p.add_argument("--n-gisifs", type=int, default=15)
    p.add_argument("--k-candidates", type=int, default=5)
    p.add_argument("--radial-tol", type=float, default=0.1)
    p.add_argument("--angular-threshold-deg", type=float, default=15.0)
    p.add_argument("--midpoint-tol", type=float, default=0.05)
    p.add_argument("--min-support", type=float, default=0.3,
                   help="Drop planes whose reflection support is below this "
                        "fraction (default: 0.3).")
    p.add_argument("--no-verify", action="store_true",
                   help="Skip the extrinsic reflection-distance verification.")

    p.add_argument("--limit", type=int, default=None,
                   help="Process only the first N objects (for quick tests).")
    p.add_argument("--no-progress", action="store_true",
                   help="Disable the tqdm progress bar (useful when piping logs).")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.dataset_dir.is_dir():
        LOG.error("dataset-dir does not exist: %s", args.dataset_dir)
        return 2

    params = dict(
        n_eigs=args.n_eigs,
        k_neighbors=args.k_neighbors,
        bandwidth_scale=args.bandwidth_scale,
        epsilon_repeated=args.epsilon_repeated,
        n_gisifs=args.n_gisifs,
        k_candidates=args.k_candidates,
        radial_tol=args.radial_tol,
        angular_threshold_deg=args.angular_threshold_deg,
        midpoint_tol=args.midpoint_tol,
        max_symmetries=args.max_symmetries,
        verify=not args.no_verify,
        min_support=args.min_support,
    )

    jobs = collect_jobs(args.dataset_dir, args.output_dir, args.skip_existing)
    if args.limit is not None:
        jobs = jobs[: args.limit]

    if not jobs:
        LOG.info("Nothing to do (no .xz files found, or all already processed).")
        return 0

    LOG.info("Processing %d objects with %d worker(s).", len(jobs), args.workers)
    t0 = time.time()
    n_ok = n_fail = 0

    bar_kwargs = dict(
        total=len(jobs), unit="obj", smoothing=0.1,
        disable=args.no_progress or not _HAS_TQDM,
    )

    def _update(bar, rel, ok, msg):
        nonlocal n_ok, n_fail
        if ok:
            n_ok += 1
            LOG.debug("OK   %s — %s", rel, msg)
        else:
            n_fail += 1
            LOG.warning("FAIL %s — %s", rel, msg)
        if bar is not None:
            bar.set_postfix(ok=n_ok, fail=n_fail, refresh=False)
            bar.update(1)

    with logging_redirect_tqdm():
        if args.workers <= 1:
            bar = tqdm(**bar_kwargs) if _HAS_TQDM else None
            try:
                for in_path, out_path in jobs:
                    rel, ok, msg = process_one((in_path, out_path, params))
                    _update(bar, rel, ok, msg)
            finally:
                if bar is not None:
                    bar.close()
        else:
            payload = [(in_path, out_path, params) for in_path, out_path in jobs]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(process_one, item) for item in payload]
                bar = tqdm(**bar_kwargs) if _HAS_TQDM else None
                try:
                    for fut in as_completed(futures):
                        rel, ok, msg = fut.result()
                        _update(bar, rel, ok, msg)
                finally:
                    if bar is not None:
                        bar.close()

    dt = time.time() - t0
    LOG.info(
        "Done. ok=%d  fail=%d  elapsed=%.1fs  (%.2fs/object)",
        n_ok, n_fail, dt, dt / max(len(jobs), 1),
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
