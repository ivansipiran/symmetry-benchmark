#!/usr/bin/env python3
"""
Procesamiento por lotes del dataset Symmetria con Martinet 2006.

Drop-in replacement de run_mitra_symmetria.py / run_threedsymm_symmetria.py
que usa martinet2006_symmetry.py para detección de simetrías reflectivas.

La interfaz de línea de comandos, el formato de los archivos .xz de entrada
y el formato .sym de salida son idénticos a los demás runners del pipeline,
de modo que las comparaciones experimentales sean homogéneas.

Estructura esperada del dataset:
    <dataset_dir>/<class>/<object>.xz

Salida:
    <output_dir>/<class>/<object>.sym
con formato:
    <n_planes>
    plane nx ny nz px py pz
    ...

Los flags --bandwidth y --min-votes se aceptan por compatibilidad con la
CLI común pero no tienen sentido para Martinet (que es determinístico, sin
votación) y por lo tanto se ignoran silenciosamente.
"""

from __future__ import annotations

import argparse
import lzma
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from martinet2006_symmetry import detect_symmetries


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_xz_pointcloud(path: str | Path) -> np.ndarray:
    """Load a Symmetria .xz point cloud (plain-text x y z lines)."""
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


def save_sym(path: str | Path, planes: list) -> None:
    """Write a .sym file in the Symmetria convention:

        <n_planes>
        plane nx ny nz px py pz
        ...
    """
    lines = [str(len(planes))]
    for normal, point in planes:
        lines.append(
            "plane {:.8f} {:.8f} {:.8f} {:.8f} {:.8f} {:.8f}".format(
                float(normal[0]), float(normal[1]), float(normal[2]),
                float(point[0]),  float(point[1]),  float(point[2]),
            )
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------------


def process_one(args_tuple) -> tuple:
    """Process a single .xz file.  Returns (input_path, n_planes, error_str)."""
    (in_path, out_path, n_samples, n_seeds, error_thresh,
     max_symmetries, p_orders, verbose) = args_tuple
    try:
        pts = load_xz_pointcloud(in_path)
        if len(pts) < 4:
            save_sym(out_path, [])
            return (str(in_path), 0, None)

        # Match the canonical Mitra/3DSymm normalisation:
        # centre at centroid, then scale so bbox diagonal equals 2.
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        bbox = centered.max(axis=0) - centered.min(axis=0)
        diag = float(np.linalg.norm(bbox))
        scale = 2.0 / diag if diag > 0 else 1.0
        normalised = centered * scale

        syms_norm = detect_symmetries(
            normalised,
            p_list=tuple(p_orders),
            n_sphere_samples=n_samples,
            n_seeds=n_seeds,
            error_thresh=error_thresh,
            max_symmetries=max_symmetries,
            verbose=verbose,
        )

        # Plane normals are scale/translation invariant.  Plane points
        # must be expressed in original coordinates: every global symmetry
        # plane passes through the original centroid.
        planes = [(n, centroid) for (n, _p_norm) in syms_norm]
        save_sym(out_path, planes)
        return (str(in_path), len(planes), None)

    except Exception as exc:  # pragma: no cover - reporting only
        tb = traceback.format_exc()
        return (str(in_path), -1, f"{exc}\n{tb}")


# ---------------------------------------------------------------------------
# Dataset walking
# ---------------------------------------------------------------------------


def discover_files(dataset_dir: Path, output_dir: Path,
                   skip_existing: bool) -> list:
    """Return a list of (input_path, output_path) pairs to process."""
    tasks = []
    for class_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        out_class_dir = output_dir / class_dir.name
        for xz_file in sorted(class_dir.glob("*.xz")):
            sym_file = out_class_dir / (xz_file.stem + ".sym")
            if skip_existing and sym_file.exists():
                continue
            tasks.append((xz_file, sym_file))
    return tasks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Run Martinet 2006 symmetry detection on the Symmetria "
                    "dataset.")
    parser.add_argument("dataset_dir",
                        help="Root directory of the Symmetria dataset "
                             "(contains class subdirectories with .xz files).")
    parser.add_argument("output_dir",
                        help="Where to write .sym output files (mirrors the "
                             "<class>/<object>.sym structure).")

    # Pipeline-compatible flags.
    parser.add_argument("--n-samples", type=int, default=2000,
                        help="Sphere sampling resolution for the coarse "
                             "gradient evaluation (default: 2000).")
    parser.add_argument("--bandwidth", type=float, default=None,
                        help="Accepted for CLI compatibility; ignored by "
                             "Martinet (which is deterministic).")
    parser.add_argument("--min-votes", type=int, default=None,
                        help="Accepted for CLI compatibility; ignored by "
                             "Martinet (no voting stage).")
    parser.add_argument("--error-thresh", type=float, default=0.05,
                        help="Max mean nearest-neighbour distance (relative "
                             "to bbox diagonal) for accepting a plane "
                             "(default: 0.05).")
    parser.add_argument("--max-symmetries", type=int, default=None,
                        help="Cap on the number of returned planes per shape "
                             "(e.g. 3 for ShapeNet).")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip shapes whose .sym output already exists.")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print per-shape progress information.")

    # Martinet-specific knobs (with sensible defaults).
    parser.add_argument("--p-orders", type=int, nargs="+", default=[2, 3, 4],
                        help="Moment orders to use (each p corresponds to "
                             "M_{2p}).  Default: 2 3 4 i.e. M4 M6 M8.")
    parser.add_argument("--n-seeds", type=int, default=60,
                        help="Number of seed directions kept for local "
                             "refinement (default: 60).")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of worker processes (default: 1, i.e. "
                             "serial).  Recommended for large datasets.")

    args = parser.parse_args()

    if args.bandwidth is not None and args.verbose:
        print(f"[info] --bandwidth={args.bandwidth} ignored "
              f"(no equivalent in Martinet 2006).")
    if args.min_votes is not None and args.verbose:
        print(f"[info] --min-votes={args.min_votes} ignored "
              f"(no voting stage in Martinet 2006).")

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    if not dataset_dir.is_dir():
        print(f"Error: dataset directory not found: {dataset_dir}",
              file=sys.stderr)
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = discover_files(dataset_dir, output_dir, args.skip_existing)
    if not tasks:
        print("No files to process (every output already exists, or the "
              "dataset is empty).")
        return

    print(f"Processing {len(tasks)} shapes "
          f"(workers={args.workers}, max_symmetries={args.max_symmetries}, "
          f"p_orders={args.p_orders})")

    payloads = [
        (in_p, out_p, args.n_samples, args.n_seeds, args.error_thresh,
         args.max_symmetries, args.p_orders, args.verbose)
        for in_p, out_p in tasks
    ]

    n_ok = 0
    n_err = 0
    total_planes = 0

    if args.workers <= 1:
        for i, payload in enumerate(payloads, 1):
            in_path, n_planes, err = process_one(payload)
            if err is None:
                n_ok += 1
                total_planes += n_planes
                if args.verbose:
                    print(f"[{i}/{len(payloads)}] {in_path}: {n_planes} planes")
            else:
                n_err += 1
                print(f"[{i}/{len(payloads)}] {in_path}: ERROR — {err}",
                      file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(process_one, p): p[0] for p in payloads}
            for i, fut in enumerate(as_completed(futures), 1):
                in_path, n_planes, err = fut.result()
                if err is None:
                    n_ok += 1
                    total_planes += n_planes
                    if args.verbose:
                        print(f"[{i}/{len(payloads)}] {in_path}: "
                              f"{n_planes} planes")
                else:
                    n_err += 1
                    print(f"[{i}/{len(payloads)}] {in_path}: ERROR — {err}",
                          file=sys.stderr)

    print(f"\nDone.  Successful: {n_ok}   Failed: {n_err}   "
          f"Total planes detected: {total_planes}")


if __name__ == "__main__":
    main()
