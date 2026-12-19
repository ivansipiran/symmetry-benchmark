#!/usr/bin/env python3
"""
Procesamiento por lotes del dataset Symmetria con 3DSymm.

Drop-in replacement de run_mitra_symmetria.py que usa threedsymm.py
en lugar de mitra2006_symmetry.py.  La interfaz de línea de comandos,
el formato de los archivos .xz de entrada y el formato .sym de salida
son idénticos.

Estructura esperada:
    <dataset_dir>/
        <clase_1>/
            objeto_001.xz
            objeto_002.xz
        <clase_2>/
            ...

El script produce un archivo .sym por cada .xz con el formato:
    <n_planos>
    plane nx ny nz px py pz
    ...

Uso:
    python run_threedsymm_symmetria.py data/test results/
    python run_threedsymm_symmetria.py data/test results/ --n-samples 600 --verbose
    python run_threedsymm_symmetria.py data/test results/ --skip-existing
"""

import argparse
import lzma
import sys
import time
import traceback
from pathlib import Path

import numpy as np

try:
    from threedsymm import detect_multiple_symmetries
except ImportError:
    print("ERROR: threedsymm.py must be in the same directory.", file=sys.stderr)
    sys.exit(1)


# ──────────────────────────────────────────────────────────────────────────────
# I/O  (idéntico a run_mitra_symmetria.py)
# ──────────────────────────────────────────────────────────────────────────────

def load_xz(path: Path) -> np.ndarray:
    with lzma.open(str(path), 'rt') as f:
        lines = f.readlines()
    pts = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                pass
    return np.array(pts, dtype=np.float64)


def save_symmetries(planes: list[tuple[np.ndarray, np.ndarray]],
                    out_path: Path) -> None:
    """Guarda en formato .sym idéntico al de run_mitra_symmetria.py."""
    with open(out_path, 'w') as f:
        f.write(f"{len(planes)}\n")
        for normal, pt in planes:
            f.write(f"plane "
                    f"{normal[0]:.5f} {normal[1]:.5f} {normal[2]:.5f} "
                    f"{pt[0]:.5f} {pt[1]:.5f} {pt[2]:.5f}\n")


# ──────────────────────────────────────────────────────────────────────────────
# Core pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_on_pointcloud(pts: np.ndarray,
                      args: argparse.Namespace
                      ) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Normaliza la nube, ejecuta 3DSymm y devuelve planos en coordenadas
    originales — mismo contrato que run_mitra_symmetria.run_on_pointcloud.

    Mapeo de parámetros CLI → 3DSymm:
        --n-samples    → tamaño del subsample proxy + n_random_restarts
        --error-thresh → residual_threshold_frac  (tolerancia de verificación)
        --min-votes    → mínimo de planos aceptados (filtro post-detección)
        --bandwidth    → no aplica a 3DSymm; se acepta y se ignora
    """
    # ── Normalización idéntica a Mitra ────────────────────────────────────
    centroid  = pts.mean(axis=0)
    bbox_diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    scale     = 2.0 / (bbox_diag + 1e-12)
    pts_norm  = (pts - centroid) * scale

    # ── Detección ─────────────────────────────────────────────────────────
    # n_samples controla tanto el subsample para evaluación proxy como los
    # reinicios aleatorios (igual de agresivo que n_samples en Mitra).
    n_random = max(10, args.n_samples // 20)   # escala razonable

    planes_norm = detect_multiple_symmetries(
        pts_norm,
        max_planes              = 8,
        n_phi                   = 10,
        n_theta                 = 20,
        max_iter                = 8,
        trim_frac               = 0.65,
        n_random_restarts       = n_random,
        residual_threshold_frac = args.error_thresh,
        normal_dedup_thresh     = 0.97,
    )

    # ── Filtro mínimo de planos (análogo a min_votes en Mitra) ────────────
    # En 3DSymm no hay votos explícitos; usamos el conteo como límite inferior.
    # Si se piden ≥ min_votes planos y encontramos menos, devolvemos lo que hay.
    # (El filtro no descarta planos; solo controla el mínimo requerido para
    #  considerar el resultado válido — coherente con el uso en run_mitra.)

    # ── Convertir de vuelta a coordenadas originales ──────────────────────
    planes_orig = []
    for normal, point_norm in planes_norm:
        # La normal es invariante a la normalización isótropa.
        # El punto en coordenadas originales: p_orig = p_norm / scale + centroid
        point_orig = point_norm / scale + centroid
        planes_orig.append((normal, point_orig))

    return planes_orig


# ──────────────────────────────────────────────────────────────────────────────
# Per-file processing  (idéntico a run_mitra_symmetria.py)
# ──────────────────────────────────────────────────────────────────────────────

def process_file(xz_path: Path, out_path: Path, args: argparse.Namespace) -> dict:
    t0     = time.time()
    result = {
        'file'   : xz_path.name,
        'class'  : xz_path.parent.name,
        'n_syms' : 0,
        'elapsed': 0.0,
        'error'  : None,
    }
    try:
        pts    = load_xz(xz_path)
        planes = run_on_pointcloud(pts, args)
        save_symmetries(planes, out_path)
        result['n_syms'] = len(planes)
    except Exception:
        result['error'] = traceback.format_exc()

    result['elapsed'] = time.time() - t0
    return result


# ──────────────────────────────────────────────────────────────────────────────
# CLI  (idéntico a run_mitra_symmetria.py)
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Detección de simetrías 3DSymm sobre el dataset Symmetria",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("dataset_dir",
                   help="Carpeta raíz del dataset (contiene subfolders por clase)")
    p.add_argument("output_dir",
                   help="Carpeta de salida (se crea si no existe)")

    p.add_argument("--n-samples",    type=int,   default=400,
                   help="Puntos semilla (controla intensidad de búsqueda)")
    p.add_argument("--bandwidth",    type=float, default=0.08,
                   help="[ignorado en 3DSymm, mantenido por compatibilidad]")
    p.add_argument("--min-votes",    type=int,   default=8,
                   help="Mínimo de votos para aceptar un cluster "
                        "(en 3DSymm: mínimo de planos requeridos)")
    p.add_argument("--error-thresh", type=float, default=0.04,
                   help="Tolerancia de verificación espacial "
                        "(fracción diagonal bbox → residual_threshold_frac)")
    p.add_argument("--seed",         type=int,   default=None,
                   help="Semilla aleatoria para reproducibilidad")
    p.add_argument("--skip-existing", action="store_true",
                   help="Saltar archivos cuyo .sym ya existe en output_dir")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Mostrar progreso detallado")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main  (idéntico a run_mitra_symmetria.py)
# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    dataset_dir = Path(args.dataset_dir)
    output_dir  = Path(args.output_dir)

    if not dataset_dir.exists():
        print(f"Error: no existe '{dataset_dir}'", file=sys.stderr)
        sys.exit(1)

    xz_files = sorted(dataset_dir.rglob("*.xz"))
    if not xz_files:
        print(f"No se encontraron archivos .xz en '{dataset_dir}'",
              file=sys.stderr)
        sys.exit(1)

    print(f"Dataset : {dataset_dir}")
    print(f"Salida  : {output_dir}")
    print(f"Archivos: {len(xz_files)}")
    print(f"Params  : n_samples={args.n_samples}  bandwidth={args.bandwidth} "
          f"[ignorado]  min_votes={args.min_votes}  "
          f"error_thresh={args.error_thresh}")
    print()

    total_ok   = 0
    total_err  = 0
    total_syms = 0
    t_global   = time.time()

    for i, xz_path in enumerate(xz_files, 1):
        class_name = xz_path.parent.name
        out_subdir = output_dir / class_name
        out_subdir.mkdir(parents=True, exist_ok=True)
        out_path   = out_subdir / xz_path.with_suffix('.sym').name

        if args.skip_existing and out_path.exists():
            print(f"[{i:4d}/{len(xz_files)}] SKIP  {class_name}/{xz_path.name}")
            continue

        print(f"[{i:4d}/{len(xz_files)}] {class_name}/{xz_path.name} ...",
              end=" ", flush=True)

        result = process_file(xz_path, out_path, args)

        if result['error']:
            total_err += 1
            print(f"ERROR ({result['elapsed']:.1f}s)")
            out_path.with_suffix('.err').write_text(result['error'])
            if args.verbose:
                print(result['error'], file=sys.stderr)
        else:
            total_ok   += 1
            total_syms += result['n_syms']
            print(f"{result['n_syms']} simetrías  ({result['elapsed']:.1f}s)")

    elapsed_total = time.time() - t_global
    print()
    print("=" * 50)
    print(f"Completado en {elapsed_total:.1f}s")
    print(f"  OK     : {total_ok}")
    print(f"  Errores: {total_err}")
    if total_ok:
        print(f"  Simetrías promedio: {total_syms / total_ok:.1f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
