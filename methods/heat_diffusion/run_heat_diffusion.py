#!/usr/bin/env python3
"""
Launcher for Heat-Diffusion (experiment_diffusion.py, unchanged) that makes runs repeatable.

experiment_diffusion.py resamples every cloud to 10,000 points with an unseeded
np.random.permutation (drop or duplicate points when the cloud has a different size)
and later uses that order. Without a seed two runs can give different low-confidence
planes; this launcher fixes the seeds of numpy, random and torch before executing the
original script. The released predictions were produced without a seed (see
methods/README.md); on ShapeNet they are reproduced exactly above the confidence
threshold used in the paper (0.97).

    python run_heat_diffusion.py --input_path <root> --output_path <out> [--seed 0]

Writes <out>/<class>/<name>.sym, with <class> the folder that contains each .xz.
Without a GPU, tensors are kept on the CPU (slower; chamferdist must support CPU).
"""
import argparse
import os
import random
import runpy
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--input_path', required=True)
ap.add_argument('--output_path', required=True)
ap.add_argument('--seed', type=int, default=0)
opt = ap.parse_args()

random.seed(opt.seed)
np.random.seed(opt.seed)
try:
    import torch
    torch.manual_seed(opt.seed)
    if not torch.cuda.is_available():
        print('[run_heat_diffusion] no CUDA device: running on the CPU', file=sys.stderr)
        torch.Tensor.cuda = lambda self, *a, **k: self
except ImportError:
    pass

# experiment_diffusion.py writes <output_path>/<class>/<name>.sym: create the class folders
for root, _, files in os.walk(opt.input_path):
    if any(f.endswith('.xz') for f in files):
        os.makedirs(os.path.join(opt.output_path, os.path.basename(root)), exist_ok=True)

here = os.path.dirname(os.path.abspath(__file__))
sys.argv = [os.path.join(here, 'experiment_diffusion.py'),
            f'--input_path={opt.input_path}', f'--output_path={opt.output_path}']
runpy.run_path(sys.argv[0], run_name='__main__')
