"""
Symmetria (.xz point clouds) dataset for training E3Sym on Sym-Easy-10K.
Revision, point (E).

Copy this file to lib/symmetria_xz_dataset.py in the E3Sym repository
(/data/Software/e3sym) and, in train_symmetry.py, replace the construction of the
training dataset, e.g.

    from lib.dataset import SymmetryDataset
    train_set = SymmetryDataset(opts.dataset_root, 'train', opts.npoints)

by

    from lib.symmetria_xz_dataset import SymmetriaXZ
    train_set = SymmetriaXZ(opts.dataset_root, 'train', opts.npoints)

with dataset_root: /data/Datasets/sym-easy-10k in the training config.

Each item is (points (npoints, 3) float tensor, model_id), like SymmetryDataset.
Pre-processing is IDENTICAL to run_e3sym_symmetria.py (inference), so that training
and evaluation see the same input distribution:
  bounding box centered at the origin, unit bounding-box diagonal, random subset of
  n_dense = 10,000 points, voxel_downsample to npoints (512).
As in the original SymmetryDataset used for the previous Symmetria trainings, a
random rotation is applied after normalization (rotate=True); set rotate=False to
train on canonical poses only.
"""
import glob
import lzma
import os.path as osp

import numpy as np
import torch
import pytorch3d.transforms as transforms
from torch.utils.data import Dataset

from .dataset import voxel_downsample


def load_xz(path):
    with lzma.open(path, "rt") as f:
        return np.loadtxt(f, usecols=(0, 1, 2), ndmin=2).astype(np.float32)


def normalize(points):
    lo, hi = points.min(0), points.max(0)
    c = 0.5 * (lo + hi)
    s = float(np.linalg.norm(hi - lo)) or 1.0
    return (points - c) / s


class SymmetriaXZ(Dataset):
    def __init__(self, root, split="train", npoints=512, n_dense=10000, rotate=True,
                 cache=False):
        super().__init__()
        self.npoints = npoints
        self.n_dense = n_dense
        self.rotate = rotate
        self.paths = sorted(glob.glob(osp.join(root, split, "**", "*.xz"), recursive=True))
        if not self.paths:
            raise FileNotFoundError(f"no .xz files under {osp.join(root, split)}")
        # cache=True keeps the normalized clouds in memory (one copy per DataLoader worker:
        # ~0.8 GB per worker for 7,002 objects); off by default
        self.cache = {} if cache else None
        print(f"SymmetriaXZ: {len(self.paths)} objects in {split}")

    def __len__(self):
        return len(self.paths)

    def _cloud(self, index):
        if self.cache is not None and index in self.cache:
            return self.cache[index]
        x = normalize(load_xz(self.paths[index]))
        if self.cache is not None:
            self.cache[index] = x
        return x

    def __getitem__(self, index):
        x = self._cloud(index)
        if len(x) > self.n_dense:
            x = x[np.random.choice(len(x), self.n_dense, replace=False)]
        dense = torch.from_numpy(np.ascontiguousarray(x)).float()
        if self.rotate:
            dense = dense @ transforms.random_rotation()
        points = voxel_downsample(dense, npoints=self.npoints).float()
        model_id = osp.splitext(osp.basename(self.paths[index]))[0]
        return points, model_id
