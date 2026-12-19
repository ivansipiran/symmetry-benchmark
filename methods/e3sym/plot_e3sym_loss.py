#!/usr/bin/env python3
"""
Training-loss curves of E3Sym retrained on Symmetria (supplementary material, point E).

Reads the log.txt files written by train_symmetry.py (one line per iteration:
"<<< [it]: train_loss: value") and plots, per epoch, the median and the
interquartile range of the iteration losses (log scale; the raw losses have
heavy outliers).

  python plot_e3sym_loss.py \
      --log "thre=0.05, min_cluster=72"=log_symmetry/train/2024-12-12-16-45/logs/log.txt \
      --log "thre=0.01, min_cluster=32"=log_symmetry_001_32/train/2025-01-03-16-27/logs/log.txt \
      --epochs 100 --out e3sym_symmetria_loss.pdf
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAT = re.compile(r"<<<\s*\[(\d+)\]:\s*train_loss:\s*([0-9.eE+-]+)")


def read(path):
    it, loss = [], []
    with open(path) as fh:
        for line in fh:
            m = PAT.search(line)
            if m:
                it.append(int(m.group(1)))
                loss.append(float(m.group(2)))
    return np.array(it), np.array(loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True, help="LABEL=path/to/log.txt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default="e3sym_symmetria_loss.pdf")
    opt = ap.parse_args()

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for spec in opt.log:
        label, path = spec.split("=", 1)
        it, loss = read(path)
        per_epoch = int(np.ceil(len(loss) / opt.epochs))
        ep = np.arange(len(loss)) // per_epoch
        e = np.unique(ep)
        med = np.array([np.median(loss[ep == k]) for k in e])
        q1 = np.array([np.percentile(loss[ep == k], 25) for k in e])
        q3 = np.array([np.percentile(loss[ep == k], 75) for k in e])
        line, = ax.plot(e + 1, med, lw=1.5, label=label)
        ax.fill_between(e + 1, q1, q3, color=line.get_color(), alpha=0.2, lw=0)
        print(f"{label}: {len(loss)} iterations, {per_epoch} per epoch; "
              f"median loss epoch 1 = {med[0]:.4f}, last epoch = {med[-1]:.4f}, "
              f"IQR last epoch = [{q1[-1]:.4f}, {q3[-1]:.4f}]")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss (median, IQR)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(opt.out)
    print("saved", opt.out)


if __name__ == "__main__":
    main()
