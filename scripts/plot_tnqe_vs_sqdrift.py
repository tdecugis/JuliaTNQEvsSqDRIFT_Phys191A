#!/usr/bin/env python3
"""Overlay TNQE (and DMRG) with SqDRIFT: energy error vs number of non-zero parameters.

Inputs
------
* TNQE CSV   : written by scripts/export_tnqe_nnz.jl (columns series,index,nnz,energy_Ha,error_Ha).
* SqDRIFT npz: written by scripts/sqdrift_nnz_curve.py (arrays sqdrift, sqdrift_sym, [ideal, ideal_sym];
               columns frac, repeat, d_alpha, d_beta, D, error_Ha; plus JSON `meta`).

Only numpy and matplotlib are needed (no h5py / Julia).

Usage
-----
    python scripts/plot_tnqe_vs_sqdrift.py                      # newest files in datasets/*
    python scripts/plot_tnqe_vs_sqdrift.py --tnqe-csv X.csv --sqdrift-npz Y.npz --logy --logx
    python scripts/plot_tnqe_vs_sqdrift.py --tnqe-index 1 5 --dmrg-index 1 13 --band

What is on each axis
--------------------
x, TNQE/DMRG : CountNonZeros = QN-allowed tensor slots over all MPS states and sites.
x, SqDRIFT   : D = d_alpha * d_beta, the number of CI coefficients in the SQD eigenvector.
These are different kinds of "parameters" (optimised tensor entries vs diagonalisation
coefficients); see the discussion in the chat / sqdrift_nnz_curve.py docstring.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FLOOR = 1e-12  # floor for log-scale plotting of (possibly ~0 or slightly negative) errors

SQ_SERIES = [
    ("sqdrift", "SqDRIFT", (1.0, 0.7, 0.2), "s"),
    ("sqdrift_sym", "SqDRIFT (spin-symmetrized)", (0.8, 0.3, 0.6), "D"),
    ("ideal", "SQD, ideal sampling", (0.5, 0.5, 0.5), "o"),
    ("ideal_sym", "SQD, ideal sampling (sym.)", (0.7, 0.7, 0.7), "^"),
]


def newest(directory, pattern):
    files = sorted(Path(directory).glob(pattern), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"No files matching {directory}/{pattern}; pass the path explicitly.")
    return files[-1]


def read_tnqe_csv(path):
    """Return {series: array[index, nnz, energy, error]} and the header comment."""
    rows, comment = {}, ""
    with open(path) as f:
        lines = []
        for line in f:
            if line.startswith("#"):
                comment = line[1:].strip()
            elif line.strip():
                lines.append(line)
    for r in csv.DictReader(lines):
        rows.setdefault(r["series"], []).append(
            (int(r["index"]), float(r["nnz"]), float(r["energy_Ha"]), float(r["error_Ha"]))
        )
    return {k: np.array(v) for k, v in rows.items()}, comment


def select(arr, lo, hi):
    """Select rows whose 1-based `index` column lies in [lo, hi] (inclusive), like Julia's a[lo:hi]."""
    if arr is None:
        return None
    m = (arr[:, 0] >= lo) & (arr[:, 0] <= hi)
    return arr[m]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tnqe-csv", default=None)
    p.add_argument("--sqdrift-npz", default=None)
    p.add_argument("--tnqe-index", type=int, nargs=2, default=[2, 4], metavar=("LO", "HI"),
                   help="1-based index range of TNQE points to plot (notebook default 2 4 = M=2..4)")
    p.add_argument("--dmrg-index", type=int, nargs=2, default=[5, 13], metavar=("LO", "HI"),
                   help="1-based index range of DMRG points (notebook default 5 13 = chi=8..16)")
    p.add_argument("--no-dmrg", action="store_true")
    p.add_argument("--series", nargs="+", default=None,
                   help="SqDRIFT series to show (default: all present). Choices: sqdrift sqdrift_sym ideal ideal_sym")
    p.add_argument("--scatter", action="store_true", help="show individual SqDRIFT subsamples (faint dots)")
    p.add_argument("--band", action="store_true", help="shade the 10-90%% range of SqDRIFT repeats")
    p.add_argument("--logy", action="store_true")
    p.add_argument("--logx", action="store_true")
    p.add_argument("--xlim", type=float, nargs=2, default=None)
    p.add_argument("--ylim", type=float, nargs=2, default=None)
    p.add_argument("--out", default=None, help="output PDF (default plots/tnqe_vs_sqdrift_<stem>.pdf)")
    p.add_argument("--png", action="store_true", help="also write a PNG next to the PDF")
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv_path = Path(args.tnqe_csv) if args.tnqe_csv else newest(ROOT / "datasets" / "tnqe_data", "*_tnqe_nnz_*.csv")
    npz_path = Path(args.sqdrift_npz) if args.sqdrift_npz else newest(ROOT / "datasets" / "sqdrift_data", "*.npz")
    print(f"TNQE   : {csv_path}")
    print(f"SqDRIFT: {npz_path}")

    tnqe, comment = read_tnqe_csv(csv_path)
    sq = np.load(npz_path, allow_pickle=True)
    meta = json.loads(str(sq["meta"]))

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    floor = FLOOR if args.logy else -np.inf
    if not args.logy:
        ax.axhline(0.0, color="k", lw=1)
    ax.axhspan(FLOOR if args.logy else 0.0, 0.0016, color=(0.2, 0.7, 0.4), alpha=0.25, label="Chem. acc.")

    # --- SqDRIFT (median over the random subsamples at each sampled-fraction) ---
    names = args.series or [n for n, *_ in SQ_SERIES]
    for name, label, color, marker in SQ_SERIES:
        if name not in names or name not in sq.files:
            continue
        arr = sq[name]
        frac, D, err = arr[:, 0], arr[:, 4], np.maximum(arr[:, 5], floor)
        fr = np.unique(frac)
        mD = np.array([np.median(D[frac == f]) for f in fr])
        mE = np.array([np.median(err[frac == f]) for f in fr])
        if args.scatter:
            ax.scatter(D, err, s=10, alpha=0.2, color=color, linewidths=0)
        if args.band:
            lo = np.array([np.percentile(err[frac == f], 10) for f in fr])
            hi = np.array([np.percentile(err[frac == f], 90) for f in fr])
            ax.fill_between(mD, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(mD, mE, marker=marker, ms=5, lw=2.2, color=color, label=label)

    # --- DMRG and TNQE (same selection as the notebook's nnz_comparison plot) ---
    if not args.no_dmrg and "dmrg" in tnqe:
        d = select(tnqe["dmrg"], *args.dmrg_index)
        if len(d):
            ax.plot(d[:, 1], np.maximum(d[:, 3], floor), marker="d", ms=5.5, lw=2.8,
                    color=(0.2, 0.5, 0.9), label="DMRG")
    if "tnqe_givens" in tnqe:
        t = select(tnqe["tnqe_givens"], *args.tnqe_index)
        if len(t):
            ax.plot(t[:, 1], np.maximum(t[:, 3], floor), marker="h", ms=6, lw=2.8,
                    color=(0.1, 0.8, 0.9), label="TNQE (Givens)")
            for row in t:  # annotate with the number of MPS states M
                ax.annotate(f"M={int(row[0])}", (row[1], max(row[3], floor)), textcoords="offset points",
                            xytext=(5, 6), fontsize=8, color=(0.05, 0.5, 0.6))

    ax.axvline(meta["dim"], color="k", ls=":", lw=1, label=f"Full CI space ({meta['dim']})")

    if args.logy:
        ax.set_yscale("log")
    if args.logx:
        ax.set_xscale("log")
    if args.xlim:
        ax.set_xlim(*args.xlim)
    if args.ylim:
        ax.set_ylim(*args.ylim)
    ax.set_xlabel("Non-zero parameters", fontsize=12)
    ax.set_ylabel("Energy error (Ha.)", fontsize=12)
    ax.set_title(f"{meta['label']}: TNQE vs SqDRIFT\n"
                 f"SqDRIFT: N={meta['n_excitations']}, N_r={meta['n_randomizations']}, S={meta['shots']}, "
                 f"k={meta['krylov_ks']}, t={meta['t']}", fontsize=9)
    ax.grid(alpha=0.15)
    ax.legend(fontsize=9)
    fig.tight_layout()

    out = Path(args.out) if args.out else ROOT / "plots" / f"tnqe_vs_sqdrift_{npz_path.stem}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Wrote {out}")
    if args.png:
        fig.savefig(out.with_suffix(".png"), dpi=200)
        print(f"Wrote {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
