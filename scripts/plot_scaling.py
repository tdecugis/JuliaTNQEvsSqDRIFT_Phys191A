#!/usr/bin/env python3
"""Plot the SqDRIFT N2 scaling series (scripts/run_n2_scaling.sh) -> plots/n2_scaling.pdf

(a) energy error vs total shots, one curve per active space (8, 10, 12, 14 orbitals)
(b) how much of the space SqDRIFT reaches: sector dimension, unique sampled determinants and the final
    subspace size D, against the number of active orbitals (log scale), with the final error annotated.
Only numpy and matplotlib.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FLOOR, CHEM_ACC = 1e-9, 0.0016


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for f in glob.glob(str(ROOT / "datasets/sqdrift_data/sqdrift_nnz_*_n2scale_*o.npz")):
        m = re.search(r"n2scale_(\d+)o\.npz$", f)
        if not m:
            continue
        d = np.load(f, allow_pickle=True)
        meta = json.loads(str(d["meta"]))
        final = d["sqdrift"][d["sqdrift"][:, 0] >= 1.0][-1]
        runs.append(dict(n=int(m.group(1)), d=d, meta=meta, D=final[4], err=final[5]))
    if not runs:
        raise SystemExit("no datasets/sqdrift_data/sqdrift_nnz_*_n2scale_*o.npz files; run scripts/run_n2_scaling.sh first")
    runs.sort(key=lambda r: r["n"])

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")

    # (0) error vs non-zero parameters D, one curve per active space (median over random subsets)
    ax0.axhspan(FLOOR, CHEM_ACC, color=(0.2, 0.7, 0.4), alpha=0.25, label="Chem. acc.")
    for i, r in enumerate(runs):
        a = r["d"]["sqdrift"]
        fr = np.unique(a[:, 0])
        x = [np.median(a[a[:, 0] == f, 4]) for f in fr]
        y = [np.median(np.maximum(a[a[:, 0] == f, 5], FLOOR)) for f in fr]
        ax0.plot(x, y, marker="s", lw=2, color=plt.cm.viridis(i / max(len(runs) - 1, 1)),
                 label=f"(10e, {r['n']}o)")
        ax0.axvline(r["meta"]["dim"], color=plt.cm.viridis(i / max(len(runs) - 1, 1)), ls=":", lw=1)
        for hf in glob.glob(str(ROOT / f"datasets/hci_data/hci_*_n2scale_{r['n']}o.csv")):  # selected-CI baseline
            with open(hf) as fh:
                rows = [ln.strip().split(",") for ln in fh if ln.strip() and not ln.startswith("#")][1:]
            pts = sorted((float(c[3]), max(float(c[5]), FLOOR)) for c in rows)
            ax0.plot([q[0] for q in pts], [q[1] for q in pts], marker="v", ms=4, lw=1.5, ls="--",
                     color=plt.cm.viridis(i / max(len(runs) - 1, 1)), label=f"HCI (10e, {r['n']}o)")
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlabel("Non-zero parameters D (dotted: full space)")
    ax0.set_ylabel("Energy error vs CASCI (Ha.)")
    ax0.set_title("Error vs non-zero parameters", loc="left", fontsize=10)
    ax0.grid(alpha=0.15)
    ax0.legend(fontsize=8)
    ax1.axhspan(FLOOR, CHEM_ACC, color=(0.2, 0.7, 0.4), alpha=0.25, label="Chem. acc.")
    cmap = plt.cm.viridis
    for i, r in enumerate(runs):
        color = cmap(i / max(len(runs) - 1, 1))
        if "budget" in r["d"].files:
            b = r["d"]["budget"]
            ks = np.unique(b[:, 0])
            x = [np.median(b[b[:, 0] == k, 3]) for k in ks]
            y = [np.median(np.maximum(b[b[:, 0] == k, 7], FLOOR)) for k in ks]
            ax1.plot(x, y, marker="o", lw=2, color=color, label=f"(10e, {r['n']}o), {r['meta']['dim']:,} dets")
        print(f"{r['n']:2d} orbitals: dim {r['meta']['dim']:>10,}  unique sampled {r['meta']['n_unique_dets']:>9,}  "
              f"D {int(r['D']):>10,}  error {r['err']:.2e} Ha")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Total QPU shots")
    ax1.set_ylabel("Energy error vs CASCI (Ha.)")
    ax1.set_title("SqDRIFT error vs shots, N2 at 1.6 A", loc="left", fontsize=10)
    ax1.grid(alpha=0.15)
    ax1.legend(fontsize=8)

    n = [r["n"] for r in runs]
    ax2.plot(n, [r["meta"]["dim"] for r in runs], "k--", marker="s", label="sector dimension")
    ax2.plot(n, [r["D"] for r in runs], marker="o", lw=2, color=(1.0, 0.6, 0.1), label="subspace D (all samples)")
    ax2.plot(n, [r["meta"]["n_unique_dets"] for r in runs], marker="^", lw=2, color=(0.8, 0.3, 0.6),
             label="unique sampled determinants")
    for r in runs:
        ax2.annotate(f"err {max(r['err'], 0):.1e}", (r["n"], r["D"]), textcoords="offset points", xytext=(5, -12), fontsize=8)
    ax2.set_yscale("log")
    ax2.set_xticks(n)
    ax2.set_xlabel("Active orbitals (10 electrons)")
    ax2.set_ylabel("Number of determinants")
    ax2.set_title(f"Coverage at a fixed budget ({runs[0]['meta']['total_shots']:,} shots)", loc="left", fontsize=10)
    ax2.grid(alpha=0.15)
    ax2.legend(fontsize=8)

    out = ROOT / "plots" / "n2_scaling.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
