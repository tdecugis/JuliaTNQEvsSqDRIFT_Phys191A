#!/usr/bin/env python3
"""Classical baseline: selected CI (heat-bath-style selection, PySCF fci.selected_ci) energy error vs the number
of determinants, on the same datasets and geometries as the SqDRIFT runs.

PySCF's SCI keeps a product of selected alpha strings x selected beta strings, so its subspace size
D = n_alpha * n_beta counts the same thing as SqDRIFT's D (both are CI coefficients of a variational
eigenvector). Each select_cutoff epsilon gives one point: smaller epsilon -> more determinants, lower error.
Energies are variational (no perturbative correction), like SqDRIFT's.

Output: datasets/hci_data/hci_<geometry>_<tag>.csv, overlaid by plot_comparisons.py (nnz panel) and
plot_scaling.py (N2 series).

    python scripts/hci_curve.py --tag main                                   # H6, geometry 15
    python scripts/hci_curve.py --data datasets/pyscf_data/n2cas12.hdf5 --geom-index 1 --tag n2scale_12o
STATUS: written without being executed (uses pyscf.fci.selected_ci).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqdrift_nnz_curve as sq  # noqa: E402  (same dataset loader)

ROOT = sq.ROOT
DEFAULT_CUTOFFS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(sq.DEFAULT_DATA))
    p.add_argument("--geom-index", type=int, default=15)
    p.add_argument("--cutoffs", type=float, nargs="+", default=DEFAULT_CUTOFFS, help="select_cutoff values")
    p.add_argument("--tag", default="run")
    args = p.parse_args()

    from pyscf import ao2mo, fci
    from pyscf.fci import selected_ci

    chem = sq.load_from_hdf5(args.data, args.geom_index)
    h1 = chem["h1"]
    norb = h1.shape[0]
    h2 = ao2mo.restore(1, chem["h2"], norb)
    nelec = (chem["nelec_total"] // 2, chem["nelec_total"] - chem["nelec_total"] // 2)
    dim = math.comb(norb, nelec[0]) * math.comb(norb, nelec[1])
    e_ref = chem["e_fci_ref"]
    if e_ref is None:
        e_ref = fci.direct_spin1.FCI().kernel(h1, h2, norb, nelec)[0] + chem["e_nuc"]
    print(f"{chem['label']}: norb={norb}, nelec={nelec}, full space {dim:,}, E_ref = {e_ref:.10f} Ha")

    stem = Path(chem["label"]).stem
    outdir = ROOT / "datasets" / "hci_data"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"hci_{stem}_{args.tag}.csv"
    meta = dict(label=chem["label"], dim=dim, norb=norb, nelec=list(nelec), e_ref=e_ref, e_nuc=chem["e_nuc"],
                method="pyscf.fci.selected_ci (variational, no PT2)")

    with open(out, "w", newline="") as f:
        f.write("# " + json.dumps(meta) + "\n")
        w = csv.writer(f)
        w.writerow(["select_cutoff", "n_alpha", "n_beta", "D", "energy_Ha", "error_Ha", "seconds"])
        for cut in sorted(args.cutoffs, reverse=True):
            t0 = time.time()
            solver = selected_ci.SCI()
            solver.select_cutoff = cut
            solver.ci_coeff_cutoff = cut
            e, civec = solver.kernel(h1, h2, norb, nelec)
            strs = getattr(civec, "_strs", None)
            if strs is not None:
                na, nb = len(strs[0]), len(strs[1])
            else:  # fallback: count stored coefficients
                na, nb = civec.shape
            e_tot = float(e) + chem["e_nuc"]
            dt = time.time() - t0
            w.writerow([cut, na, nb, na * nb, e_tot, e_tot - e_ref, round(dt, 2)])
            f.flush()
            print(f"  cutoff {cut:8.1e}: D = {na * nb:>10,} ({na} x {nb})  error = {e_tot - e_ref:.3e} Ha  [{dt:.1f}s]",
                  flush=True)
            if na * nb >= dim:  # reached the full space: smaller cutoffs change nothing
                break
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
