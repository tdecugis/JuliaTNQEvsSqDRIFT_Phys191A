#!/usr/bin/env python3
"""CNOT counts per circuit: SqDRIFT vs TNQE vs UCCSD (octahedral H6, STO-3G by default).

* SqDRIFT: a qDRIFT circuit for Krylov index k has k*N steps, each exp(-i tau h_i) with h_i drawn
  with probability p_i. Each step is expanded in Jordan-Wigner Pauli rotations and costed with a
  CNOT staircase (scripts/circuit_cost.py). We report E[CNOT per step] = sum_i p_i cost_i and
  k*N*E[...] per circuit. Uses the real term list/probabilities from sqdrift_nnz_curve.py.
* TNQE: the repo's formula Nq^2 + (16 D - 1) Nq - 16 D from notebooks/cost_estimates.ipynb, with
  D = disentangler depth per one-hot state (an input; the notebook plots D = 10, 30, 100).
  This is the circuit to PREPARE one reference state; the Hadamard-test overhead for the H/S
  matrix elements is not included. The formula is unverified.
* UCCSD: literal port of CountCNOTuCCSD (1 Trotter step).

All three are "textbook" staircase counts with no gate cancellation or hardware routing. Depth is
not computed (the circuits are essentially serial, so depth ~ CNOT count).

Output: table on stdout, plots/circuit_cost_<tag>.pdf, datasets/sqdrift_data/circuit_cost_<tag>.json
Run:    python scripts/circuit_cost_compare.py            (add --interleave for alpha/beta-adjacent JW order)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqdrift_nnz_curve as sq  # noqa: E402
from circuit_cost import cnot_tnqe, cnot_uccsd, interleaved_map  # noqa: E402

ROOT = sq.ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(sq.DEFAULT_DATA))
    p.add_argument("--geom-index", type=int, default=15)
    p.add_argument("--t", type=float, default=1.0)
    p.add_argument("--krylov-ks", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--n-excitations", type=int, default=20, help="N used for the bar chart")
    p.add_argument("--n-scan", type=int, nargs="+", default=[5, 10, 20, 50], help="N values for the scaling panel")
    p.add_argument("--tnqe-depths", type=int, nargs="+", default=[10, 30, 100])
    p.add_argument("--interleave", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tag", default="run")
    args = p.parse_args()

    import ffsim
    from pyscf import ao2mo

    chem = sq.load_from_hdf5(args.data, args.geom_index)
    h1, h2 = chem["h1"], chem["h2"]
    norb = h1.shape[0]
    nelec = (chem["nelec_total"] // 2, chem["nelec_total"] - chem["nelec_total"] // 2)
    nq = 2 * norb
    h2_full = ao2mo.restore(1, h2, norb)
    h0_op = ffsim.linear_operator(ffsim.MolecularHamiltonian(h1, h2_full, constant=0.0), norb=norb, nelec=nelec)
    qf_op = sq.build_qf_hamiltonian(h1, h2, norb, tol=1e-12)
    qubit_of = interleaved_map(norb) if args.interleave else None
    terms, probs, lam, n_skip, cnots = sq.prepare_terms(
        qf_op, norb, nelec, h0_op, np.random.default_rng(args.seed), qubit_of=qubit_of)

    mean_step = float(np.dot(probs, cnots))
    std_step = float(np.sqrt(np.dot(probs, (cnots - mean_step) ** 2)))
    print(f"{chem['label']}: {nq} qubits, {len(terms)} qDRIFT terms, lambda={lam:.3f}")
    print(f"CNOTs per qDRIFT step: mean {mean_step:.1f}, std {std_step:.1f}, "
          f"min {cnots.min()}, max {cnots.max()}  (JW order: {'interleaved' if args.interleave else 'block-spin'})\n")

    rows = []
    for k in args.krylov_ks:
        rows.append((f"SqDRIFT k={k} (N={args.n_excitations})", k * args.n_excitations * mean_step))
    for d in args.tnqe_depths:
        rows.append((f"TNQE state prep (D={d})", float(cnot_tnqe(nq, d))))
    uc, _ = cnot_uccsd(norb, nelec[0])
    rows.append(("UCCSD, 1 Trotter step", float(uc)))
    print(f"{'circuit':38s} {'CNOTs':>12s}")
    for name, v in rows:
        print(f"{name:38s} {v:12.0f}")
    scan = {k: [k * n * mean_step for n in args.n_scan] for k in args.krylov_ks}

    out_json = ROOT / "datasets" / "sqdrift_data" / f"circuit_cost_{args.tag}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(dict(label=chem["label"], n_qubits=nq, mean_cnot_per_step=mean_step,
                                        std_cnot_per_step=std_step, rows=rows, n_scan=args.n_scan,
                                        scan={str(k): v for k, v in scan.items()},
                                        interleave=args.interleave), indent=1))
    print(f"\nWrote {out_json}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    colors = [(1.0, 0.7, 0.2)] * len(args.krylov_ks) + [(0.1, 0.8, 0.9)] * len(args.tnqe_depths) + [(0.85, 0.6, 0.85)]
    ax1.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=colors[::-1])
    ax1.set_xscale("log")
    ax1.set_xlabel("CNOTs per circuit (textbook staircase count)")
    ax1.set_title(f"{chem['label']}  ({nq} qubits)", fontsize=9)
    ax1.grid(alpha=0.15, axis="x")
    for k, vals in scan.items():
        ax2.plot(args.n_scan, vals, marker="s", lw=2, label=f"SqDRIFT k={k}")
    for d in args.tnqe_depths:
        ax2.axhline(cnot_tnqe(nq, d), color=(0.1, 0.8, 0.9), ls="--", lw=1.3, alpha=0.8)
        ax2.text(args.n_scan[0], cnot_tnqe(nq, d), f" TNQE D={d}", fontsize=7, va="bottom", color=(0.0, 0.5, 0.6))
    ax2.axhline(uc, color=(0.85, 0.6, 0.85), ls=":", lw=1.5, label="UCCSD (1 step)")
    ax2.set_xlabel("qDRIFT steps N (k=1)")
    ax2.set_ylabel("CNOTs per circuit")
    ax2.set_yscale("log")
    ax2.grid(alpha=0.15)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    out_pdf = ROOT / "plots" / f"circuit_cost_{args.tag}.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    main()
