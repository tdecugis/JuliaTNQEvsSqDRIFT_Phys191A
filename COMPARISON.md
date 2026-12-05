# TNQE vs SqDRIFT vs selected CI

Built on Oskar Leimkuhler's [TNQE-Julia](https://github.com/oskar-leimkuhler/TNQE-Julia) (MIT license). This fork
adds a comparison of TNQE with SqDRIFT (randomized sample-based Krylov quantum diagonalization, arXiv:2508.02578)
and a classical selected-CI baseline (HCI). Changes to the original code: `subroutines/Optimizer.jl` (ITensors
compatibility lookup) and `subroutines/SubspaceData.jl` (Hamiltonian built directly in the electron-number sector).

## What is compared

One summary figure per molecule, `plots/cost_<tag>_summary.pdf`, with three panels:

| Panel | Question |
|---|---|
| (a) energy error vs non-zero parameters | How large a classical description reaches a given accuracy? TNQE: MPS tensor entries; DMRG: same, growing bond dimension; SqDRIFT and HCI: number of CI coefficients D |
| (b) energy error vs total QPU shots | How much quantum measurement does a given accuracy cost? (TNQE shots come from a worst-case cost model) |
| (c) energy error along the potential energy curve | Does the accuracy hold up as bonds stretch and correlation grows? |

Errors are measured against the exact energy of the same Hamiltonian (FCI, or CASCI within the active space).
Figure titles list only the methods that have data in that figure.

| Molecule (tag) | Space | Methods |
|---|---|---|
| H6 octahedron (`main`) | STO-3G, 6 orbitals, 12 qubits, 400 determinants | TNQE + DMRG, SqDRIFT, HCI, stored UCCSD PE curve |
| H2O double stretch (`h2o-main`) | STO-3G, 7 orbitals, 14 qubits, 441 determinants | TNQE + DMRG, SqDRIFT, HCI |
| N2 (`n2cas10-main`) | 6-31G, frozen 1s, (10e, 10o), 20 qubits, 63,504 determinants | SqDRIFT, HCI |
| H8 chain (`h8-main`) | STO-3G, 8 orbitals, 16 qubits, 4,900 determinants | SqDRIFT, HCI |

## How to run

Requirements: Julia 1.10.x (for TNQE; uses this repo's `Project.toml` / `Manifest.toml`) and Python with numpy,
scipy, h5py, matplotlib, pyscf, ffsim and qiskit-fermions. Activate both in your shell first.

```bash
bash scripts/run_four.sh                              # all four, one after another (or e.g.: bash scripts/run_four.sh h6 h8)
nohup bash scripts/run_four.sh > run_four.out 2>&1 &  # to keep it running after closing the terminal
PARALLEL=1 bash scripts/run_four.sh                   # all four at once, on a machine with many cores
```
Roughly 5-10 h one after another on 4 cores (16 GB RAM recommended), or 1-3 h all at once on 128 cores
(about 15-40 GB).

One molecule with full control: `SYSTEM=h2o STAGES="tnqe sqdrift plots" bash scripts/run_all.sh`
(stages: `tnqe`, `sweep`, `sqdrift`, `plots`). Redraw a figure only: `SYSTEM=h2o bash scripts/make_plots.sh`.

## Scripts

| File | Role |
|---|---|
| `scripts/run_four.sh` | runs the four molecules |
| `scripts/run_all.sh` | one molecule, selected stages (`SYSTEM=h6/h2o/n2/n2val/n2cas10/h8/h10`) |
| `scripts/tnqe_run.jl` | TNQE (+ DMRG baseline) at one geometry (`systems.jl` lists the molecules) |
| `scripts/sqdrift_nnz_curve.py`, `sqdrift_pes.py` | SqDRIFT at one geometry / along the PE curve |
| `scripts/hci_curve.py` | selected-CI baseline (PySCF) |
| `scripts/make_dataset.py` | integrals and reference energies for new molecules (frozen core / active space) |
| `scripts/make_plots.sh`, `plot_comparisons.py` | figures |
| `scripts/run_n2_scaling.sh`, `plot_scaling.py` | optional SqDRIFT + HCI scaling on N2 with 8-14 active orbitals |
| `scripts/env.sh` | shared environment (run tags, threads) |

## Settings and limits to keep in mind

- **qDRIFT step angle.** SqDRIFT runs use `--tau 1.0`: the number of qDRIFT steps is chosen per geometry so each
  step rotates by about 1 rad. With a fixed step count the angle can land near pi, where sampling stalls (this
  caused two bad H6 points at radius 1.5 and 1.6 A in earlier runs).
- **Small spaces.** H6 and H2O have only 400-441 determinants, so SqDRIFT and HCI can sample the whole space; the
  larger N2 and H8 spaces are where the methods differ.
- **TNQE size limit.** This TNQE code stores full 4^N state vectors, so 8 spatial orbitals is its practical limit.
- **Stored PE curves.** The TNQE PE curves for H6 and H2O are the repo's original runs; N2 and H8 have no TNQE curve.
- **Reference states near dissociation.** Where the stored CASCI energy is a slightly higher, near-degenerate
  state, errors are measured against the lower exact eigenvalue and a warning is printed.
- **Shot model.** TNQE's shot counts use the cost notebook's bound, calls x (||h||_1^2/delta_H^2 + 1/delta_S^2).
