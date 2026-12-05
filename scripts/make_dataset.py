#!/usr/bin/env python3
"""Generate a PySCF dataset (integrals + reference energies) for a new molecule, in the SAME HDF5 layout that
subroutines/ChemData.jl (ReadIn, used by TNQE) and scripts/sqdrift_nnz_curve.py (load_from_hdf5) read.

Unlike subroutines/RunPySCF.py it supports a frozen core / active space (needed for N2): the stored h1e is
the active-space effective one-body operator, h2e the active-space two-body integrals (full 4-index, chemist
order), "nuc" the constant = nuclear repulsion + frozen-core energy, and "e_fci" the TOTAL CASCI energy (exact
within the active space, i.e. the reference both methods are compared against). With no frozen core and all
orbitals active this is ordinary FCI.

Presets (or give --atoms / --bonds / --basis / --ncas / --nelecas yourself):
    n2       N2, STO-3G, 2 frozen 1s cores -> (10e, 8o) = 16 qubits; N-N = 0.8 ... 3.0 A
    n2val    N2, STO-3G, valence active space (6e, 6o) = 12 qubits (the triple bond); same geometries, H6-like cost
    h8       linear H8 chain, STO-3G, all electrons -> (8e, 8o) = 16 qubits; H-H = 0.5 ... 3.0 A
    h10      linear H10 chain, STO-3G, all electrons -> (10e, 10o) = 20 qubits, 63,504 determinants
    n2cas10  N2, 6-31G, frozen cores, (10e, 10o), N-N = 0.8 ... 3.0 A   (SqDRIFT + HCI only; too big for TNQE)
    n2cas12  N2, 6-31G, (10e, 12o) at 1.6 A
    n2cas14  N2, 6-31G, (10e, 14o) at 1.6 A

Writes:
    configs/xyz_files/<name>/<bond>.xyz          one file per geometry
    configs/pyscf_configs/<name>.ini             geometry list (read by the TNQE scripts and sqdrift_pes.py)
    datasets/pyscf_data/<name>.hdf5              the dataset

Run (needs numpy, h5py, pyscf), e.g.:   python scripts/make_dataset.py n2
STATUS: written without being executed. The script checks itself: for each geometry it recomputes the
energy of the stored Hamiltonian's ground state and compares it with the stored e_fci.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

PRESETS = {
    "n2": dict(atoms="n2", bonds=np.round(np.arange(0.8, 3.0001, 0.1), 2), basis="sto-3g", ncas=8, nelecas=10),
    "n2val": dict(atoms="n2", bonds=np.round(np.arange(0.8, 3.0001, 0.1), 2), basis="sto-3g", ncas=6, nelecas=6),
    "h8": dict(atoms="h8chain", bonds=np.round(np.arange(0.5, 3.0001, 0.1), 2), basis="sto-3g", ncas=8, nelecas=8),
    "h10": dict(atoms="h10chain", bonds=np.round(np.arange(0.5, 3.0001, 0.1), 2), basis="sto-3g", ncas=10, nelecas=10),
    # 10 orbitals: all N2 geometries (CASCI on 63,504 determinants is quick), so it also has a PE curve
    "n2cas10": dict(atoms="n2", bonds=np.round(np.arange(0.8, 3.0001, 0.1), 2), basis="6-31g", ncas=10, nelecas=10),
    "n2cas12": dict(atoms="n2", bonds=[1.6], basis="6-31g", ncas=12, nelecas=10),
    "n2cas14": dict(atoms="n2", bonds=[1.6], basis="6-31g", ncas=14, nelecas=10),
}


def xyz_text(atoms, r):
    if atoms == "n2":
        coords = [("N", 0.0, 0.0, 0.0), ("N", 0.0, 0.0, r)]
    elif atoms in ("h8chain", "h10chain"):
        n = int(atoms[1:-5])  # number of H atoms in the linear chain
        coords = [("H", 0.0, 0.0, i * r) for i in range(n)]
    else:
        raise ValueError(f"unknown geometry family {atoms}")
    lines = [str(len(coords)), ""] + [f"{a} {x:.8f} {y:.8f} {z:.8f}" for a, x, y, z in coords]
    return "\n".join(lines) + "\n"


def run_geometry(xyz_path, basis, ncas, nelecas, dm_prev):
    from pyscf import ao2mo, fci, gto, mcscf, scf

    mol = gto.M(atom=str(xyz_path), basis=basis, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.max_cycle = 300
    mf.kernel(dm0=dm_prev)
    if not mf.converged:  # fall back to a second-order solver from the current point
        mf = mf.newton()
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    if not mf.converged:
        print(f"  WARNING: RHF did not converge for {xyz_path.name}")

    nmo = mf.mo_coeff.shape[1]
    ncas = nmo if ncas is None else ncas
    nelecas = mol.nelectron if nelecas is None else nelecas
    nelec = (nelecas // 2, nelecas - nelecas // 2)

    cas = mcscf.CASCI(mf, ncas, nelec)               # frozen core = lowest (N - nelecas)/2 RHF orbitals
    h1, ecore = cas.get_h1eff()                      # effective one-body operator, constant (E_nuc + E_core)
    h2 = ao2mo.restore(1, cas.get_h2eff(), ncas)     # full 4-index (pq|rs) in the active orbitals

    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    # Several roots: near dissociation the lowest states are almost degenerate and a single-root solve can
    # settle on a higher one. Keep the lowest (skipped for very large spaces to save time).
    ndet = math.comb(ncas, nelec[0]) * math.comb(ncas, nelec[1])
    solver.nroots = 3 if ndet <= 1_000_000 else 1
    e_cas, civec = solver.kernel(h1, h2, ncas, nelec)
    if solver.nroots > 1:
        i0 = int(np.argmin(e_cas))
        e_cas, civec = e_cas[i0], civec[i0]
    e_total = float(e_cas + ecore)

    strs = fci.cistring.make_strings(range(ncas), nelec[0])
    info = dict(
        e_rhf=float(mf.e_tot), e_fci=e_total, fci_vec=np.asarray(civec), h1e=np.asarray(h1), h2e=np.asarray(h2),
        nuc=float(ecore), nel=int(nelecas), e_mo=np.asarray(mf.mo_energy[cas.ncore:cas.ncore + ncas]),
        fci_str=[bin(int(x)) for x in strs], fci_addr=[int(fci.cistring.str2addr(ncas, nelec[0], int(x))) for x in strs],
        ncore=int(cas.ncore), ncas=int(ncas),
    )

    # Self-check: the stored (h1, h2, nuc) and the stored vector must reproduce e_fci on their own.
    e_check = fci.direct_spin1.energy(h1, h2, civec, ncas, nelec) / np.vdot(civec, civec) + ecore
    if abs(e_check - e_total) > 1e-8:
        raise RuntimeError(f"self-check failed for {xyz_path.name}: {e_check} vs {e_total}")
    return info, mf.make_rdm1()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("preset", nargs="?", choices=sorted(PRESETS), help="one of the presets (or use the options)")
    p.add_argument("--name", default=None, help="dataset name (default: the preset name)")
    p.add_argument("--atoms", choices=["n2", "h8chain", "h10chain"], default=None)
    p.add_argument("--bonds", type=float, nargs="+", default=None, help="bond lengths in Angstrom")
    p.add_argument("--basis", default=None)
    p.add_argument("--ncas", type=int, default=None, help="active orbitals (default: all)")
    p.add_argument("--nelecas", type=int, default=None, help="active electrons (default: all)")
    args = p.parse_args()

    cfg = dict(PRESETS[args.preset]) if args.preset else {}
    for k in ("atoms", "bonds", "basis", "ncas", "nelecas"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    name = args.name or args.preset
    if not name or "atoms" not in cfg or "bonds" not in cfg or "basis" not in cfg:
        raise SystemExit("give a preset, or --name, --atoms, --bonds and --basis")

    import h5py

    stems = [f"{float(r):.2f}" for r in cfg["bonds"]]
    xyz_dir = ROOT / "configs" / "xyz_files" / name
    xyz_dir.mkdir(parents=True, exist_ok=True)
    for r, s in zip(cfg["bonds"], stems):
        (xyz_dir / f"{s}.xyz").write_text(xyz_text(cfg["atoms"], float(r)))

    ini = ROOT / "configs" / "pyscf_configs" / f"{name}.ini"
    ini.write_text(
        "[MOLECULE PROPERTIES]\n\n"
        f"mol_name = {name}\n\n"
        "[CALCULATION PARAMETERS]\n\n"
        f"basis = {cfg['basis']}\n\n"
        f"active_norb = {cfg.get('ncas')}\n\n"
        f"active_nel = {cfg.get('nelecas')}\n\n"
        "[GEOMETRIES]\n\n"
        f"xyz_folder = {name}\n\n"
        f"xyz_files = {','.join(stems)}\n"
    )

    out = ROOT / "datasets" / "pyscf_data" / f"{name}.hdf5"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Same group naming as RunPySCF.py (the key's file stem becomes the geometry label in the SqDRIFT outputs)
    keys = [f"../configs/xyz_files/{name}/{s}.xyz" for s in stems]
    strdt = h5py.string_dtype()

    print(f"{name}: {cfg['atoms']}, basis {cfg['basis']}, active space ({cfg.get('nelecas')}e, {cfg.get('ncas')}o), "
          f"{len(stems)} geometries -> {out}")
    dm_prev = None
    with h5py.File(out, "w") as f:
        f.create_dataset("mol_name", data=name)
        f.create_dataset("basis", data=cfg["basis"])
        f.create_dataset("geometries", data=np.array(keys, dtype=object), dtype=strdt)
        for s, key in zip(stems, keys):
            t0 = time.time()
            # Start each SCF from the previous geometry's density, as RunPySCF does with init_prev.
            info, dm_prev = run_geometry(xyz_dir / f"{s}.xyz", cfg["basis"], cfg.get("ncas"), cfg.get("nelecas"), dm_prev)
            g = f.create_group(key)
            for k in ("e_rhf", "e_fci", "nuc", "nel"):
                g.create_dataset(k, data=info[k])
            for k in ("fci_vec", "h1e", "h2e", "e_mo"):
                g.create_dataset(k, data=info[k])
            g.create_dataset("fci_str", data=np.array(info["fci_str"], dtype=object), dtype=strdt)
            g.create_dataset("fci_addr", data=np.array(info["fci_addr"]))
            g.create_dataset("t2", data=np.zeros(1))  # read by ReadIn, unused by these scripts
            print(f"  {s} A: E_RHF = {info['e_rhf']:.8f}  E_ref = {info['e_fci']:.8f}  "
                  f"(core {info['ncore']}, active {info['ncas']})  [{time.time() - t0:.1f}s]", flush=True)
    print(f"Wrote {out}\nWrote {ini}")


if __name__ == "__main__":
    main()
