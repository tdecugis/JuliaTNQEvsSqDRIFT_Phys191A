#!/usr/bin/env python3
"""SqDRIFT potential-energy curve at a FIXED sampling budget (companion to the TNQE/UCCSD PE curves).

Runs the same pipeline as sqdrift_nnz_curve.py (via its run_geometry()) at every requested geometry
of the octahedral-H6 / STO-3G dataset, with identical settings and total shot budget

    total_shots = N_r * len(krylov_ks) * shots_per_circuit        (printed and stored)

and records the energy error of the SQD ground state built from ALL sampled determinants.
All sqdrift_nnz_curve.py options apply (--n-randomizations, --shots, --krylov-ks, --n-excitations,
--depol-per-cnot, --workers, --seed, --data, --tag, ...). Extra options: --ini, --geoms.

Output: datasets/sqdrift_data/sqdrift_pes_<tag>.csv  (one row per geometry). Plot together with the
TNQE and UCCSD curves using:  python scripts/plot_comparisons.py --which pes

Example (budget matched to ~0.77M shots):
    python scripts/sqdrift_pes.py --n-randomizations 500 --shots 512 --workers 8 --tag budget_a
STATUS: written without being executed (see sqdrift_nnz_curve.py).
"""
from __future__ import annotations

import configparser
import copy
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sqdrift_nnz_curve as sq  # noqa: E402

ROOT = sq.ROOT
DEFAULT_INI = ROOT / "configs" / "pyscf_configs" / "h6_octahedron_sto3g.ini"
DEFAULT_GEOMS = [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]  # same as the TNQE PE-curve runs


def read_radii(ini_path):
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(ini_path)
    return [float(x) for x in cp["GEOMETRIES"]["xyz_files"].split(",")]


def main():
    p = sq.build_parser()
    p.add_argument("--ini", default=str(DEFAULT_INI), help="config with the radii (xyz_files) of the dataset")
    p.add_argument("--geoms", type=int, nargs="+", default=DEFAULT_GEOMS, help="1-based geometry indices (Julia n_x)")
    p.add_argument("--bond-factor", type=float, default=math.sqrt(2.0),
                   help="plotted bond length = ini value * this (H6 octahedron: sqrt(2); H2O stretch: 1)")
    args = p.parse_args()

    # Only the final (all-samples) energy is needed per geometry:
    args.fractions, args.repeats, args.no_budget, args.ideal = [1.0], 1, True, False

    radii = read_radii(args.ini)
    outdir = ROOT / "datasets" / "sqdrift_data"
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"sqdrift_pes_{args.tag or 'run'}.csv"

    header = dict(n_excitations=args.n_excitations, n_randomizations=args.n_randomizations, shots=args.shots,
                  krylov_ks=args.krylov_ks, t=args.t, depol_per_cnot=args.depol_per_cnot, seed=args.seed,
                  total_shots=args.n_randomizations * len(args.krylov_ks) * args.shots)
    cols = ["n_x", "radius", "bond_length", "e_exact", "e_nuc", "error", "error_sym", "D", "D_sym",
            "n_unique", "total_shots", "mean_cnot_step", "hf_overlap", "lam", "tau"]
    print(f"Total shot budget per geometry: {header['total_shots']}")
    failed = []

    with open(out_path, "w", newline="") as f:
        f.write("# " + json.dumps(header) + "\n")
        w = csv.writer(f)
        w.writerow(cols)
        for n_x in args.geoms:
            a = copy.copy(args)
            a.seed = args.seed + n_x
            try:
                chem = sq.load_from_hdf5(args.data, n_x)
                results, meta = sq.run_geometry(a, chem, np.random.default_rng(a.seed), verbose=False)
            except Exception as exc:  # keep going: one bad geometry should not lose the others
                import traceback

                traceback.print_exc()
                print(f"n_x={n_x}: FAILED ({type(exc).__name__}: {exc}); continuing", flush=True)
                failed.append(n_x)
                continue
            row, row_s = results["sqdrift"][-1], results.get("sqdrift_sym", [None])[-1]
            radius = radii[n_x - 1]
            w.writerow([n_x, radius, radius * args.bond_factor, meta["e_exact"], meta["e_nuc"],
                        row[5], (row_s[5] if row_s is not None else ""), int(row[4]),
                        (int(row_s[4]) if row_s is not None else ""), meta["n_unique_dets"],
                        meta["total_shots"], meta["mean_cnot_per_step"], meta["hf_overlap"], meta["lam"],
                        meta["tau"]])
            f.flush()
            print(f"n_x={n_x:2d} r={radius:.2f}  error={row[5]:.3e} Ha  D={int(row[4])}  "
                  f"unique dets={meta['n_unique_dets']}/{meta['dim']}  |<HF|GS>|^2={meta['hf_overlap']:.3f}  "
                  f"lambda={meta['lam']:.2f} tau={meta['tau']:.3f}", flush=True)
    print(f"Wrote {out_path}")
    if failed:
        print(f"FAILED geometries (n_x): {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
