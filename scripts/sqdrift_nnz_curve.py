#!/usr/bin/env python3
"""
Energy error vs. number of non-zero parameters for SqDRIFT
(randomized sample-based Krylov quantum diagonalization).

Paper: Piccinelli et al., "Quantum chemistry with provable convergence via randomized
sample-based Krylov quantum diagonalization", arXiv:2508.02578.

This is the SqDRIFT counterpart of the "Energy error vs. Non-zero parameters" plot made by
notebooks/demo_tnqe.ipynb (plots/nnz_comparison_*.pdf), on the same molecule/geometry by
default (octahedral H6, STO-3G, radius 1.2 A, i.e. n_x = 15 in the PySCF dataset).

What is simulated (noiseless, exact state vectors in the fixed (N_alpha, N_beta) sector):

  1. H = sum_T  (1/2) * h_T,  h_T = c_T T + conj(c_T) T^dagger, one h_T per fermionic
     excitation term T (a^dag_p a_q or a^dag_p a^dag_r a_s a_q). Each h_T is normalised so that
     its largest |eigenvalue| is 1, giving qDRIFT weights c_i = (1/2) ||h_T||, lambda = sum c_i,
     and sampling probabilities p_i = c_i / lambda.
  2. For each Krylov index k in {1,2,3}: N_r independent qDRIFT circuits, each a product of
     k*N randomly drawn exp(-i tau h_hat_i) with tau = lambda*t/N, applied to the Hartree-Fock
     state. S bitstrings are sampled from each final state. (k = 0, the HF state, is added.)
  3. The sampled determinants are split into alpha / beta strings; the SQD subspace is the
     product of the unique alpha strings and unique beta strings, D = d_alpha * d_beta.
     H is projected on that subspace and diagonalised.
  4. Following the paper (their Fig. 4a), the error-vs-D curve is made from random subsets
     (10%..100%) of the unique sampled determinants, repeated several times.

"Non-zero parameters" is defined here as D = d_alpha * d_beta, the number of CI coefficients
of the SQD eigenvector. That is the natural analogue of the MPS non-zero parameter count in the
TNQE plot, but it is a different kind of parameter (CI coefficients vs. MPS tensor entries),
so treat cross-method comparisons with care.

Library roles:
  * qiskit-fermions: builds the molecular Hamiltonian as a FermionOperator from the integrals
    and supplies the term list (simplify / raw term arrays).
  * ffsim: exact fermionic simulator. Linear operators for H and for each term, the
    Hartree-Fock state, and the reference ground-state energy.

Additions used by the TNQE-vs-SqDRIFT cost comparisons (see scripts/plot_comparisons.py):
  * budget / budget_sym arrays in the .npz: energy error vs. TOTAL SHOTS (random subsets of the
    N_r circuits per Krylov index; columns budget_frac,repeat,n_circuits,total_shots,d_alpha,
    d_beta,D,error_Ha). Control with --budgets / --no-budget.
  * Jordan-Wigner CNOT counts per qDRIFT circuit (scripts/circuit_cost.py), stored in meta.
  * --depol-per-cnot eps: global-depolarising noise, circuit fidelity (1-eps)^n_cnot (see _worker).
  * run_geometry() / build_parser() are reused by scripts/sqdrift_pes.py.

Dependencies: numpy scipy h5py matplotlib pyscf ffsim qiskit-fermions
Tip: if --workers > 1 run with RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 so worker
processes do not oversubscribe cores. Run it from anywhere; paths are relative to the repo.

STATUS: written from the library documentation without being executed. The script contains
self-checks (Hamiltonian reconstruction, ground-state energy vs. the PySCF FCI energy, qDRIFT
term spectra) that abort with an explanatory message if a convention is off. Start with a tiny
smoke test:
    python sqdrift_nnz_curve.py --n-randomizations 5 --shots 64 --repeats 2 --tag smoke
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so `circuit_cost` imports from anywhere
from circuit_cost import interleaved_map, term_cnot_cost  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "datasets" / "pyscf_data" / "h6_sto3g_031324%1756.hdf5"


# --------------------------------------------------------------------------------------
# Chemistry input
# --------------------------------------------------------------------------------------
def load_from_hdf5(path, geom_index):
    """Read integrals written by subroutines/RunPySCF.py. geom_index is 1-based (Julia n_x)."""
    import h5py

    with h5py.File(path, "r") as f:
        geoms = [g.decode() if isinstance(g, bytes) else str(g) for g in f["geometries"][()]]
        key = geoms[geom_index - 1]
        grp = f[key]
        out = dict(
            h1=np.array(grp["h1e"][()], dtype=float),
            h2=np.array(grp["h2e"][()], dtype=float),
            e_nuc=float(grp["nuc"][()]),
            nelec_total=int(grp["nel"][()]),
            e_fci_ref=float(grp["e_fci"][()]),
            e_rhf=float(grp["e_rhf"][()]),
            label=key,
        )
    return out


def load_from_pyscf(xyz, basis):
    """Alternative: run RHF with PySCF on an xyz file and return MO-basis integrals."""
    from pyscf import ao2mo, gto, scf

    mol = gto.M(atom=xyz, basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    mo = mf.mo_coeff
    norb = mo.shape[1]
    h1 = mo.T @ mf.get_hcore() @ mo
    h2 = ao2mo.restore(1, ao2mo.full(mol, mo), norb)
    return dict(
        h1=h1,
        h2=h2,
        e_nuc=float(mol.energy_nuc()),
        nelec_total=int(mol.nelectron),
        e_fci_ref=None,
        e_rhf=float(mf.e_tot),
        label=f"{xyz} / {basis}",
    )


# --------------------------------------------------------------------------------------
# Hamiltonians (qiskit-fermions for the term list, ffsim for simulation)
# --------------------------------------------------------------------------------------
def build_qf_hamiltonian(h1, h2, norb, tol):
    """qiskit-fermions FermionOperator for the electronic Hamiltonian WITHOUT the constant."""
    from pyscf import ao2mo
    from qiskit_fermions.operators import FermionOperator

    one_body = h1[np.tril_indices(norb)]  # row-major lower triangle, index i(i+1)/2 + j
    two_body = ao2mo.restore(8, h2, norb)  # 8-fold packed chemist-ordering (pq|rs)
    op = FermionOperator.from_1body_tril_spin_sym(one_body, norb)
    op = op + FermionOperator.from_2body_tril_spin_sym(two_body, norb)
    return op.simplify(atol=tol)


def iter_qf_terms(op):
    """Yield (coeff, [(is_creation, mode), ...]) from the CSR-like raw arrays of an operator."""
    coeffs = np.asarray(op.get_coeffs())
    actions = np.asarray(op.get_actions())
    modes = np.asarray(op.get_modes())
    bounds = np.asarray(op.get_boundaries())
    if not (len(bounds) == len(coeffs) + 1 and bounds[0] == 0 and bounds[-1] == len(actions)):
        raise RuntimeError(
            "Unexpected FermionOperator raw layout: "
            f"len(coeffs)={len(coeffs)}, len(actions)={len(actions)}, "
            f"len(modes)={len(modes)}, boundaries={bounds[:5]}...{bounds[-3:]}. "
            "Adapt iter_qf_terms() to this qiskit-fermions version."
        )
    for t in range(len(coeffs)):
        lo, hi = int(bounds[t]), int(bounds[t + 1])
        yield complex(coeffs[t]), [(bool(a), int(m)) for a, m in zip(actions[lo:hi], modes[lo:hi])]


def to_ffsim_key(ops, norb):
    """qiskit-fermions modes are block-spin: alpha = 0..n-1, beta = n..2n-1."""
    import ffsim

    key = []
    for is_cre, m in ops:
        beta, orb = m >= norb, m % norb
        if is_cre:
            key.append(ffsim.cre_b(orb) if beta else ffsim.cre_a(orb))
        else:
            key.append(ffsim.des_b(orb) if beta else ffsim.des_a(orb))
    return tuple(key)


def dagger(ops):
    return [(not a, m) for a, m in reversed(ops)]


class SpectralTerm:
    """Hermitian term h with spectrum in {-s, 0, +s}: exp(-i tau h/s) in closed form.

    exp(-i tau A) = 1 + (cos tau - 1) A^2 - i sin tau A   for A with spectrum in {-1,0,1}.
    """

    __slots__ = ("lin", "s")

    def __init__(self, lin, s):
        self.lin, self.s = lin, s

    def evolve(self, v, tau):
        av = self.lin.matvec(v) / self.s
        a2v = self.lin.matvec(av) / self.s
        return v + (np.cos(tau) - 1.0) * a2v - 1j * np.sin(tau) * av


# Above this many determinants, term spectra come from local_spectral_radius (no full-size matvecs).
# Override with SQDRIFT_FULL_CHECK_DIM (e.g. 0 forces the fast path, to compare it against the full checks).
FULL_CHECK_DIM = int(__import__("os").environ.get("SQDRIFT_FULL_CHECK_DIM", 200_000))


def local_spectral_radius(ops, c_unit, rtol=1e-8):
    """Largest |eigenvalue| s of h = c T + conj(c) T^dag, from a tiny matrix on only the modes T touches.

    Jordan-Wigner on the k <= 4 involved modes (kept in ascending order): the strings over the other modes of
    the full system only multiply by a diagonal +-1, which leaves |eigenvalues| unchanged, so s is the same as
    on the full space. Also checks h^3 = s^2 h (spectrum in {-s, 0, s}), which the closed-form exponential
    needs. Returns None if h vanishes (e.g. a^dag_p a^dag_p ...). If T also vanishes inside the particle-number
    sector, s is just its full-space norm (harmless: the term then does nothing).
    """
    modes = sorted({m for _, m in ops})
    k = len(modes)
    pos = {m: i for i, m in enumerate(modes)}
    lower = np.array([[0.0, 1.0], [0.0, 0.0]])  # annihilation on one mode, basis (|0>, |1>)
    z = np.diag([1.0, -1.0])

    def ladder(i, creation):
        mat = np.array([[1.0]])
        for j in range(k):
            f = z if j < i else (lower.T if creation and j == i else lower if j == i else np.eye(2))
            mat = np.kron(mat, f)
        return mat

    t = np.eye(2**k, dtype=complex)
    for is_cre, m in ops:  # written order = matrix product order
        t = t @ ladder(pos[m], bool(is_cre))
    h = c_unit * t + np.conj(c_unit) * t.conj().T
    eig = np.linalg.eigvalsh(0.5 * (h + h.conj().T))
    s = float(np.max(np.abs(eig)))
    if s < 1e-12:
        return None
    if np.linalg.norm(h @ h @ h - s * s * h) > rtol * s**3 * h.shape[0]:
        raise RuntimeError(f"A qDRIFT term does not have spectrum in {{-s,0,s}}; term ops={ops}. "
                           "Closed-form exponential invalid.")
    return s


def prepare_terms(qf_op, norb, nelec, h0_op, rng, tol=1e-12, qubit_of=None):
    """Build the qDRIFT term list; verify sum_i w_i h_i == H on a random vector.

    Also returns the Jordan-Wigner CNOT cost of exp(-i theta h_i) for every term
    (see circuit_cost.term_cnot_cost), aligned with `terms`.
    """
    import ffsim

    dim = math.comb(norb, nelec[0]) * math.comb(norb, nelec[1])
    full_checks = dim <= FULL_CHECK_DIM
    if full_checks:
        v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        v /= np.linalg.norm(v)
        acc = np.zeros(dim, dtype=complex)
    else:
        print(f"prepare_terms: {dim:,} determinants > {FULL_CHECK_DIM:,}; term spectra from the local "
              "(2-4 mode) operators, no full-space decomposition check (it passes on every smaller system "
              "with the same code)", flush=True)

    terms, c_list, cnots = [], [], []
    n_skipped = 0
    for coeff, ops in iter_qf_terms(qf_op):
        if not ops or abs(coeff) < tol:
            continue
        # Work with a UNIT-magnitude coefficient so the null/spectrum tests below are scale-free
        # (an absolute test on ||h^2 v|| ~ |coeff|^2 would silently drop every term with |coeff| < ~3e-7),
        # and restore the true weight afterwards.
        mag = abs(coeff)
        c_unit = coeff / mag
        d = {}
        for key, c in ((to_ffsim_key(ops, norb), c_unit), (to_ffsim_key(dagger(ops), norb), np.conj(c_unit))):
            d[key] = d.get(key, 0.0) + c
        if not full_checks:
            s = local_spectral_radius(ops, c_unit)  # None if the operator vanishes identically
            if s is None:
                n_skipped += 1
                continue
            lin = ffsim.linear_operator(ffsim.FermionOperator(d), norb=norb, nelec=nelec)
            terms.append(SpectralTerm(lin, s))
            c_list.append(0.5 * s * mag)
            cnots.append(term_cnot_cost(ops, c_unit, 2 * norb, qubit_of)[0])
            continue

        lin = ffsim.linear_operator(ffsim.FermionOperator(d), norb=norb, nelec=nelec)

        hv = lin.matvec(v)  # unit-coefficient operator
        h2v = lin.matvec(hv)
        n2 = np.linalg.norm(h2v)
        if n2 < 1e-13:  # operator vanishes identically (e.g. a^dag_p a^dag_p ...)
            n_skipped += 1
            continue
        h3v = lin.matvec(h2v)
        s = np.linalg.norm(h3v) / n2
        if np.linalg.norm(h3v - s * s * hv) > 1e-8 * s**3:
            raise RuntimeError(
                "A qDRIFT term does not have spectrum in {-s,0,s}; "
                f"term ops={ops}, coeff={coeff}. Closed-form exponential invalid."
            )
        terms.append(SpectralTerm(lin, s))
        c_list.append(0.5 * s * mag)  # H = sum_T (1/2) h_T with ||h_T|| = s * mag
        cnots.append(term_cnot_cost(ops, c_unit, 2 * norb, qubit_of)[0])
        acc += 0.5 * mag * hv

    # Self-check of the decomposition (small spaces only; one full-size application per term).
    if full_checks:
        ref = h0_op.matvec(v)
        rel = np.linalg.norm(acc - ref) / np.linalg.norm(ref)
        if rel > 1e-8:
            raise RuntimeError(
                f"Term decomposition does not reproduce H (relative error {rel:.2e}). Check the "
                "tril packing / spin-orbital conventions in build_qf_hamiltonian()."
            )
    c = np.array(c_list)
    return terms, c / c.sum(), float(c.sum()), n_skipped, np.array(cnots, dtype=np.int64)


# --------------------------------------------------------------------------------------
# qDRIFT sampling
# --------------------------------------------------------------------------------------
_CTX = {}


def qdrift_state(psi0, terms, probs, tau, n_steps, rng):
    """Apply n_steps randomly drawn exp(-i tau h_hat_i); also return the drawn term indices."""
    psi = psi0.copy()
    steps = rng.choice(len(terms), size=n_steps, p=probs)
    for i in steps:
        psi = terms[i].evolve(psi, tau)
    return psi, steps


def _worker(task):
    """One qDRIFT circuit -> (k, unique sampled CI addresses, CNOT count of this circuit).

    Noise model (--depol-per-cnot eps): the circuit succeeds with fidelity F = (1-eps)^n_cnot.
    Each shot independently comes from the ideal distribution with probability F; with probability
    1 - F it is a uniformly random bitstring over all 2^(2 norb) outcomes (global depolarising noise).
    Such a bitstring only survives post-selection on the particle numbers with probability
    p_valid = C(norb,N_a) C(norb,N_b) / 2^(2 norb); survivors are uniformly random determinants of the
    sector, the rest are discarded (lost shots). So noise costs shots and adds few spurious determinants.
    """
    k, seed = task
    rng = np.random.default_rng(seed)
    c = _CTX
    psi, steps = qdrift_state(c["psi0"], c["terms"], c["probs"], c["tau"], k * c["n_exc"], rng)
    n_cnot = int(c["cnots"][steps].sum())
    p = np.abs(psi) ** 2
    p /= p.sum()
    n_bad = 0
    if c["depol"] > 0.0:
        n_bad = int(rng.binomial(c["shots"], 1.0 - (1.0 - c["depol"]) ** n_cnot))
    idx = rng.choice(p.size, size=c["shots"] - n_bad, p=p)
    if n_bad:
        n_rand = int(rng.binomial(n_bad, c["p_valid"]))  # noisy shots with the right particle numbers
        if n_rand:
            idx = np.concatenate([idx, rng.integers(0, p.size, size=n_rand)])
    return k, np.unique(idx), n_cnot


def run_sampling(args, psi0, terms, probs, lam, cnots, p_valid=1.0):
    """Returns (per_k, circuits): per_k = {k: unique addresses over all N_r circuits},
    circuits = [(k, unique addresses of that circuit, its CNOT count), ...]."""
    _CTX.update(
        psi0=psi0, terms=terms, probs=probs, tau=lam * args.t / args.n_excitations,
        n_exc=args.n_excitations, shots=args.shots, cnots=cnots,
        depol=float(getattr(args, "depol_per_cnot", 0.0)), p_valid=float(p_valid),
    )
    tasks = [(k, s) for k in args.krylov_ks
             for s in np.random.SeedSequence([args.seed, k]).spawn(args.n_randomizations)]
    t0 = time.time()
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            res = pool.map(_worker, tasks, chunksize=max(1, len(tasks) // (4 * args.workers)))
    else:
        res = []
        for i, task in enumerate(tasks):
            res.append(_worker(task))
            if (i + 1) % 100 == 0:
                print(f"  qDRIFT circuits: {i + 1}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
    per_k = {k: np.unique(np.concatenate([r[1] for r in res if r[0] == k])) for k in args.krylov_ks}
    return per_k, res


# --------------------------------------------------------------------------------------
# Subspace diagonalisation and the error-vs-D curve
# --------------------------------------------------------------------------------------
def lowest_eigpair(op, n, want_vec=False):
    if n <= 64:
        mat = np.column_stack([op.matvec(np.eye(n, dtype=complex)[:, j]) for j in range(n)])
        w, v = np.linalg.eigh(0.5 * (mat + mat.conj().T))
        return (w[0], v[:, 0]) if want_vec else (w[0], None)
    w, v = spla.eigsh(op, k=1, which="SA", tol=1e-11, maxiter=20000)
    return (w[0], v[:, 0]) if want_vec else (w[0], None)


def subspace_energy(h_op, dim, dim_b, A, B):
    rows = (A[:, None] * dim_b + B[None, :]).ravel()

    def matvec(x):
        full = np.zeros(dim, dtype=complex)
        full[rows] = x
        return h_op.matvec(full)[rows]

    sub = spla.LinearOperator((len(rows), len(rows)), matvec=matvec, dtype=complex)
    return lowest_eigpair(sub, len(rows))[0].real


def error_curve(idx_unique, h_op, dim, dim_a, dim_b, e_exact, fractions, repeats, symmetrize, rng):
    out = []
    for f in fractions:
        n_rep = 1 if f >= 1.0 else repeats
        m = max(1, int(round(f * len(idx_unique))))
        for r in range(n_rep):
            sub = idx_unique if f >= 1.0 else rng.choice(idx_unique, size=m, replace=False)
            A, B = np.unique(sub // dim_b), np.unique(sub % dim_b)
            if symmetrize:
                A = B = np.union1d(A, B)
            e = subspace_energy(h_op, dim, dim_b, A, B)
            out.append((f, r, len(A), len(B), len(A) * len(B), e - e_exact))
    return np.array(out)


# --------------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------------
def make_plot(npz_path, pdf_path, logy=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(npz_path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    series = [
        ("sqdrift", "SqDRIFT", (1.0, 0.7, 0.2), "s"),
        ("sqdrift_sym", "SqDRIFT (spin-symmetrized)", (0.2, 0.5, 0.9), "D"),
        ("ideal", "Ideal sampling (exact GS)", (0.5, 0.5, 0.5), "o"),
        ("ideal_sym", "Ideal sampling (sym.)", (0.7, 0.7, 0.7), "^"),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    if not logy:
        ax.axhline(0.0, color="k", lw=1)
    ax.axhspan(1e-12 if logy else 0.0, 0.0016, color=(0.2, 0.7, 0.4), alpha=0.25, label="Chem. acc.")
    for name, label, color, marker in series:
        if name not in data.files:
            continue
        arr = data[name]
        D, err, frac = arr[:, 4], np.maximum(arr[:, 5], 1e-12 if logy else -np.inf), arr[:, 0]
        ax.scatter(D, err, s=12, alpha=0.3, color=color, linewidths=0)
        fr = np.unique(frac)
        mD = [np.median(D[frac == f]) for f in fr]
        mE = [np.median(err[frac == f]) for f in fr]
        ax.plot(mD, mE, marker=marker, ms=5, lw=2.5, color=color, label=label)
    ax.axvline(meta["dim"], color="k", ls=":", lw=1, label=f"Full space ({meta['dim']})")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Non-zero parameters (D = d$_\\alpha$ d$_\\beta$)", fontsize=12)
    ax.set_ylabel("Energy error (Ha.)", fontsize=12)
    noise = f", eps/CNOT={meta['depol_per_cnot']:g}" if meta.get("depol_per_cnot", 0) > 0 else ""
    ax.set_title(f"{meta['label']}\nN={meta['n_excitations']}, N_r={meta['n_randomizations']}, "
                 f"S={meta['shots']}, k={meta['krylov_ks']}, t={meta['t']}{noise}", fontsize=9)
    ax.grid(alpha=0.15)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(pdf_path)
    print(f"Wrote {pdf_path}")


# --------------------------------------------------------------------------------------
def budget_curve(circuits, hf_idx, h_op, dim, dim_a, dim_b, e_exact, budgets, repeats, symmetrize, rng, ks, shots):
    """Energy error vs. total QPU shots.

    A budget fraction b means: keep a random fraction b of the N_r circuits of EVERY Krylov index
    (at least one each), union their sampled determinants (plus the free HF state), and diagonalise
    in the full alpha x beta product subspace. Rows: budget, repeat, n_circuits, total shots,
    d_alpha, d_beta, D, error.
    """
    by_k = {k: [c[1] for c in circuits if c[0] == k] for k in ks}
    out = []
    for b in budgets:
        n_rep = 1 if b >= 1.0 else repeats
        for r in range(n_rep):
            sel = []
            for k in ks:
                lst = by_k[k]
                m = len(lst) if b >= 1.0 else max(1, int(round(b * len(lst))))
                pick = range(len(lst)) if b >= 1.0 else rng.choice(len(lst), size=m, replace=False)
                sel.extend(lst[i] for i in pick)
            idx = np.unique(np.concatenate([[hf_idx]] + sel))
            A, B = np.unique(idx // dim_b), np.unique(idx % dim_b)
            if symmetrize:
                A = B = np.union1d(A, B)
            e = subspace_energy(h_op, dim, dim_b, A, B)
            out.append((b, r, len(sel), len(sel) * shots, len(A), len(B), len(A) * len(B), e - e_exact))
    return np.array(out)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DEFAULT_DATA), help="PySCF HDF5 from RunPySCF.py")
    p.add_argument("--geom-index", type=int, default=15, help="1-based geometry index (Julia n_x)")
    p.add_argument("--xyz", default=None, help="Instead of --data: run PySCF RHF on this xyz file")
    p.add_argument("--basis", default="sto-3g")
    p.add_argument("--t", type=float, default=1.0, help="Krylov time step")
    p.add_argument("--krylov-ks", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--n-excitations", type=int, default=20, help="qDRIFT length N for k=1 (k*N steps for index k)")
    p.add_argument("--tau", type=float, default=None,
                   help="instead of a fixed N: choose N = ceil(lambda t / tau) per geometry, so every qDRIFT step "
                        "rotates by about tau (e.g. 1.0); avoids tau near pi, where sampling stalls")
    p.add_argument("--n-randomizations", type=int, default=500, help="N_r per Krylov index")
    p.add_argument("--shots", type=int, default=512, help="bitstrings sampled per circuit")
    p.add_argument("--fractions", type=float, nargs="+", default=list(np.round(np.linspace(0.1, 1.0, 10), 2)))
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--symmetrize", choices=["no", "yes", "both"], default="both")
    p.add_argument("--ideal", action="store_true", help="also run the reference with samples from the exact ground state")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tag", default="")
    p.add_argument("--logy", action="store_true")
    p.add_argument("--depol-per-cnot", type=float, default=0.0,
                   help="noise: two-qubit error eps per CNOT; circuit fidelity (1-eps)^n_cnot, failed shots "
                        "become uniformly random determinants (e.g. 1e-3). Default 0 = noiseless")
    p.add_argument("--interleave", action="store_true",
                   help="JW qubit order alpha_0,beta_0,alpha_1,... for the CNOT counts (default: block-spin)")
    p.add_argument("--budgets", type=float, nargs="+",
                   default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
                   help="fractions of the N_r circuits used for the error-vs-shots curve")
    p.add_argument("--no-budget", action="store_true", help="skip the error-vs-shots curve")
    p.add_argument("--plot-only", default=None, help="re-plot from a saved .npz")
    p.add_argument("--no-plot", action="store_true", help="save the data only (no per-run PDF)")
    return p


def run_geometry(args, chem, rng, verbose=True):
    """Full SqDRIFT pipeline for one molecule/geometry -> (results dict of arrays, meta dict)."""
    import ffsim
    from pyscf import ao2mo

    def log(*a):
        if verbose:
            print(*a, flush=True)

    h1, h2, e_nuc = chem["h1"], chem["h2"], chem["e_nuc"]
    norb = h1.shape[0]
    nelec = (chem["nelec_total"] // 2, chem["nelec_total"] - chem["nelec_total"] // 2)
    dim_a, dim_b = math.comb(norb, nelec[0]), math.comb(norb, nelec[1])
    dim = dim_a * dim_b
    log(f"{chem['label']}: norb={norb}, nelec={nelec}, sector dim={dim} ({dim_a}x{dim_b})")

    h2_full = ao2mo.restore(1, h2, norb)
    mol_ham = ffsim.MolecularHamiltonian(h1, h2_full, constant=e_nuc)
    h_op = ffsim.linear_operator(mol_ham, norb=norb, nelec=nelec)
    h0_op = ffsim.linear_operator(ffsim.MolecularHamiltonian(h1, h2_full, constant=0.0), norb=norb, nelec=nelec)

    # ---- exact reference -------------------------------------------------------------
    e_exact, gs = lowest_eigpair(h_op, dim, want_vec=True)
    e_exact = float(e_exact.real)
    ref = chem["e_fci_ref"]
    if ref is not None and e_exact > ref + 1e-6:  # ffsim above the stored exact energy: a Hamiltonian problem
        raise RuntimeError(f"ffsim ground state {e_exact} is above the stored PySCF FCI {ref}")
    if ref is not None and e_exact < ref - 1e-6:
        print(f"WARNING [{chem['label']}]: ffsim sector ground state {e_exact:.8f} is below the stored CASCI energy "
              f"{ref:.8f} by {ref - e_exact:.2e} Ha. The stored solver settled on a higher, near-degenerate state "
              "(common near dissociation); errors are measured against the lower ffsim value, the state all "
              "methods here target.", flush=True)
    log(f"Exact (FCI) energy: {e_exact:.10f} Ha")

    # ---- qDRIFT term list (qiskit-fermions) + JW CNOT costs --------------------------
    t0 = time.time()
    qubit_of = interleaved_map(norb) if args.interleave else None
    qf_op = build_qf_hamiltonian(h1, h2, norb, tol=1e-12)
    terms, probs, lam, n_skip, cnots = prepare_terms(qf_op, norb, nelec, h0_op, rng, qubit_of=qubit_of)
    if getattr(args, "tau", None):  # choose N from lambda so the per-step angle is (at most) the requested tau
        args.n_excitations = max(1, math.ceil(lam * args.t / args.tau))
        log(f"--tau {args.tau}: N = {args.n_excitations} qDRIFT steps per Krylov index unit")
    tau = lam * args.t / args.n_excitations
    log(f"qDRIFT step angle tau = {tau:.3f} rad (lambda = {lam:.2f}, t = {args.t}, N = {args.n_excitations})")
    if abs(math.sin(tau)) < 0.15:
        log(f"WARNING: qDRIFT step angle tau = {tau:.3f} is close to a multiple of pi (sin tau = {math.sin(tau):.3f}). "
            "Each step then barely moves amplitude off the current determinants, so sampling coverage collapses "
            "(this caused the bad H6 points at r = 1.5, 1.6 A). Change --n-excitations or --t to move tau away.")
    mean_cnot_step = float(np.dot(probs, cnots))
    log(f"qDRIFT: {len(terms)} terms (skipped {n_skip} null), lambda = {lam:.4f}, "
        f"tau = {lam * args.t / args.n_excitations:.4f} rad  [{time.time() - t0:.1f}s]")
    log(f"JW CNOTs per qDRIFT step (mean over p_i): {mean_cnot_step:.1f}  "
        f"-> circuit k: {[round(k * args.n_excitations * mean_cnot_step) for k in args.krylov_ks]}")

    psi0 = ffsim.hartree_fock_state(norb, nelec).astype(complex)
    hf_idx = int(np.argmax(np.abs(psi0)))
    hf_overlap = float(abs(gs[hf_idx]) ** 2)   # weight of the HF determinant in the exact ground state
    log(f"|<HF|GS>|^2 = {hf_overlap:.4f}")

    # ---- sampling --------------------------------------------------------------------
    p_valid = (math.comb(norb, nelec[0]) / 2**norb) * (math.comb(norb, nelec[1]) / 2**norb)
    per_k, circuits = run_sampling(args, psi0, terms, probs, lam, cnots, p_valid)
    idx_all = np.unique(np.concatenate([[hf_idx]] + list(per_k.values())))
    log("Unique determinants per Krylov index:", {k: len(v) for k, v in per_k.items()},
        "| union incl. HF:", len(idx_all), f"of {dim}")
    cnot_by_k = {int(k): float(np.mean([c[2] for c in circuits if c[0] == k])) for k in args.krylov_ks}

    results = {}
    modes = {"no": [False], "yes": [True], "both": [False, True]}[args.symmetrize]
    if True in modes and dim_a != dim_b:
        raise RuntimeError("--symmetrize needs N_alpha == N_beta")
    for sym in modes:
        name = "sqdrift_sym" if sym else "sqdrift"
        results[name] = error_curve(idx_all, h_op, dim, dim_a, dim_b, e_exact, args.fractions, args.repeats, sym, rng)
        log(f"{name}: done")

    if not args.no_budget:
        for sym in modes:
            name = "budget_sym" if sym else "budget"
            results[name] = budget_curve(circuits, hf_idx, h_op, dim, dim_a, dim_b, e_exact, args.budgets,
                                         args.repeats, sym, rng, list(args.krylov_ks), args.shots)
            log(f"{name}: done")

    if args.ideal:
        n_shots = args.shots * args.n_randomizations * len(args.krylov_ks)
        pr = np.abs(gs) ** 2
        ideal_idx = np.unique(rng.choice(dim, size=n_shots, p=pr / pr.sum()))
        for sym in modes:
            name = "ideal_sym" if sym else "ideal"
            results[name] = error_curve(ideal_idx, h_op, dim, dim_a, dim_b, e_exact, args.fractions, args.repeats, sym, rng)
            log(f"{name}: done")

    meta = dict(label=chem["label"], dim=dim, norb=norb, nelec=list(nelec), n_excitations=args.n_excitations,
                n_randomizations=args.n_randomizations, shots=args.shots,
                krylov_ks=list(args.krylov_ks), t=args.t, e_exact=e_exact, e_nuc=e_nuc,
                n_unique_dets=int(len(idx_all)), depol_per_cnot=float(args.depol_per_cnot),
                interleave=bool(args.interleave), cnot_per_circuit_by_k=cnot_by_k,
                mean_cnot_per_step=mean_cnot_step, hf_overlap=hf_overlap, lam=lam,
                tau=lam * args.t / args.n_excitations,
                total_shots=int(args.shots * args.n_randomizations * len(args.krylov_ks)),
                columns="frac,repeat,d_alpha,d_beta,D,error_Ha",
                columns_budget="budget_frac,repeat,n_circuits,total_shots,d_alpha,d_beta,D,error_Ha")
    return results, meta


def main():
    args = build_parser().parse_args()

    outdir = ROOT / "datasets" / "sqdrift_data"
    plotdir = ROOT / "plots"
    if args.plot_only:
        make_plot(args.plot_only, plotdir / (Path(args.plot_only).stem + ".pdf"), args.logy)
        return
    outdir.mkdir(parents=True, exist_ok=True)
    plotdir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    chem = load_from_pyscf(args.xyz, args.basis) if args.xyz else load_from_hdf5(args.data, args.geom_index)
    results, meta = run_geometry(args, chem, rng)
    for name in ("sqdrift", "sqdrift_sym"):  # final result: all sampled determinants
        if name in results:
            a = results[name][-1]
            print(f"FINAL {name}: D = {int(a[4])} of {meta['dim']}, error = {a[5]:.3e} Ha  "
                  f"({meta['n_unique_dets']} unique determinants, {meta['total_shots']} shots)")

    stem = f"sqdrift_nnz_{Path(chem['label']).stem}_{args.tag or 'run'}"
    npz_path = outdir / f"{stem}.npz"
    np.savez(npz_path, meta=json.dumps(meta), **results)
    print(f"Wrote {npz_path}")
    if not args.no_plot:
        make_plot(npz_path, plotdir / f"{stem}.pdf", args.logy)


if __name__ == "__main__":
    main()
