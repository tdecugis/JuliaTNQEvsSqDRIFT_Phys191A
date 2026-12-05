"""Gate-count helpers shared by the SqDRIFT scripts (library, numpy only).

* term_cnot_cost(): CNOT cost of exp(-i theta h) for one qDRIFT term h = c T + conj(c) T^dagger
  under the Jordan-Wigner mapping. Each distinct Pauli string P of weight w is one Pauli rotation
  exp(-i phi P), implemented as a CNOT staircase = 2 (w - 1) CNOTs (w = 1 costs none). Rotations
  are counted independently (no cancellation between neighbouring staircases, no tricks specific
  to fermionic excitations), so this is an UPPER BOUND / "textbook" count: the same style of
  counting as the staircase formulas in notebooks/cost_estimates.ipynb.
* cnot_uccsd(), cnot_tnqe(): literal ports of CountCNOTuCCSD / CountCNOTTNQE from
  notebooks/cost_estimates.ipynb so the three methods can be put in one table.

Self-test:   python scripts/circuit_cost.py
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------------------
# Single-qubit Pauli products: codes 0=I, 1=X, 2=Y, 3=Z.  P_a P_b = _PH[a,b] * P_{_MUL[a,b]}
# ---------------------------------------------------------------------------------------
_MUL = np.zeros((4, 4), dtype=np.uint8)
_PH = np.ones((4, 4), dtype=complex)
for _a in range(4):
    _MUL[0, _a] = _a
    _MUL[_a, 0] = _a
for _a in (1, 2, 3):
    _MUL[_a, _a] = 0
for _a, _b, _c in ((1, 2, 3), (2, 3, 1), (3, 1, 2)):  # XY = iZ, YZ = iX, ZX = iY
    _MUL[_a, _b] = _c
    _MUL[_b, _a] = _c
    _PH[_a, _b] = 1j
    _PH[_b, _a] = -1j


def _times_ladder(terms: dict, qubit: int, creation: bool) -> dict:
    """Right-multiply a Pauli expansion {bytes: coeff} by the Jordan-Wigner ladder operator on `qubit`.

    a_j     = 1/2 Z_0..Z_{j-1} (X_j + i Y_j)
    a_j^dag = 1/2 Z_0..Z_{j-1} (X_j - i Y_j)
    """
    y_coef = -0.5j if creation else 0.5j
    out: dict = {}
    for key, c in terms.items():
        base = np.frombuffer(key, dtype=np.uint8)
        for pauli, coef in ((1, 0.5), (2, y_coef)):
            p = base.copy()
            phase = 1.0 + 0j
            if qubit > 0:  # Z string on qubits below `qubit`
                phase *= np.prod(_PH[p[:qubit], 3])
                p[:qubit] = _MUL[p[:qubit], 3]
            phase *= _PH[p[qubit], pauli]
            p[qubit] = _MUL[p[qubit], pauli]
            k2 = p.tobytes()
            out[k2] = out.get(k2, 0.0) + c * coef * phase
    return out


def pauli_expansion(ops, n_qubits: int, qubit_of=None, coeff: complex = 1.0) -> dict:
    """Jordan-Wigner Pauli expansion of coeff * (product of ladder ops) as {pauli bytes: coeff}.

    ops: [(is_creation, mode), ...] in written (left-to-right) order.
    qubit_of: optional mode -> qubit map (default identity = block-spin ordering).
    """
    terms = {bytes(n_qubits): complex(coeff)}  # identity string
    for is_cre, mode in ops:
        q = mode if qubit_of is None else int(qubit_of[mode])
        terms = _times_ladder(terms, q, bool(is_cre))
    return terms


def hermitian_pauli_terms(ops, coeff, n_qubits, qubit_of=None, tol=1e-10) -> dict:
    """Pauli expansion of h = coeff*T + conj(coeff)*T^dagger, dropping |coef| < tol."""
    dag = [(not a, m) for a, m in reversed(ops)]
    d = pauli_expansion(ops, n_qubits, qubit_of, coeff)
    for k, v in pauli_expansion(dag, n_qubits, qubit_of, np.conj(coeff)).items():
        d[k] = d.get(k, 0.0) + v
    return {k: v for k, v in d.items() if abs(v) > tol}


def term_cnot_cost(ops, coeff, n_qubits, qubit_of=None):
    """Return (n_cnot, n_pauli_rotations, max_weight) for exp(-i theta h), h = c T + c* T^dag."""
    n_cnot, n_rot, wmax = 0, 0, 0
    for key in hermitian_pauli_terms(ops, coeff, n_qubits, qubit_of):
        w = int(np.count_nonzero(np.frombuffer(key, dtype=np.uint8)))
        if w == 0:
            continue  # identity: global phase
        n_rot += 1
        n_cnot += 2 * (w - 1)
        wmax = max(wmax, w)
    return n_cnot, n_rot, wmax


def interleaved_map(norb: int):
    """mode (block-spin: alpha 0..n-1, beta n..2n-1) -> qubit with alpha_i, beta_i adjacent."""
    return np.array([2 * (m % norb) + (m // norb) for m in range(2 * norb)])


# ---------------------------------------------------------------------------------------
# Ports of the formulas in notebooks/cost_estimates.ipynb (cells 15 and 16)
# ---------------------------------------------------------------------------------------
def cnot_uccsd(n_orb: int, n_occ: int):
    """Literal port of CountCNOTuCCSD (spatial orbitals). Returns (cnot_count, depth).

    NOTE: the double-excitation loop in the Julia source is `for p=1:(N_occ+1):N`, a STRIDED
    range (p = 1, N_occ+2, ...). It is reproduced exactly so numbers match plots/cnot_comp_*.pdf;
    it may undercount if a dense loop over p was intended.
    """
    count = depth = 0
    for p in range(n_occ + 1, n_orb + 1):
        for q in range(1, n_occ + 1):
            nterm = 2
            n_sf = 2 * (p - q) + 1
            count += nterm * (2 * n_sf - 1)
            depth += nterm * 3 if n_sf == 2 else nterm * max(5, 2 * n_sf - 3)
    for p in range(1, n_orb + 1, n_occ + 1):
        for q in range(p, n_orb + 1):
            for r in range(1, n_occ + 1):
                for s in range(r, n_occ + 1):
                    nterm = 2
                    if p != q and r != s:
                        nterm += 2
                    n_df = 2 * (q - p) + 2 * (s - r) + 2
                    count += nterm * (2 * n_df + 5)
                    depth += nterm * (22 if n_df == 4 else max(13, 2 * n_df - 1) + 11)
    return count, depth


def cnot_tnqe(n_qubits: int, depth: int) -> int:
    """CountCNOTTNQE: Nq^2 + (16 D - 1) Nq - 16 D  (formula from the repo notebook, unverified)."""
    return n_qubits**2 + (16 * depth - 1) * n_qubits - 16 * depth


# ---------------------------------------------------------------------------------------
def _self_test():
    n = 6
    # Single excitation a^dag_0 a_2 + h.c.: strings X Z X and Y Z Y (weight 3) -> 2 rotations, 8 CNOTs
    c, r, w = term_cnot_cost([(True, 0), (False, 2)], 1.0, n)
    assert (c, r, w) == (8, 2, 3), (c, r, w)
    # Number operator a^dag_1 a_1 = (1 - Z_1)/2: only Z_1 matters -> weight 1, zero CNOTs
    c, r, w = term_cnot_cost([(True, 1), (False, 1)], 1.0, n)
    assert (c, r, w) == (0, 1, 1), (c, r, w)
    # Double excitation a^dag_0 a^dag_1 a_3 a_2 + h.c.: 8 Pauli strings
    c, r, w = term_cnot_cost([(True, 0), (True, 1), (False, 3), (False, 2)], 1.0, n)
    assert r == 8, (c, r, w)
    # Hermiticity: coefficient of every string must be real after adding the h.c.
    d = hermitian_pauli_terms([(True, 0), (True, 1), (False, 3), (False, 2)], 0.7 + 0.2j, n)
    assert all(abs(v.imag) < 1e-12 for v in d.values())
    print("circuit_cost self-test passed:",
          "CNOT(uCCSD, 6 orb, 3 occ) =", cnot_uccsd(6, 3)[0],
          "| CNOT(TNQE, Nq=12, D=6) =", cnot_tnqe(12, 6))


if __name__ == "__main__":
    _self_test()
