#!/usr/bin/env python3
"""TNQE vs SqDRIFT comparison plots.

    python scripts/plot_comparisons.py                 # every plot whose inputs are found
    python scripts/plot_comparisons.py --which summary # the single 2x3 overview figure
    python scripts/plot_comparisons.py --which shots   # nnz | shots | pes | cnot | noise | summary

nnz   : energy error vs number of non-zero parameters (TNQE/DMRG CSV from tnqe_run.jl or
        export_tnqe_nnz.jl; SqDRIFT npz from sqdrift_nnz_curve.py).
shots : energy error vs total QPU shots.
        TNQE   : calls * (h_1norm^2/delta_H^2 + 1/delta_S^2)   (cost_estimates.ipynb model;
                 `--tnqe-shots-model pairs` halves it if `calls` counts the H and S element of each
                 pair separately: tot_calls += 2*M_i*M_j in Optimizer.jl).
        SqDRIFT: `budget` arrays of sqdrift_nnz_curve.py (random subsets of the N_r circuits).
pes   : energy error vs bond length at a fixed SqDRIFT budget (sqdrift_pes.py) next to the TNQE and
        UCCSD PE-curve data (datasets/tnqe_data/*pe_curves*.h5, needs h5py).
cnot  : CNOTs per circuit (circuit_cost_compare.py JSON).
noise : final error / parameter count vs noise strength. TNQE: tnqe_delta_sweep.jl CSV(s) (Gaussian
        delta on H and S). SqDRIFT: several sqdrift_nnz_curve.py runs with different
        --depol-per-cnot (pass them with --noise-npz; a run without noise counts as eps = 0).
        The two noise models are different; do not compare the x axes.
summary: nnz, shots, pes, cnot and the two noise-error panels in one figure.

Only numpy and matplotlib (plus h5py for `pes`).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHEM_ACC = 0.0016
FLOOR = 1e-9
C_TNQE, C_SQ, C_SQS, C_UCC, C_DMRG = (0.1, 0.8, 0.9), (1.0, 0.7, 0.2), (0.8, 0.3, 0.6), (0.85, 0.6, 0.85), (0.2, 0.5, 0.9)
C_HCI = (0.35, 0.35, 0.35)


# ----------------------------------------------------------------------------------- io helpers
def newest(directory, pattern):
    files = sorted(Path(directory).glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def read_table(path):
    """CSV with '#' comment lines -> (list of dict rows with floats where possible, list of comment lines)."""
    comments, lines = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                comments.append(line[1:].strip())
            elif line.strip():
                lines.append(line)
    rows = []
    for r in csv.DictReader(lines):
        row = {}
        for k, v in r.items():
            try:
                row[k] = float(v)
            except (TypeError, ValueError):
                row[k] = v
        rows.append(row)
    return rows, comments


def header_kv(comments):
    d = {}
    for c in comments:
        for k, v in re.findall(r"(\w+)=([^\s]+)", c):
            try:
                d[k] = float(v)
            except ValueError:
                d[k] = v
    return d


def col(rows, name):
    return np.array([r[name] for r in rows], dtype=float)


def load_sq(path):
    d = np.load(path, allow_pickle=True)
    return d, json.loads(str(d["meta"]))


def group_median(x, y, key, lo=10, hi=90):
    ks = np.unique(key)
    mx = np.array([np.median(x[key == k]) for k in ks])
    my = np.array([np.median(y[key == k]) for k in ks])
    ylo = np.array([np.percentile(y[key == k], lo) for k in ks])
    yhi = np.array([np.percentile(y[key == k], hi) for k in ks])
    return mx, my, ylo, yhi


def first_below(x, y, thresh=CHEM_ACC):
    ok = np.where(y < thresh)[0]
    return x[ok[0]] if len(ok) else None


def style(ax, xlabel, ylabel, logy=True, logx=False):
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    if logy:
        ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    ax.grid(alpha=0.15)


def nodata(ax, msg):
    if ax is not None:
        ax.text(0.5, 0.5, f"no data\n{msg}", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="gray")


def _new_ax(plt, ax, figsize=(7.2, 4.8)):
    """Return (fig_or_None, ax). fig is None when drawing into a caller-supplied axis."""
    if ax is not None:
        return None, ax
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def _finish(fig, args, name):
    if fig is None:
        return
    fig.tight_layout()
    out = Path(args.out_prefix + name)
    fig.savefig(out)
    print(f"wrote {out}")


def system_info(args):
    """Names for the molecule being plotted, read from the SqDRIFT npz metadata (fallback: file names).
    Returns dict(name, qubits, chi, xlabel) so no title is hard-coded to one molecule."""
    label, qubits, act = "", None, ""
    npz = _pick(args.sqdrift_npz, "datasets/sqdrift_data", "sqdrift_nnz_*.npz")
    if npz is not None and Path(npz).exists():
        meta = load_sq(npz)[1]
        label = str(meta.get("label", "")).lower()
        qubits = 2 * meta["norb"] if "norb" in meta else None
        if "norb" in meta and "nelec" in meta:
            act = f" ({sum(meta['nelec'])}e, {meta['norb']}o)"
    text = label or f"{args.pes_csv} {args.out_prefix}".lower()
    basis = "6-31G" if "n2cas" in text else "STO-3G"
    if "h2o" in text:
        return dict(name="H2O (double O-H stretch)", qubits=qubits or 14, chi=3, xlabel="O-H bond length (Ang.)", basis=basis)
    if "n2" in text:
        return dict(name="N2" + act, qubits=qubits or 16, chi=4, xlabel="N-N bond length (Ang.)", basis=basis)
    if "h10" in text:
        return dict(name="H10 chain", qubits=qubits or 20, chi=4, xlabel="H-H separation (Ang.)", basis=basis)
    if "h8" in text:
        return dict(name="H8 chain", qubits=qubits or 16, chi=4, xlabel="H-H separation (Ang.)", basis=basis)
    return dict(name="H6 octahedron", qubits=qubits or 12, chi=4, xlabel="H-H separation (Ang.)", basis=basis)


def _pick(arg, directory, pattern):
    if arg and str(arg).lower() == "none":  # explicitly no file (e.g. no UCCSD data for this molecule)
        return None
    return Path(arg) if arg else newest(ROOT / directory, pattern)


# ------------------------------------------------------------------------------------------ nnz
def plot_nnz(args, plt, ax=None):
    csv_path = _pick(args.tnqe_csv, "datasets/tnqe_data", "*_tnqe_nnz_*.csv")
    npz_path = _pick(args.sqdrift_npz, "datasets/sqdrift_data", "sqdrift_nnz_*.npz")
    if npz_path is None:
        print("[nnz] missing SqDRIFT npz; skipped")
        nodata(ax, "SqDRIFT npz")
        return
    rows = read_table(csv_path)[0] if csv_path is not None and Path(csv_path).exists() else []  # TNQE optional
    sq, meta = load_sq(npz_path)
    fig, ax = _new_ax(plt, ax)
    ax.axhspan(FLOOR, CHEM_ACC, color=(0.2, 0.7, 0.4), alpha=0.25, label="Chem. acc.")
    for name, label, color, marker in (("sqdrift", "SqDRIFT", C_SQ, "s"), ("sqdrift_sym", "SqDRIFT (sym.)", C_SQS, "D")):
        if name not in sq.files:
            continue
        a = sq[name]
        mx, my, _, _ = group_median(a[:, 4], np.maximum(a[:, 5], FLOOR), a[:, 0])
        ax.plot(mx, my, marker=marker, ms=4.5, lw=2, color=color, label=label)
    sel = lambda s, lo, hi: [r for r in rows if r["series"] == s and lo <= r["index"] <= hi]
    d = sel("dmrg", *args.dmrg_index)
    if d:
        ax.plot([r["nnz"] for r in d], [max(r["error_Ha"], FLOOR) for r in d], marker="d", ms=5, lw=2.4,
                color=C_DMRG, label="DMRG")
    t = sel("tnqe_givens", *args.tnqe_index)
    if t:
        ax.plot([r["nnz"] for r in t], [max(r["error_Ha"], FLOOR) for r in t], marker="h", ms=6, lw=2.4,
                color=C_TNQE, label="TNQE (Givens)")
        for r in t:
            ax.annotate(f"M={int(r['index'])}", (r["nnz"], max(r["error_Ha"], FLOOR)), textcoords="offset points",
                        xytext=(4, 5), fontsize=7)
    hci = _pick(args.hci_csv, "datasets/hci_data", "hci_*.csv") if args.hci_csv else None
    if hci is not None and Path(hci).exists():  # classical selected-CI baseline, same D as SqDRIFT
        h_rows, _ = read_table(hci)
        h_rows.sort(key=lambda r: r["D"])
        ax.plot([r["D"] for r in h_rows], [max(r["error_Ha"], FLOOR) for r in h_rows], marker="v", ms=5, lw=2,
                ls="--", color=C_HCI, label="HCI (selected CI)")
        print(f"[nnz] HCI: {hci}")
    ax.axvline(meta["dim"], color="k", ls=":", lw=1, label=f"Full CI space ({meta['dim']})")
    style(ax, "Non-zero parameters", "Energy error (Ha.)", logx=True)
    ax.set_title("Error vs non-zero parameters", fontsize=9)
    ax.legend(fontsize=7)
    _finish(fig, args, "nnz.pdf")


# ----------------------------------------------------------------------------------------- shots
def plot_shots(args, plt, ax=None):
    csv_path = _pick(args.tnqe_csv, "datasets/tnqe_data", "*_tnqe_nnz_*.csv")
    npz_path = _pick(args.sqdrift_npz, "datasets/sqdrift_data", "sqdrift_nnz_*.npz")
    if npz_path is None:
        print("[shots] missing SqDRIFT npz; skipped")
        nodata(ax, "SqDRIFT npz")
        return
    rows, comments = read_table(csv_path) if csv_path is not None and Path(csv_path).exists() else ([], [])
    hdr = header_kv(comments)
    h1n = args.h1norm or hdr.get("h_1norm")
    if rows and h1n is None:
        print("[shots] h_1norm not in the TNQE CSV header (pass --h1norm); TNQE points skipped")
        rows = []
    sq, meta = load_sq(npz_path)
    if "budget" not in sq.files:
        raise SystemExit(f"[shots] {npz_path} has no `budget` array; re-run sqdrift_nnz_curve.py (new version)")
    print(f"[shots] TNQE: {csv_path}\n[shots] SqDRIFT: {npz_path}")

    fig, ax = _new_ax(plt, ax)
    ax.axhspan(FLOOR, CHEM_ACC, color=(0.2, 0.7, 0.4), alpha=0.25, label="Chem. acc.")

    for name, label, color, marker in (("budget", "SqDRIFT", C_SQ, "s"), ("budget_sym", "SqDRIFT (sym.)", C_SQS, "D")):
        if name not in sq.files:
            continue
        a = sq[name]
        mx, my, lo, hi = group_median(a[:, 3], np.maximum(a[:, 7], FLOOR), a[:, 0])
        ax.fill_between(mx, np.maximum(lo, FLOOR), np.maximum(hi, FLOOR), color=color, alpha=0.15, linewidth=0)
        ax.plot(mx, my, marker=marker, ms=4.5, lw=2, color=color, label=label)
        s_acc = first_below(mx, my)
        print(f"[shots] {label}: shots to reach chem. acc. ~ {s_acc if s_acc is None else f'{s_acc:.3g}'}")

    t = [r for r in rows if r["series"] == "tnqe_givens" and r["calls"] > 0 and not np.isnan(r["delta_H"])]
    if t:
        fac = 0.5 if args.tnqe_shots_model == "pairs" else 1.0
        sh = np.array([fac * r["calls"] * (h1n**2 / r["delta_H"] ** 2 + 1.0 / r["delta_S"] ** 2) for r in t])
        er = np.maximum(np.array([r["error_Ha"] for r in t]), FLOOR)
        ax.plot(sh, er, marker="h", ms=6, lw=2.4, color=C_TNQE, label="TNQE (Givens)")
        for r, x, y in zip(t, sh, er):
            ax.annotate(f"M={int(r['index'])}", (x, y), textcoords="offset points", xytext=(4, 5), fontsize=7)
        print("[shots] TNQE shots per M:", {int(r["index"]): f"{x:.3g}" for r, x in zip(t, sh)},
              f"(delta_H={t[0]['delta_H']:g}, delta_S={t[0]['delta_S']:g}, model={args.tnqe_shots_model})")
        n_circ_per_nr = len(meta["krylov_ks"]) * meta["shots"]
        print(f"[shots] to give SqDRIFT the same budget as TNQE at M={int(t[-1]['index'])}: "
              f"--n-randomizations ~ {sh[-1] / n_circ_per_nr:.0f} (S={meta['shots']}, ks={meta['krylov_ks']})")
    else:
        print("[shots] no TNQE rows with calls/delta in the CSV")

    style(ax, "Total QPU shots", "Energy error (Ha.)", logx=True)
    ax.set_title("Error vs total QPU shots", fontsize=9)
    ax.legend(fontsize=7)
    _finish(fig, args, f"shots_{npz_path.stem}.pdf")


# --------------------------------------------------------------------------------------------- pes
def plot_pes(args, plt, ax=None):
    pes_path = _pick(args.pes_csv, "datasets/sqdrift_data", "sqdrift_pes_*.csv")
    if pes_path is None:
        print("[pes] no sqdrift_pes_*.csv found; skipped")
        nodata(ax, "sqdrift_pes CSV")
        return
    import h5py

    tn_path = _pick(args.tnqe_h5, "datasets/tnqe_data", "*tnqe_givens_pe_curves*.h5")
    uc_path = _pick(args.uccsd_h5, "datasets/tnqe_data", "*uccsd_pe_curves*.h5")
    rows, comments = read_table(pes_path)
    hdr = json.loads(comments[0]) if comments else {}
    print(f"[pes] SqDRIFT: {pes_path}\n[pes] TNQE: {tn_path}\n[pes] UCCSD: {uc_path}")

    r_x = col(rows, "bond_length")
    e_exact, e_nuc = col(rows, "e_exact"), col(rows, "e_nuc")
    n_x = col(rows, "n_x").astype(int)
    order = np.argsort(r_x)

    fig, ax = _new_ax(plt, ax)
    ax.axhspan(FLOOR, CHEM_ACC, color=(0.2, 0.7, 0.4), alpha=0.25, label="Chem. acc.")

    shots = hdr.get("total_shots")
    lab = f"SqDRIFT ({shots:,} shots)" if isinstance(shots, int) else "SqDRIFT"
    ax.plot(r_x[order], np.maximum(col(rows, "error"), FLOOR)[order], marker="s", ms=4.5, lw=2.2, color=C_SQ, label=lab)
    es = np.array([r["error_sym"] if isinstance(r["error_sym"], float) else np.nan for r in rows])
    if np.isfinite(es).any():
        ax.plot(r_x[order], np.maximum(es, FLOOR)[order], marker="D", ms=3.5, lw=1.6, color=C_SQS, label="SqDRIFT (sym.)")
    if args.pes_csv_big and Path(args.pes_csv_big).exists():  # optional second run at a larger shot budget
        rows_b, comm_b = read_table(args.pes_csv_big)
        hdr_b = json.loads(comm_b[0]) if comm_b else {}
        xb = col(rows_b, "bond_length")
        ob = np.argsort(xb)
        sb = hdr_b.get("total_shots")
        lab_b = f"SqDRIFT ({sb:,} shots)" if isinstance(sb, int) else "SqDRIFT (larger budget)"
        ax.plot(xb[ob], np.maximum(col(rows_b, "error"), FLOOR)[ob], marker="o", ms=5, lw=1.8, ls="--",
                color=(0.9, 0.45, 0.1), label=lab_b)
        print(f"[pes] larger-budget SqDRIFT: {args.pes_csv_big}")

    def from_h5(path, field_idx, add_nuc):
        xs, ys = [], []
        with h5py.File(path, "r") as f:
            for i, nx in enumerate(n_x):
                if str(nx) not in f:
                    continue
                e = np.atleast_1d(f[str(nx)]["energies"][()])
                if field_idx >= len(e):
                    continue
                tot = e[field_idx] + (e_nuc[i] if add_nuc else 0.0)
                xs.append(r_x[i])
                ys.append(max(tot - e_exact[i], FLOOR))
        o = np.argsort(xs)
        return np.array(xs)[o], np.array(ys)[o]

    if tn_path is not None:
        x, y = from_h5(tn_path, args.tnqe_M - 1, True)
        ax.plot(x, y, marker="h", ms=6, lw=2.2, color=C_TNQE,
                label=f"TNQE (chi={system_info(args)['chi']}, M={args.tnqe_M})")
    if uc_path is not None:
        x, y = from_h5(uc_path, 0, False)
        ax.plot(x, y, marker="^", ms=5, lw=2.2, color=C_UCC, label="UCCSD (1st-order Trotter)")

    info = system_info(args)
    style(ax, info["xlabel"], "Energy error vs. FCI (Ha.)")
    ax.set_title(f"PE-curve error ({info['name']}, {info['basis']})", fontsize=9)
    ax.legend(fontsize=7)
    print("[pes] TNQE points are as stored in the .h5; the hand-patched points of pe_curve_plots.ipynb are NOT applied")
    _finish(fig, args, f"pes_{pes_path.stem}.pdf")


# -------------------------------------------------------------------------------------------- cnot
def plot_cnot(args, plt, ax=None):
    p = _pick(args.cnot_json, "datasets/sqdrift_data", "circuit_cost_*.json")
    if p is None:
        print("[cnot] no circuit_cost_*.json found; skipped")
        nodata(ax, "circuit_cost JSON")
        return
    d = json.loads(Path(p).read_text())
    names, vals = [r[0] for r in d["rows"]], [r[1] for r in d["rows"]]
    colors = [C_SQ if n.startswith("SqDRIFT") else C_TNQE if n.startswith("TNQE") else C_UCC for n in names]
    fig, ax = _new_ax(plt, ax, figsize=(7.2, 4.0))
    ax.barh(names[::-1], vals[::-1], color=colors[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("CNOTs per circuit (textbook count)", fontsize=10)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(alpha=0.15, axis="x")
    ax.set_title(f"Circuit cost ({d['n_qubits']} qubits)", fontsize=9)
    _finish(fig, args, "cnot.pdf")


# ------------------------------------------------------------------------------------------- noise
def plot_noise(args, plt, axes=None):
    """axes=None: own 2x2 figure (error and parameters). axes=(ax_tnqe, ax_sqdrift): error panels only."""
    sweep_files = []
    for pat in (args.delta_sweep_csv or []):
        sweep_files += sorted(glob.glob(pat))
    if not sweep_files and not args.delta_sweep_csv:  # only when no pattern was given at all
        sweep_files = sorted(glob.glob(str(ROOT / "datasets/tnqe_data/*tnqe_delta_sweep*.csv")))
    npz_files = []
    for pat in (args.noise_npz or []):
        npz_files += sorted(glob.glob(pat))

    if axes is None:
        if not sweep_files and not npz_files:
            print("[noise] need --delta-sweep-csv and/or --noise-npz; skipped")
            return
        if sweep_files:
            fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex="col")
            (ax_te, ax_se), (ax_tn, ax_sd) = axs
        else:  # SqDRIFT only (e.g. no TNQE at this size): one column
            fig, (ax_se, ax_sd) = plt.subplots(2, 1, figsize=(6, 7.2), sharex="col")
            ax_te = ax_tn = None
    else:
        fig = None
        ax_te, ax_se = axes
        ax_tn = ax_sd = None

    if sweep_files:
        rows = []
        for sp in sweep_files:  # merge files (e.g. one job per delta); duplicate delta_S values are pooled
            rows += read_table(sp)[0]
        Mmax = max(r["M"] for r in rows)
        fin = [r for r in rows if r["M"] == Mmax]
        ds = np.unique([r["delta_S"] for r in fin])
        for ax, key, lab in ((ax_te, "error_Ha", "Energy error (Ha.)"), (ax_tn, "nnz", "Non-zero parameters")):
            if ax is None:
                continue
            vals = [np.array([r[key] for r in fin if r["delta_S"] == d]) for d in ds]
            if key == "error_Ha":
                vals = [np.maximum(v, FLOOR) for v in vals]
            med = np.array([np.median(v) for v in vals])
            ax.plot(ds, med, marker="h", ms=6, lw=2.2, color=C_TNQE)
            ax.fill_between(ds, [v.min() for v in vals], [v.max() for v in vals], color=C_TNQE, alpha=0.2, linewidth=0)
            style(ax, "TNQE noise $\\delta_S$ (matrix-element std)", lab, logy=(key == "error_Ha"), logx=True)
        ax_te.axhline(CHEM_ACC, color=(0.2, 0.7, 0.4), ls="--", lw=1.2)
        ax_te.set_title(f"TNQE noise, M={int(Mmax)}", fontsize=9)
        print(f"[noise] TNQE sweep files: {sweep_files}; delta_S = {ds}")
    else:
        nodata(ax_te, "tnqe_delta_sweep CSV")

    if npz_files:
        pts = []
        for p in npz_files:
            d, meta = load_sq(p)
            a = d["sqdrift"][d["sqdrift"][:, 0] >= 1.0][-1]  # all sampled determinants
            s_acc = np.nan  # shots (budget curve) at which the median error first drops below chem. accuracy
            if "budget" in d.files:
                b = d["budget"]
                mx, my, _, _ = group_median(b[:, 3], b[:, 7], b[:, 0])
                s = first_below(mx, my)
                s_acc = np.nan if s is None else float(s)
            pts.append((meta.get("depol_per_cnot", 0.0), a[5], a[4], p, s_acc))
        pts.sort()
        eps = np.array([p[0] for p in pts])
        err = np.maximum(np.array([p[1] for p in pts]), FLOOR)
        dd = np.array([p[2] for p in pts])
        pos = eps > 0
        sacc = np.array([p[4] for p in pts])
        for ax, y, lab in ((ax_se, sacc, "Shots to reach chem. acc."), (ax_sd, dd, "Non-zero parameters D")):
            if ax is None:
                continue
            ax.plot(eps[pos], y[pos], marker="s", ms=6, lw=2.2, color=C_SQ)
            if (~pos).any() and np.isfinite(y[~pos][0]):
                ax.axhline(y[~pos][0], color=C_SQ, ls=":", lw=1.5, label="noiseless")
                ax.legend(fontsize=7)
            style(ax, "SqDRIFT error per CNOT $\\epsilon$ (depolarising)", lab, logy=(y is sacc), logx=True)
        if not np.isfinite(sacc).any():
            nodata(ax_se, "chem. acc. not reached in any run")
        ax_se.set_title("SqDRIFT noise: shots to chem. acc.", fontsize=9)
        for p in pts:
            print(f"[noise] SqDRIFT eps/CNOT={p[0]:g}: error={p[1]:.3e}, D={int(p[2])}, "
                  f"shots to chem. acc.={p[4]:.3g}  ({p[3]})")
    else:
        nodata(ax_se, "SqDRIFT runs with --depol-per-cnot")

    if fig is not None:  # standalone noise figure: title names only the methods shown
        shown = (["TNQE"] if sweep_files else []) + (["SqDRIFT"] if npz_files else [])
        info = system_info(args)
        fig.suptitle(f"{' and '.join(shown)} under noise: {info['name']}, {info['basis']}", fontsize=12)
    _finish(fig, args, "noise.pdf")


# ----------------------------------------------------------------------------------------- summary
def plot_equal(args, plt, ax=None):
    """Equal-footing noise comparison: both methods on ONE axis, total QPU shots.

    TNQE   : the delta sweep (tnqe_delta_sweep.jl): each delta_S gives a final error and a shot count from the
             cost model (calls * (h_1norm^2/delta_H^2 + 1/delta_S^2)); median and range over repetitions.
    SqDRIFT: the error-vs-shots (`budget`) curve of every run passed with --noise-npz, one curve per
             depolarising error per CNOT (eps = 0 is the noiseless run).
    The noise knobs differ (delta vs eps), but shots are a common currency: how many shots does each
    method need for a given accuracy under its noise? TNQE shots follow a worst-case bound; SqDRIFT's are counted.
    """
    sweep_files = []
    for pat in (args.delta_sweep_csv or []):
        sweep_files += sorted(glob.glob(pat))
    if not sweep_files and not args.delta_sweep_csv:
        sweep_files = sorted(glob.glob(str(ROOT / "datasets/tnqe_data/*tnqe_delta_sweep*.csv")))
    npz_files = []
    for pat in (args.noise_npz or []):
        npz_files += sorted(glob.glob(pat))
    if not sweep_files and not npz_files:
        print("[equal] need --delta-sweep-csv and/or --noise-npz; skipped")
        nodata(ax, "sweep CSV / noisy SqDRIFT runs")
        return

    fig, ax = _new_ax(plt, ax)
    ax.axhspan(FLOOR, CHEM_ACC, color=(0.2, 0.7, 0.4), alpha=0.25, label="Chem. acc.")

    curves = []
    for p in npz_files:
        d, meta = load_sq(p)
        if "budget" not in d.files:
            continue
        b = d["budget"]
        mx, my, _, _ = group_median(b[:, 3], np.maximum(b[:, 7], FLOOR), b[:, 0])
        curves.append((meta.get("depol_per_cnot", 0.0), mx, my))
    curves.sort(key=lambda t: t[0])
    cmap = plt.cm.YlOrBr
    for i, (eps, mx, my) in enumerate(curves):
        shade = cmap(0.35 + 0.55 * i / max(len(curves) - 1, 1))
        ax.plot(mx, my, marker="s", ms=3.5, lw=2.4 if eps == 0 else 1.7, color=shade,
                label="SqDRIFT, noiseless" if eps == 0 else f"SqDRIFT, $\\epsilon$={eps:g}/CNOT")
        s_acc = first_below(mx, my)
        print(f"[equal] SqDRIFT eps={eps:g}: shots to chem. acc. = {s_acc if s_acc is None else f'{s_acc:.3g}'}")

    rows = []
    for sp in sweep_files:
        rows += read_table(sp)[0]
    if rows:
        fac = 0.5 if args.tnqe_shots_model == "pairs" else 1.0
        Mmax = max(r["M"] for r in rows)
        fin = [r for r in rows if r["M"] == Mmax]
        pts = []
        for ds in np.unique([r["delta_S"] for r in fin]):
            sel = [r for r in fin if r["delta_S"] == ds]
            sh = fac * np.median([r["shots"] for r in sel])
            er = np.maximum(np.array([r["error_Ha"] for r in sel]), FLOOR)
            pts.append((sh, np.median(er), er.min(), er.max(), ds))
        pts.sort()
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        ax.errorbar(xs, ys, yerr=[ys - np.array([p[2] for p in pts]), np.array([p[3] for p in pts]) - ys],
                    marker="h", ms=6, lw=2.4, color=C_TNQE, capsize=3, label=f"TNQE, M={int(Mmax)} ($\\delta$ sweep)")
        for p in pts:
            ax.annotate(f"$\\delta_S$={p[4]:g}", (p[0], p[1]), textcoords="offset points", xytext=(4, 5), fontsize=6)
        print("[equal] TNQE (delta_S: shots, median error):",
              {f"{p[4]:g}": (f"{p[0]:.2g}", f"{p[1]:.1e}") for p in pts})

    style(ax, "Total QPU shots", "Energy error (Ha.)", logx=True)
    ax.set_title("Error vs shots under noise", fontsize=9)
    ax.legend(fontsize=6.5)
    _finish(fig, args, "equal.pdf")


def methods_in(args):
    """Methods that actually have data for this figure, in display order (used in figure titles)."""
    def found(p):
        return p is not None and Path(p).exists()

    out = []
    if found(_pick(args.tnqe_csv, "datasets/tnqe_data", "*_tnqe_nnz_*.csv")) or \
            found(_pick(args.tnqe_h5, "datasets/tnqe_data", "*tnqe_givens_pe_curves*.h5")):
        out.append("TNQE")
    if found(_pick(args.sqdrift_npz, "datasets/sqdrift_data", "sqdrift_nnz_*.npz")):
        out.append("SqDRIFT")
    if args.hci_csv and found(_pick(args.hci_csv, "datasets/hci_data", "hci_*.csv")):
        out.append("HCI")
    if found(_pick(args.uccsd_h5, "datasets/tnqe_data", "*uccsd_pe_curves*.h5")):
        out.append("UCCSD")
    return out


def plot_overview(args, plt):
    """Optional six-panel overview (nnz, shots, PE curve, error vs shots under noise, two noise panels)."""
    try:  # constrained layout keeps titles, labels and the figure title from colliding (matplotlib >= 3.5)
        fig, axs = plt.subplots(2, 3, figsize=(18, 10.5), layout="constrained")
    except TypeError:
        fig, axs = plt.subplots(2, 3, figsize=(18, 10.5), constrained_layout=True)
    panels = [(plot_nnz, axs[0, 0]), (plot_shots, axs[0, 1]), (plot_pes, axs[0, 2]), (plot_equal, axs[1, 0])]
    for k, (fn, ax) in enumerate(panels):
        try:
            fn(args, plt, ax=ax)
        except (SystemExit, Exception) as e:  # keep the other panels if one input is missing/broken
            nodata(ax, str(e)[:120])
            print(f"[summary] panel {fn.__name__} failed: {e}")
    try:
        plot_noise(args, plt, axes=(axs[1, 1], axs[1, 2]))
    except (SystemExit, Exception) as e:
        nodata(axs[1, 1], str(e)[:120])
        print(f"[summary] noise panels failed: {e}")
    import textwrap

    for letter, ax in zip("abcdef", axs.ravel()):
        old = ax.get_title() or ax.get_title(loc="left")
        ax.set_title("")                        # clear the centre title: matplotlib keeps centre/left/right slots
        ax.set_title("", loc="left")
        ax.set_title(textwrap.fill(f"({letter}) " + old, 40), fontsize=10, loc="left", pad=8)
    info = system_info(args)
    fig.suptitle(f"{' vs '.join(methods_in(args)) or 'No data'}: {info['name']}, {info['basis']} "
                 f"({info['qubits']} qubits)", fontsize=13)
    try:
        fig.get_layout_engine().set(w_pad=0.1, h_pad=0.12, wspace=0.08, hspace=0.12)
    except Exception:
        pass
    out = Path(args.out_prefix + "overview.pdf")
    fig.savefig(out)
    print(f"wrote {out}")


def plot_summary(args, plt):
    """THE summary figure for every molecule: error vs non-zero parameters, error vs total QPU shots, PE-curve
    error. The title lists only the methods that have data in it."""
    import textwrap

    try:
        fig, axs = plt.subplots(1, 3, figsize=(18, 5.4), layout="constrained")
    except TypeError:
        fig, axs = plt.subplots(1, 3, figsize=(18, 5.4), constrained_layout=True)
    for fn, ax in ((plot_nnz, axs[0]), (plot_shots, axs[1]), (plot_pes, axs[2])):
        try:
            fn(args, plt, ax=ax)
        except (SystemExit, Exception) as e:
            nodata(ax, str(e)[:120])
            print(f"[summary] panel {fn.__name__} failed: {e}")
    for letter, ax in zip("abc", axs):
        old = ax.get_title() or ax.get_title(loc="left")
        ax.set_title("")
        ax.set_title("", loc="left")
        ax.set_title(textwrap.fill(f"({letter}) " + old, 45), fontsize=10, loc="left", pad=8)
    info = system_info(args)
    fig.suptitle(f"{' vs '.join(methods_in(args)) or 'No data'}: {info['name']}, {info['basis']} "
                 f"({info['qubits']} qubits)", fontsize=13)
    out = Path(args.out_prefix + "summary.pdf")
    fig.savefig(out)
    print(f"wrote {out}")


# ------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--which", nargs="+",
                   choices=["nnz", "shots", "pes", "equal", "cnot", "noise", "summary", "overview"],
                   default=["summary"])
    p.add_argument("--tnqe-csv", default=None, help="tnqe_run.jl / export_tnqe_nnz.jl output")
    p.add_argument("--sqdrift-npz", default=None, help="sqdrift_nnz_curve.py output (with budget arrays)")
    p.add_argument("--hci-csv", default=None, help="hci_curve.py output to overlay in the nnz panel")
    p.add_argument("--tnqe-index", type=int, nargs=2, default=[2, 4], metavar=("LO", "HI"),
                   help="TNQE points (index = M) shown in the nnz panel")
    p.add_argument("--dmrg-index", type=int, nargs=2, default=[5, 13], metavar=("LO", "HI"))
    p.add_argument("--h1norm", type=float, default=None, help="override |h1e|_1+|h2e|_1")
    p.add_argument("--tnqe-shots-model", choices=["notebook", "pairs"], default="notebook")
    p.add_argument("--pes-csv", default=None)
    p.add_argument("--pes-csv-big", default=None, help="optional second sqdrift_pes CSV (larger shot budget) to overlay")
    p.add_argument("--tnqe-h5", default=None)
    p.add_argument("--uccsd-h5", default=None)
    p.add_argument("--tnqe-M", type=int, default=4, help="which TNQE point of the PE-curve runs to plot")
    p.add_argument("--cnot-json", default=None)
    p.add_argument("--delta-sweep-csv", nargs="+", default=None, help="sweep CSV(s)/globs; default: all in datasets/tnqe_data")
    p.add_argument("--noise-npz", nargs="+", default=None, help="SqDRIFT npz files / globs at different --depol-per-cnot")
    p.add_argument("--out-prefix", default=str(ROOT / "plots" / "cost_"))
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    fns = {"nnz": plot_nnz, "shots": plot_shots, "pes": plot_pes, "equal": plot_equal, "cnot": plot_cnot,
           "noise": plot_noise, "summary": plot_summary, "overview": plot_overview}
    for w in args.which:
        try:
            fns[w](args, plt)
        except SystemExit as e:
            print(f"[{w}] skipped: {e}")


if __name__ == "__main__":
    main()
