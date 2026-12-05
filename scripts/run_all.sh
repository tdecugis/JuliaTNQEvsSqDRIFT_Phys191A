#!/bin/bash
# Run the comparison for ONE molecule (scripts/run_four.sh calls this for each of the four; see COMPARISON.md).
#
#   Stages  tnqe     TNQE + DMRG run at the default geometry          -> 1 Julia process
#           sweep    TNQE noise sweep (optional)                      -> up to SWEEP_PAR Julia processes
#           sqdrift  SqDRIFT main run, SqDRIFT PE curve, HCI baseline   (PY_WORKERS worker processes each)
#                    (+ SqDRIFT gate-noise runs with NOISE=1)
#           plots    summary figure plots/cost_<tag>_summary.pdf (after everything else)
#
# Usage (from anywhere):
#     SYSTEM=h2o STAGES="tnqe sqdrift plots" bash scripts/run_all.sh
#     SMOKE=1 bash scripts/run_all.sh                       # tiny end-to-end test
#
# Knobs (environment variables):
#     SYSTEM=h6|h2o|n2|n2val|n2cas10|h8|h10   molecule (default h6)
#     STAGES="tnqe sweep sqdrift plots"         stages to run (default: all)
#     PY_WORKERS=4     worker processes per SqDRIFT run
#     SQ_EXTRA="--tau 1.0"   extra options for the SqDRIFT runs
#     SKIP_INSTANTIATE=1     skip the Julia Pkg.instantiate/precompile step
#     RUNTAG=main      output tag (default: <system>-main, "main" for H6)
#
# Julia 1.10.x and the Python packages must be available (activate them in your shell first).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh                    # REPO, RUNTAG, thread env vars

need() { command -v "$1" >/dev/null || { echo "ERROR: '$1' is not on PATH but the selected stages need it. Install or activate it, then rerun."; exit 2; }; }
PY_WORKERS="${PY_WORKERS:-4}"
# TNQE builds its Hamiltonian in the electron-number sector (~1-2 GB per Julia process up to 8 orbitals),
# so all noise-sweep deltas can run at once
SWEEP_PAR="${SWEEP_PAR:-6}"
STAGES="${STAGES:-tnqe sweep sqdrift plots}"
if [[ "${SYSTEM:-}" =~ ^(n2cas10|h10)$ ]]; then   # 10 orbitals: too big for this TNQE code -> SqDRIFT + HCI only
  STAGES="${STAGES//tnqe/}"; STAGES="${STAGES//sweep/}"
fi
has() { [[ " $STAGES " == *" $1 "* ]]; }
{ has tnqe || has sweep; } && need julia
if has tnqe || has sweep; then   # Manifest.toml was resolved with Julia 1.10: refuse other versions (override: ALLOW_ANY_JULIA=1)
  JV="$(julia --version 2>/dev/null)"
  if [[ "$JV" != *"1.10."* && -z "${ALLOW_ANY_JULIA:-}" ]]; then
    echo "ERROR: found '$JV' but this project's Manifest.toml needs Julia 1.10.x."
    echo "       Put a Julia 1.10.x first on your PATH, or set ALLOW_ANY_JULIA=1 to override."
    exit 2
  fi
fi
{ has sqdrift || has plots; } && need python

export LOG="logs/${RUNTAG}"
mkdir -p "$LOG" plots datasets/tnqe_data datasets/sqdrift_data
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1

# ---- system: SYSTEM=h6 (default, 12 qubits) or SYSTEM=h2o (14 qubits, stretched O-H; N_X=<geometry index>) ----
SYSTEM="${SYSTEM:-h6}"
case "$SYSTEM" in
  h6)
    SYS_JL=(); SYS_PY=(); PES_SYS=()
    PES_GEOMS=(5 7 9 11 13 15 17 19 21 23 25 27 29 31); PES_SMOKE=(13 15 17)
    # the repo's stored H6 PE curves (TNQE chi=4, M=4; UCCSD), named explicitly so H2O's file is never picked
    export PLOT_TNQE_H5=datasets/tnqe_data/h6_octahedron_sto3g_tnqe_givens_pe_curves_2024-03-15.h5 \
           PLOT_UCCSD_H5=datasets/tnqe_data/h6_octahedron_sto3g_uccsd_pe_curves_2024-03-15.h5 PLOT_TNQE_M=4 ;;
  h2o)
    NX="${N_X:-11}"                                   # n_x = 11 -> O-H = 1.5 A
    export TNQE_SYSTEM=h2o TNQE_NX="$NX"              # read by tnqe_delta_sweep.jl
    SYS_JL=(--system h2o --n_x "$NX")
    SYS_PY=(--data "datasets/pyscf_data/h2o_sto3g_032024%0918.hdf5" --geom-index "$NX")
    PES_SYS=(--data "datasets/pyscf_data/h2o_sto3g_032024%0918.hdf5" --ini configs/pyscf_configs/h2o_stretch_sto3g.ini --bond-factor 1.0)
    PES_GEOMS=(2 4 6 8 10 12 14 16 18 20 22 24 26); PES_SMOKE=(10 12 14)
    # stored TNQE PE-curve data of the repo (chi=3, M=4 stored; the repo plots M=3); no UCCSD file exists for H2O
    export PLOT_TNQE_H5=datasets/tnqe_data/h2o_stretch_sto3g_tnqe_givens_pe_curves_2024-03-20.h5 PLOT_UCCSD_H5=none PLOT_TNQE_M=3 ;;
  n2|n2val|h8|n2cas10|h10)   # datasets made by: python scripts/make_dataset.py n2   (or n2val, h8, n2cas10, h10)
    DATA="datasets/pyscf_data/${SYSTEM}.hdf5"
    [[ -f "$DATA" ]] || { echo "ERROR: $DATA missing; run: python scripts/make_dataset.py $SYSTEM"; exit 2; }
    if [[ "$SYSTEM" == n2 || "$SYSTEM" == n2val || "$SYSTEM" == n2cas10 ]]; then NX="${N_X:-9}"; PES_GEOMS=(1 3 5 7 9 11 13 15 17 19 21 23); PES_SMOKE=(7 9 11)
    else NX="${N_X:-11}"; PES_GEOMS=(1 3 5 7 9 11 13 15 17 19 21 23 25); PES_SMOKE=(9 11 13); fi
    export TNQE_SYSTEM="$SYSTEM" TNQE_NX="$NX"
    SYS_JL=(--system "$SYSTEM" --n_x "$NX")
    SYS_PY=(--data "$DATA" --geom-index "$NX")
    PES_SYS=(--data "$DATA" --ini "configs/pyscf_configs/${SYSTEM}.ini" --bond-factor 1.0)
    # each TNQE run is long at 8 orbitals: smaller default noise sweep (override with SWEEP_DELTAS / TNQE_REPS)
    SWEEP_DELTAS="${SWEEP_DELTAS:-1e-3 1e-5 1e-7}"; export TNQE_REPS="${TNQE_REPS:-1}"
    export PLOT_TNQE_H5=none PLOT_UCCSD_H5=none ;;   # no stored TNQE / UCCSD PE curves exist for these
  *) echo "ERROR: unknown SYSTEM '$SYSTEM' (use h6, h2o, n2, n2val, n2cas10, h8 or h10)"; exit 2 ;;
esac
export SYSTEM

if [[ -n "${SMOKE:-}" ]]; then
  TNQE_EXTRA=(--M_max 2 --sweeps1 1 --sweeps2 1 --dmrg_steps 1 --anneal_iters 20000)
  export TNQE_MMAX=2 TNQE_REPS=1 TNQE_SWEEPS="1,1"
  SQ=(--n-randomizations 5 --shots 64 --repeats 2)
  PES=(--geoms "${PES_SMOKE[@]}")
elif [[ -n "${LITE:-}" ]]; then   # reduced real run: fewer states/sweeps, smaller noise sweep (tag "lite")
  TNQE_EXTRA=(--M_max 3 --sweeps1 2 --sweeps2 3)
  export TNQE_MMAX=3 TNQE_REPS=1 TNQE_SWEEPS="2,3"
  SWEEP_DELTAS="${SWEEP_DELTAS:-1e-3 1e-5 1e-7}"
  SQ=(); PES=(--geoms "${PES_GEOMS[@]}")
else
  TNQE_EXTRA=(); SQ=(); PES=(--geoms "${PES_GEOMS[@]}")
fi

echo "== run_all: tag=$RUNTAG stages=[$STAGES] PY_WORKERS=$PY_WORKERS SWEEP_PAR=$SWEEP_PAR  logs: $LOG/"

# ---- Julia packages: do this once, before several Julia processes start at the same time -----
if [[ -z "${SKIP_INSTANTIATE:-}" ]] && { has tnqe || has sweep; }; then
  echo "== Julia: instantiate + precompile (log: $LOG/instantiate.log)"
  julia --project="$REPO" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' > "$LOG/instantiate.log" 2>&1 \
    || echo "WARNING: Pkg.instantiate failed, see $LOG/instantiate.log"
fi

pids=(); names=()
# run NAME DIR CMD...   : background job in DIR with its own log
run() {
  local name="$1" dir="$2"; shift 2
  ( cd "$dir" && exec "$@" ) > "$LOG/${name}.log" 2>&1 &
  pids+=($!); names+=("$name")
}

# ---- Task A: TNQE + DMRG ----------------------------------------------------------------------
if has tnqe; then
  run tnqe_main scripts julia --project="$REPO" tnqe_run.jl --tag "$RUNTAG" ${SYS_JL[@]+"${SYS_JL[@]}"} ${TNQE_EXTRA[@]+"${TNQE_EXTRA[@]}"}
fi

# ---- Task B: TNQE noise sweep, SWEEP_PAR deltas at a time -------------------------------------
if has sweep; then
  export REPO
  ( printf '%s\n' ${SWEEP_DELTAS:-1e-3 1e-4 1e-5 1e-6 1e-7 1e-8} | xargs -P "$SWEEP_PAR" -I{} \
      bash -c 'cd scripts && julia --project="$REPO" tnqe_delta_sweep.jl {} > "../$LOG/sweep_{}.log" 2>&1' ) &
  pids+=($!); names+=("tnqe_sweep")
fi

# ---- Tasks C-F: SqDRIFT / circuit cost --------------------------------------------------------
if has sqdrift; then
  python scripts/circuit_cost.py > "$LOG/circuit_cost_selftest.log" 2>&1 || echo "WARNING: circuit_cost self-test failed ($LOG/circuit_cost_selftest.log)"
  run sqdrift_main . python scripts/sqdrift_nnz_curve.py --workers "$PY_WORKERS" --ideal --no-plot --tag "$RUNTAG" \
      ${SYS_PY[@]+"${SYS_PY[@]}"} ${SQ[@]+"${SQ[@]}"} ${SQ_EXTRA:-}
  run hci          . python scripts/hci_curve.py --tag "$RUNTAG" ${SYS_PY[@]+"${SYS_PY[@]}"}   # classical selected-CI baseline
  run sqdrift_pes  . python scripts/sqdrift_pes.py --workers "$PY_WORKERS" --tag "$RUNTAG" \
      ${SQ[@]+"${SQ[@]}"} ${SQ_EXTRA:-} ${PES_SYS[@]+"${PES_SYS[@]}"} ${PES[@]+"${PES[@]}"}
  if [[ -n "${NOISE:-}" ]]; then   # SqDRIFT gate-noise runs, only for the optional noise figure (NOISE=1)
    for e in 1e-4 1e-3 3e-3; do
      run "sqdrift_eps$e" . python scripts/sqdrift_nnz_curve.py --workers "$PY_WORKERS" --depol-per-cnot "$e" \
          --tag "${RUNTAG}_eps${e}" --no-plot ${SYS_PY[@]+"${SYS_PY[@]}"} ${SQ[@]+"${SQ[@]}"} ${SQ_EXTRA:-}
    done
  fi
fi

# ---- wait and report --------------------------------------------------------------------------
echo "== launched ${#pids[@]} background jobs; waiting (tail -f $LOG/*.log to watch)"
fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "ok:     ${names[$i]}"; else echo "FAILED: ${names[$i]}  (see $LOG/${names[$i]}.log)"; fail=1; fi
done

# ---- Task G: plots (runs even if something failed; missing inputs give empty panels) ----------
if has plots; then
  echo "== plots"
  bash scripts/make_plots.sh 2>&1 | tee "$LOG/plots.log"
  [[ ${PIPESTATUS[0]} -ne 0 ]] && { echo "FAILED: plots (see $LOG/plots.log)"; fail=1; }
fi

(( fail )) && echo "== finished WITH FAILURES (see above)" || echo "== finished OK"
echo "Overview figure: plots/cost_${RUNTAG}_summary.pdf"
exit $fail
