#!/bin/bash
# Run the four molecule comparisons and make one summary figure per molecule: one molecule after another by
# default, or all at once with PARALLEL=1 on a machine with many cores and enough memory.
#
#   h6       H6 octahedron, STO-3G (12 qubits)        TNQE + DMRG, SqDRIFT, HCI
#   h2o      H2O double O-H stretch, STO-3G (14)       TNQE + DMRG, SqDRIFT, HCI
#   n2cas10  N2, 6-31G, (10e, 10o) (20 qubits)         SqDRIFT, HCI           (too large for this TNQE code)
#   h8       H8 chain, STO-3G (16 qubits)              SqDRIFT, HCI
#
# Usage, from anywhere (activate Julia 1.10 and the Python environment first):
#     bash scripts/run_four.sh                      # all four, one after another
#     bash scripts/run_four.sh h6 h8                # only some
#     PARALLEL=1 bash scripts/run_four.sh           # all at once (needs ~30+ cores and ~40 GB)
#     nohup bash scripts/run_four.sh > run_four.out 2>&1 &     # keep running after closing the terminal
# Env: CORES (default: all cores of the machine), SQ_EXTRA (default "--tau 1.0"), PARALLEL.
#
# Figures: plots/cost_main_summary.pdf (H6), plots/cost_h2o-main_summary.pdf, plots/cost_n2cas10-main_summary.pdf,
# plots/cost_h8-main_summary.pdf. Progress: <molecule>.out in the repo root and logs/<tag>/.
set -uo pipefail
cd "$(dirname "$0")/.."
unset SYSTEM RUNTAG SMOKE LITE STAGES NOISE   # never inherit a test setting from the calling shell
source scripts/env.sh

MOLS=(${*:-h6 h2o n2cas10 h8})
CORES="${CORES:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
export SQ_EXTRA="${SQ_EXTRA:---tau 1.0}"
if [[ "$(uname)" == Darwin ]]; then
  MEM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
else
  MEM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 ))
fi
MODE=$([[ -n "${PARALLEL:-}" ]] && echo parallel || echo sequential)
echo "== run_four: [${MOLS[*]}]  ${CORES} cores, ${MEM_GB} GB RAM, ${MODE}, SqDRIFT options: ${SQ_EXTRA}"
for m in "${MOLS[@]}"; do
  [[ "$m" =~ ^(h6|h2o|n2cas10|h8)$ ]] || { echo "ERROR: unknown molecule '$m' (h6, h2o, n2cas10, h8)"; exit 2; }
done
if [[ " ${MOLS[*]} " == *" n2cas10 "* && $MEM_GB -lt 16 ]]; then
  echo "WARNING: N2 (10e, 10o) needs roughly 5-15 GB; with ${MEM_GB} GB RAM, close other programs and run it alone."
fi
if [[ "$MODE" == parallel && $MEM_GB -lt 48 ]]; then
  echo "WARNING: running all at once needs roughly 15-40 GB; consider the sequential mode on this machine."
fi

# ---- checks and one-time setup ---------------------------------------------------------------------
command -v python >/dev/null || { echo "ERROR: python not on PATH (activate the Python environment)"; exit 2; }
if [[ " ${MOLS[*]} " == *" h6 "* || " ${MOLS[*]} " == *" h2o "* ]]; then
  command -v julia >/dev/null || { echo "ERROR: julia not on PATH (H6 and H2O run TNQE: install/load Julia 1.10)"; exit 2; }
  [[ "$(julia --version)" == *"1.10."* ]] || { echo "ERROR: $(julia --version); TNQE needs Julia 1.10.x"; exit 2; }
  echo "== Julia: instantiate + precompile (once)"
  julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' || exit 1
fi
for m in n2cas10 h8; do   # datasets for the SqDRIFT-only molecules (delete the file to regenerate)
  if [[ " ${MOLS[*]} " == *" $m "* && ! -f "datasets/pyscf_data/${m}.hdf5" ]]; then
    echo "== making dataset $m"; python scripts/make_dataset.py "$m" || exit 1
  fi
done

# ---- per-molecule settings ---------------------------------------------------------------------------
stages() { [[ "$1" == h6 || "$1" == h2o ]] && echo "tnqe sqdrift plots" || echo "sqdrift plots"; }
workers() {   # SqDRIFT worker processes per run (each run starts two SqDRIFT jobs: main and PE curve)
  local m="$1" w
  if [[ "$MODE" == parallel ]]; then
    case "$m" in n2cas10) w=$((CORES / 5));; h8) w=$((CORES / 10));; *) w=$((CORES / 32));; esac
  else
    w=$((CORES / 2))
  fi
  (( w < 1 )) && w=1
  echo "$w"
}
tag() { [[ "$1" == h6 ]] && echo main || echo "$1-main"; }

launch() {
  local m="$1"
  SYSTEM="$m" STAGES="$(stages "$m")" PY_WORKERS="$(workers "$m")" SKIP_INSTANTIATE=1 \
    bash scripts/run_all.sh > "$m.out" 2>&1
}

fail=0
if [[ "$MODE" == parallel ]]; then
  pids=()
  for m in "${MOLS[@]}"; do echo "== start $m ($(stages "$m"), $(workers "$m") workers)"; launch "$m" & pids+=($!); done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || fail=1; done
else
  for m in "${MOLS[@]}"; do
    t0=$(date +%s)
    echo "== $m: $(stages "$m"), $(workers "$m") workers  (progress: $m.out)"
    launch "$m" || fail=1
    echo "   done in $(( ($(date +%s) - t0) / 60 )) min: $(tail -n 1 "$m.out")"
  done
fi

echo
for m in "${MOLS[@]}"; do
  f="plots/cost_$(tag "$m")_summary.pdf"
  [[ -f "$f" ]] && echo "OK      $f" || { echo "MISSING $f  (see $m.out)"; fail=1; }
done
exit $fail
