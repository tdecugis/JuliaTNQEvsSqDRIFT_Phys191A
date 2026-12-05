#!/bin/bash
# SqDRIFT-only scaling series on N2 at N-N = 1.6 A, frozen 1s cores, 10 active electrons:
#     8o  STO-3G   (dataset "n2",      shared with TNQE)        16 qubits,  3,136 determinants
#     10o 6-31G    (dataset "n2cas10")                          20 qubits,  63,504
#     12o 6-31G    (dataset "n2cas12")                          24 qubits,  627,264
#     14o 6-31G    (dataset "n2cas14")                          28 qubits,  4,008,004
# Same SqDRIFT settings for every size (N_r = 500 per k, 512 shots, k = 1,2,3), so the plot shows how the cost of
# reaching the ground state grows once the space can no longer be sampled completely.
#
# Usage (repo root, Python environment active; datasets are generated on first use, which needs pyscf):
#     TIMING=1 bash scripts/run_n2_scaling.sh          # quick timing probe: 5 circuits per k at each size
#     nohup bash scripts/run_n2_scaling.sh > run_n2_scaling.out 2>&1 &
#     bash scripts/run_n2_scaling.sh 10 12             # only some sizes
# Then: python scripts/plot_scaling.py                 -> plots/n2_scaling.pdf
# Env: PY_WORKERS (default 32), OMP/RAYON threads are set to 1 by scripts/env.sh.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
command -v python >/dev/null || { echo "ERROR: python not on PATH"; exit 2; }

SIZES=(${*:-8 10 12 14})
W="${PY_WORKERS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"   # default: all cores
mkdir -p logs/n2scale datasets/sqdrift_data plots

if [[ -n "${TIMING:-}" ]]; then
  EXTRA=(--n-randomizations 5 --shots 64 --no-budget --fractions 1.0 --repeats 1); SUFFIX=_timing
else   # lighter analysis than the H6 runs: the subspace diagonalisations get expensive at millions of determinants
  EXTRA=(--repeats 3 --fractions 0.02 0.05 0.1 0.2 0.35 0.5 0.75 1.0 --budgets 0.02 0.1 0.3 1.0 --symmetrize no); SUFFIX=
fi
# peak memory: GNU time -v ("Maximum resident set size") on Linux, BSD time -l on macOS
TIMER=(); [[ -x /usr/bin/time ]] && { [[ "$(uname)" == Darwin ]] && TIMER=(/usr/bin/time -l) || TIMER=(/usr/bin/time -v); }

for n in "${SIZES[@]}"; do
  if [[ "$n" == 8 ]]; then NAME=n2; GEOM=9; elif [[ "$n" == 10 ]]; then NAME=n2cas10; GEOM=9; else NAME="n2cas${n}"; GEOM=1; fi
  DATA="datasets/pyscf_data/${NAME}.hdf5"
  if [[ ! -f "$DATA" ]]; then
    echo "== generating $DATA"; python scripts/make_dataset.py "$NAME" || { echo "FAILED: dataset $NAME"; continue; }
  fi
  LOGF="logs/n2scale/${n}o${SUFFIX}.log"
  echo "== N2 (10e, ${n}o): log $LOGF"
  t0=$(date +%s)
  ${TIMER[@]+"${TIMER[@]}"} python scripts/sqdrift_nnz_curve.py --data "$DATA" --geom-index "$GEOM" --workers "$W" \
      --tag "n2scale_${n}o${SUFFIX}" "${EXTRA[@]}" ${SQ_EXTRA:-} > "$LOGF" 2>&1   # SQ_EXTRA="--n-excitations 25" etc.
  rc=$?
  echo "   exit $rc after $(( $(date +%s) - t0 )) s;  $(grep -h 'FINAL sqdrift:' "$LOGF" | head -1)"
  grep -hE "Maximum resident set size|maximum resident set size" "$LOGF" | sed 's/^/   /'
  if [[ -z "${TIMING:-}" ]]; then   # classical selected-CI baseline at the same geometry
    python scripts/hci_curve.py --data "$DATA" --geom-index "$GEOM" --tag "n2scale_${n}o" > "logs/n2scale/${n}o_hci.log" 2>&1 \
      && echo "   HCI done (logs/n2scale/${n}o_hci.log)" || echo "   HCI FAILED (logs/n2scale/${n}o_hci.log)"
  fi
done
