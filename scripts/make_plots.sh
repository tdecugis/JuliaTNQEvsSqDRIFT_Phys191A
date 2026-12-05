#!/bin/bash
# Build the summary figure for one run tag (called by run_all.sh as its "plots" stage; can be run on its own):
#     plots/cost_<tag>_summary.pdf   error vs non-zero parameters | error vs total QPU shots | PE-curve error
# Missing inputs are passed as "none", which leaves an empty panel instead of using another run's files.
# Optional extras: NOISE=1 (noise figure), EXTRA_PLOTS=1 (detailed TNQE vs SqDRIFT non-zero-parameter figure).
#     SYSTEM=h2o bash scripts/make_plots.sh          # tag h2o-main; no SYSTEM = H6 (tag main)
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

rc=0
latest() { ls -t $1 2>/dev/null | head -1; }   # newest file matching a glob (unquoted on purpose)

NNZ=$(latest "datasets/tnqe_data/*_tnqe_nnz_*_${RUNTAG}.csv")
SQ=$(latest "datasets/sqdrift_data/sqdrift_nnz_*_${RUNTAG}.npz")
PES=$(latest "datasets/sqdrift_data/sqdrift_pes_${RUNTAG}.csv")
HCI=$(latest "datasets/hci_data/hci_*_${RUNTAG}.csv")
echo "tag      : $RUNTAG"
echo "TNQE csv : ${NNZ:-<none>}"
echo "SqDRIFT  : ${SQ:-<none>}"
echo "PES csv  : ${PES:-<none>}"
echo "HCI csv  : ${HCI:-<none>}"

ARGS=(--out-prefix "plots/cost_${RUNTAG}_")
ARGS+=(--tnqe-csv "${NNZ:-none}" --sqdrift-npz "${SQ:-none}" --pes-csv "${PES:-none}" --hci-csv "${HCI:-none}")
BIG=$(latest "datasets/sqdrift_data/sqdrift_pes_${RUNTAG}_big.csv")      # optional larger-budget PE run
[[ -n "$BIG" ]] && ARGS+=(--pes-csv-big "$BIG")
[[ -n "${PLOT_TNQE_H5:-}"  ]] && ARGS+=(--tnqe-h5 "$PLOT_TNQE_H5")      # set by run_all.sh per molecule
[[ -n "${PLOT_UCCSD_H5:-}" ]] && ARGS+=(--uccsd-h5 "$PLOT_UCCSD_H5")
[[ -n "${PLOT_TNQE_M:-}"   ]] && ARGS+=(--tnqe-M "$PLOT_TNQE_M")
WHICH=(summary)
if [[ -n "${NOISE:-}" ]]; then
  WHICH+=(noise)
  ARGS+=(--delta-sweep-csv "datasets/tnqe_data/*tnqe_delta_sweep*_${RUNTAG}_20*.csv")
  ARGS+=(--noise-npz "datasets/sqdrift_data/sqdrift_nnz_*_${RUNTAG}.npz" "datasets/sqdrift_data/sqdrift_nnz_*_${RUNTAG}_eps*.npz")
fi

if [[ -n "${EXTRA_PLOTS:-}" && -n "$NNZ" && -n "$SQ" ]]; then
  python scripts/plot_tnqe_vs_sqdrift.py --tnqe-csv "$NNZ" --sqdrift-npz "$SQ" --logy --logx --band \
    --out "plots/tnqe_vs_sqdrift_${RUNTAG}.pdf" || rc=1
fi

python scripts/plot_comparisons.py --which "${WHICH[@]}" "${ARGS[@]}" || rc=1

echo; echo "Plots written:"; ls -l plots/cost_"${RUNTAG}"_* 2>/dev/null
exit $rc
