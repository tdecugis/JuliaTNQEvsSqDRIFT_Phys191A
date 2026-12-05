# Environment shared by the run scripts (scripts/run_all.sh, run_four.sh, make_plots.sh, run_n2_scaling.sh).
# Activate Julia 1.10 and the Python environment in your shell first (e.g. `conda activate tnqe`).

export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Julia must be 1.10.x (Manifest.toml was resolved with Julia 1.10); the scripts use this repo's project.
export JULIA_PROJECT="$REPO"

# ---- run tag: everything a run writes is tagged so different molecules and tests never mix ---------
BASETAG=main
[[ -n "${LITE:-}" ]] && BASETAG=lite
[[ -n "${SMOKE:-}" ]] && BASETAG=smoke
[[ -n "${SYSTEM:-}" && "${SYSTEM}" != "h6" ]] && BASETAG="${SYSTEM}-${BASETAG}"   # e.g. h2o-main (hyphen, so '*_main.*' globs of the H6 run never match it)
export RUNTAG="${RUNTAG:-$BASETAG}"
export TNQE_TAG="$RUNTAG"

# Avoid oversubscription when several processes run side by side:
export OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# macOS: allow the SqDRIFT worker processes (fork) to start without the Objective-C fork-safety abort
[[ "$(uname)" == Darwin ]] && export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES

if command -v julia >/dev/null; then
  JV="$(julia --version 2>/dev/null)"
  [[ "$JV" == *"1.10."* ]] || echo "NOTE: $JV -- the TNQE stages need Julia 1.10.x (Manifest.toml)"
fi
