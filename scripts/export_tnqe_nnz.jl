# Export the TNQE / DMRG "energy error vs non-zero parameters" data (plus QPU-call counts) to CSV.
#
# This is meant to be `include`d from the demo_tnqe.ipynb session (or any session) AFTER the
# TNQE loop (cell 6) and the DMRG loop (cell 10) have run, because it reads their in-memory
# results: givens_evec3, givens_pvec3, givens_cvec3, dmrg3_evec, dmrg3_pvec, and tnqe3 (for
# e_nuc, e_fci, h1e, h2e) and op1 (for the QPU-noise sizes delta).
#
#   include("../scripts/export_tnqe_nnz.jl")        # from notebooks/
#   include("export_tnqe_nnz.jl")                   # from scripts/
#
# Output: ../datasets/tnqe_data/h6_octahedron_sto3g_tnqe_nnz_<date>.csv  (path relative to the
# calling directory; override by setting `nnz_csv_path` before including).
#
# CSV columns:  series, index, nnz, energy_Ha, error_Ha, calls, delta_H, delta_S
#   series   : tnqe_givens | dmrg
#   index    : 1-based position in the notebook vectors
#              (tnqe_givens: index = M, number of MPS states; dmrg: index-1 = extra bond dim over chi=4)
#   nnz      : CountNonZeros(phi_list)   (QN-allowed one-hot tensor slots, summed over states and sites)
#   energy_Ha: total energy (electronic + nuclear repulsion)
#   error_Ha : energy_Ha - e_fci
#   calls    : cumulative `tot_calls` (cross-state H and S matrix-element evaluations) after reaching
#              this M; 0 for M=1; NaN for dmrg
#   delta_H, delta_S : Gaussian QPU-noise sizes in H and S used in the sweeps (op1.delta); NaN for dmrg
# The header comment records h_1norm = |h1e|_1 + |h2e|_1 used by the shot-count model of
# notebooks/cost_estimates.ipynb (shots per H element = h_1norm^2 / delta_H^2, per S element 1/delta_S^2).
#
# All points are exported; the plotting scripts select the same slices as the notebook
# (tnqe_givens indices 2:4, dmrg indices 5:13) by default.

using Dates
using LinearAlgebra

if !@isdefined(nnz_csv_path)
    nnz_csv_path = "../datasets/tnqe_data/h6_octahedron_sto3g_tnqe_nnz_$(Dates.today()).csv"
end

# Look up the first defined (pvec, evec) variable pair in Main.
# `givens_*3` are created at the very end of notebook cell 6; `tnqe3_*` are filled inside its
# loop, so they exist (possibly only partially) even if that cell was interrupted or errored.
function _nnz_pick(pairs)
    for names in pairs
        if all(n -> isdefined(Main, n), names)
            return names, [getfield(Main, n) for n in names]
        end
    end
    return nothing
end

let
    tn = _nnz_pick([(:givens_pvec3, :givens_evec3, :givens_cvec3), (:tnqe3_pvec, :tnqe3_evec, :tnqe3_cvec)])
    tn === nothing && error("Neither givens_pvec3/evec3/cvec3 nor tnqe3_pvec/evec/cvec exist: " *
                            "run notebook cell 6 (the TNQE loop) to completion first.")
    names, (pv, ev, cv) = tn
    println("TNQE series from `$(names[1])`, `$(names[2])`, `$(names[3])`: $(length(pv)) points")
    if names[1] == :tnqe3_pvec
        @warn "givens_pvec3 is not defined: cell 6 did not finish. Using tnqe3_pvec/tnqe3_evec, " *
              "which may be incomplete (re-run cell 6 to the end for the full curve)."
    end
    length(pv) == length(ev) || @warn "pvec/evec lengths differ; truncating to the shorter"

    dm = _nnz_pick([(:dmrg3_pvec, :dmrg3_evec)])
    dm === nothing && @warn "dmrg3_pvec/dmrg3_evec not defined (run cell 10); exporting TNQE only."

    cd_ = isdefined(Main, :tnqe3) ? getfield(Main, :tnqe3).chem_data : getfield(Main, :chemical_data)
    shift = cd_.e_nuc - cd_.e_fci          # evec + shift = energy error
    h_1norm = norm(cd_.h1e, 1) + norm(cd_.h2e, 1)   # vector 1-norms, as in notebooks/cost_estimates.ipynb

    dH, dS = NaN, NaN
    if isdefined(Main, :op1) && length(getfield(Main, :op1).delta) >= 2
        dH, dS = getfield(Main, :op1).delta[1], getfield(Main, :op1).delta[2]
    else
        @warn "op1.delta (QPU noise) not found; delta_H/delta_S exported as NaN. " *
              "Set them by hand in the CSV or define `op1` before including."
    end

    open(nnz_csv_path, "w") do io
        println(io, "# e_fci=$(cd_.e_fci) e_nuc=$(cd_.e_nuc) N_spt=$(cd_.N_spt) N_el=$(cd_.N_el) h_1norm=$(h_1norm)")
        println(io, "series,index,nnz,energy_Ha,error_Ha,calls,delta_H,delta_S")
        for (k, (p, e)) in enumerate(zip(pv, ev))
            calls = k == 1 ? 0 : (k - 1 <= length(cv) ? cv[k-1] : NaN)
            println(io, "tnqe_givens,$(k),$(p),$(e + cd_.e_nuc),$(e + shift),$(calls),$(dH),$(dS)")
        end
        if dm !== nothing
            for (k, (p, e)) in enumerate(zip(dm[2]...))
                println(io, "dmrg,$(k),$(p),$(e + cd_.e_nuc),$(e + shift),NaN,NaN,NaN")
            end
        end
    end
    println("Wrote $(nnz_csv_path)")
end
