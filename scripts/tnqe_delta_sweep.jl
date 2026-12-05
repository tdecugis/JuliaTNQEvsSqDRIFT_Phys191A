# TNQE noise-robustness sweep: final energy error / non-zero parameters / QPU shots vs the size of
# the simulated QPU noise `delta` (Gaussian noise added to cross-state H and S matrix elements).
#
# Same workflow as demo_tnqe.ipynb cell 6 (rotypes = fswap, fswap, givens; numsweeps = [4, 6]), but
# the initial state `tnqe0` is built once (DMRG + information-distance ordering) and every
# (delta, repetition) run starts from a deepcopy of it, so runs differ only by the noise realisation
# and the random state/orbital shuffles.
#
# Convention of notebooks/cost_estimates.ipynb: delta_S = delta, delta_H = 10 * delta_S.
#
# Run from scripts/ (relative paths), e.g.
#     julia tnqe_delta_sweep.jl                      # default delta list below
#     julia tnqe_delta_sweep.jl 1e-3 1e-5 1e-7       # custom delta_S values
#
# Output: ../datasets/tnqe_data/h6_octahedron_sto3g_tnqe_delta_sweep_<date>.csv
#   columns: delta_S, delta_H, rep, M, nnz, energy_Ha, error_Ha, calls, shots
#   calls = cumulative cross-state H/S evaluations (`tot_calls`); shots = calls * (h_1norm^2/delta_H^2
#   + 1/delta_S^2), the shot model of the cost notebook (header comment holds h_1norm).
# Rows are flushed as they finish, so partial sweeps are usable.
#
# STATUS: written without being executed; adapted from demo_tnqe.ipynb and quick_curve_h6_*.jl.

# Import modules:
using ITensors
using HDF5
using Random
using BlackBoxOptim
using Combinatorics
using LinearAlgebra
using Parameters
using ConfParser
using Dates
using SparseArrays
using Optim

# Newer ITensors versions need ITensorMPS for dmrg/MPS/randomMPS; load it only if it is missing.
if !isdefined(Main, :dmrg)
    @eval using ITensorMPS
end

# Importing the other submodules:
include("../subroutines/ChemData.jl")
include("../subroutines/ChemRoutines.jl")
include("../subroutines/GenEigRoutines.jl")
include("../subroutines/MutualInformation.jl")
include("../subroutines/OrbitalRotations.jl")
include("../subroutines/Misc.jl")
include("../subroutines/SubspaceData.jl")
include("../subroutines/Optimizer.jl")

# ---------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------
include("systems.jl")
system = get(ENV, "TNQE_SYSTEM", "h6")     # "h6" (default) or "h2o": see systems.jl
sysinfo = system_info(system)
md_fname = sysinfo.data
n_x = parse(Int, get(ENV, "TNQE_NX", string(sysinfo.n_x)))   # H6: 15 (1.2 A radius); H2O: 11 (O-H 1.5 A)
chi = sysinfo.chi
M_max = parse(Int, get(ENV, "TNQE_MMAX", "4"))
delta_ratio = 10.0                         # delta_H = delta_ratio * delta_S
n_reps = parse(Int, get(ENV, "TNQE_REPS", "3"))   # noise realisations per delta (env TNQE_REPS)
base_seed = 1234

deltas_S = length(ARGS) > 0 ? parse.(Float64, ARGS) : [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]

etol_list = [2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5]
noise_list = [1e-10, 1e-10, 1e-10, 1e-10, 1e-12, 1e-12]   # DMRG "noise" term
numsweeps = parse.(Int, split(get(ENV, "TNQE_SWEEPS", "4,6"), ","))   # env TNQE_SWEEPS="4,6"
rotypes = ["fswap", "fswap", "givens"]

# ---------------------------------------------------------------------------------------
# Chemistry, ordering and initial state (done once)
# ---------------------------------------------------------------------------------------
chemical_data_list = ReadIn("../datasets/pyscf_data/" * md_fname)
chemical_data = chemical_data_list[n_x]

e_fci, e_nuc = chemical_data.e_fci, chemical_data.e_nuc
h_1norm = norm(chemical_data.h1e, 1) + norm(chemical_data.h2e, 1)

Random.seed!(base_seed)

fci_array = FCIArray(chemical_data)
fci_mps = MPS(fci_array, siteinds("Electron", chemical_data.N_spt), cutoff=1e-16, maxdim=2^16);
S1, S2, Ipq = MutualInformation(fci_mps, collect(1:chemical_data.N_spt), chemical_data)

gp = GeomParameters(maxiter=300000, eta=-2, shrp=2.0, a_alpha=0.8)
opt_ord = InfDistAnnealing(Ipq, 1, gp, verbose=false)[1]
println("Quasi-optimal ordering: $(opt_ord)")

tnqe0 = GenSubspace(
    chemical_data,
    M=1,
    mps_maxdim=chi,
    ham_tol=1e-15,
    perm_tol=1e-15,
    thresh="projection",
    init_ord=deepcopy(opt_ord),
    eps=1e-12,
    sweep_num=20,
    sweep_noise=(1e-2, 1e-3, 1e-4),
    dmrg_init=true,
    ovlp_opt=true,
    ovlp_weight=2.0,
    verbose=false
);

op_template = OptimParameters(
    maxiter=1,
    numloop=1,
    thresh="projection",
    eps=1e-12,
    sd_thresh="projection",
    sd_eps=1.0e-12,
    delta=[1e-6, 1e-7],
    noise=[0.0],
    sd_method="triple_geneig",
    sd_dtol=5e-3,
    sd_etol=1e-3
)

# ---------------------------------------------------------------------------------------
# One full TNQE run for a given noise level
# ---------------------------------------------------------------------------------------
function run_tnqe(tnqe0, op_template, dH, dS)

    op1 = deepcopy(op_template)
    tn = deepcopy(tnqe0)

    evec = Float64[tn.E[1]]
    pvec = Int[CountNonZeros(tn.phi_list)]
    cvec = Int[0]

    tot_calls = 0
    t0 = time()

    for k = 1:M_max-1

        op1.delta = [dH, dS]
        op1.noise = [noise_list[k]]
        op1.sd_etol = etol_list[k]

        AddStates!(
            tn;
            M_new=1,
            G_init="last",
            dmrg_init=(k == 1),
            ovlp_opt=true,
            ovlp_weight=2.0,
            verbose=false
        )

        # Permute so new states are at the front:
        perm = circshift(collect(1:tn.mparams.M), 1)
        ShuffleStates!(tn, perm=perm, no_rev=true)

        for l = 1:numsweeps[1]
            tot_calls += TwoSiteBlockSweep!(
                tn,
                op1,
                verbose=false,
                nsite=vcat([2], [0 for i = 2:tn.mparams.M]),
                rotype=rotypes[1],
                jperm=vcat([1], shuffle(2:tn.mparams.M)),
                return_calls=true
            )
        end

        for l = 1:numsweeps[2]

            perm = randperm(tn.mparams.M)
            ShuffleStates!(tn, perm=perm, no_rev=true)
            tot_calls += TwoSiteBlockSweep!(
                tn,
                op1,
                verbose=false,
                nsite=[2 for i = 1:tn.mparams.M],
                rotype=rotypes[2],
                jperm=collect(1:tn.mparams.M),
                return_calls=true
            )
            ShuffleStates!(tn, perm=invperm(perm), no_rev=true)

            perm = randperm(tn.mparams.M)
            ShuffleStates!(tn, perm=perm, no_rev=true)
            tot_calls += TwoSiteBlockSweep!(
                tn,
                op1,
                verbose=false,
                nsite=[2 for i = 1:tn.mparams.M],
                rotype=rotypes[3],
                jperm=collect(1:tn.mparams.M),
                return_calls=true
            )
            ShuffleStates!(tn, perm=invperm(perm), no_rev=true)

        end

        push!(evec, tn.E[1])
        push!(pvec, CountNonZeros(tn.phi_list))
        push!(cvec, tot_calls)
        println("    [$(round(Int, time() - t0)) s] M=$(tn.mparams.M) done, calls = $(tot_calls)"); flush(stdout)

    end

    return evec, pvec, cvec

end

# ---------------------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------------------
# Delta values given on the command line go into the file name, so several jobs
# (e.g. one per delta) can run in parallel without overwriting each other:
tagsfx = get(ENV, "TNQE_TAG", "")          # optional run tag (set by scripts/run_all.sh)
suffix = (length(ARGS) > 0 ? "_" * join(ARGS, "_") : "") * (isempty(tagsfx) ? "" : "_" * tagsfx)
out_path = "../datasets/tnqe_data/$(sysinfo.prefix)_tnqe_delta_sweep$(suffix)_$(Dates.today()).csv"

nfail = 0

open(out_path, "w") do io

    println(io, "# e_fci=$(e_fci) e_nuc=$(e_nuc) h_1norm=$(h_1norm) chi=$(chi) M_max=$(M_max) n_x=$(n_x) delta_ratio=$(delta_ratio)")
    println(io, "delta_S,delta_H,rep,M,nnz,energy_Ha,error_Ha,calls,shots")

    for dS in deltas_S, rep = 1:n_reps

        dH = delta_ratio * dS
        Random.seed!(base_seed + 1000 * rep + round(Int, -log10(dS) * 10))

        println("delta_S = $(dS), delta_H = $(dH), rep $(rep)/$(n_reps)")

        try
            evec, pvec, cvec = run_tnqe(tnqe0, op_template, dH, dS)

            for M = 1:length(evec)
                e_tot = evec[M] + e_nuc
                shots = cvec[M] * (h_1norm^2 / dH^2 + 1 / dS^2)
                println(io, "$(dS),$(dH),$(rep),$(M),$(pvec[M]),$(e_tot),$(e_tot - e_fci),$(cvec[M]),$(shots)")
            end

            flush(io)
            println("  final error = $(evec[end] + e_nuc - e_fci) Ha, nnz = $(pvec[end]), calls = $(cvec[end])")
        catch err
            global nfail += 1
            @warn "run failed for delta_S=$(dS), rep=$(rep): $(err)"
            showerror(stderr, err, catch_backtrace()); println(stderr)
        end

    end

end

println("Wrote $(out_path)  ($(nfail) failed run(s) out of $(length(deltas_S) * n_reps))")
nfail >= length(deltas_S) * n_reps && exit(1)   # every run failed: report failure to the caller
