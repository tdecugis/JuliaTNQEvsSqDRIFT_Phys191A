# Headless version of notebooks/demo_tnqe.ipynb: one TNQE run (+ the DMRG bond-dimension baseline)
# on octahedral H6 / STO-3G, writing exactly the CSV that scripts/plot_tnqe_vs_sqdrift.py and
# scripts/plot_comparisons.py read (same format as scripts/export_tnqe_nnz.jl). No notebook, no
# Plots/PyCall, no globals shared between cells.
#
# What it does (notebook cell -> step):
#   1-2  load chemical data for geometry n_x
#   3    FCI MPS -> mutual information -> simulated-annealing orbital ordering
#   4-5  GenSubspace: M=1 reference state (DMRG, chi=4)
#   6    TNQE loop: for each added state, `numsweeps[1]` single-MPS sweeps + `numsweeps[2]` pairs of
#        multi-MPS sweeps (FSWAP, then Givens); record energy, non-zero parameters, QPU calls per M
#   10   DMRG baseline: same initial state, bond dimension chi+1 ... chi+12
#
# Run from scripts/:
#     julia tnqe_run.jl                                   # defaults = the notebook's settings
#     julia tnqe_run.jl --delta_H 1e-6 --delta_S 1e-7 --tag light_noise --seed 7
#
# Options (all optional):  --n_x 15  --chi 4  --M_max 4  --delta_H 1e-4  --delta_S 1e-5
#   --sweeps1 4  --sweeps2 6  --dmrg_steps 12  --anneal_iters 300000  --seed 1234  --tag ""
#
# Output:  ../datasets/tnqe_data/h6_octahedron_sto3g_tnqe_nnz_<date>[_<tag>].csv   (rewritten after
#          every added state, so an interrupted run still leaves usable data)
#          ../datasets/tnqe_data/h6_octahedron_sto3g_tnqe_sweeps_<date>[_<tag>].csv (energy after every sweep)
# CSV columns: series,index,nnz,energy_Ha,error_Ha,calls,delta_H,delta_S
#   (see export_tnqe_nnz.jl for their meaning)
#
# STATUS: written from the notebook without being executed.

# Import modules (same set as the quick_curve_*.jl scripts):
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
# Command-line options
# ---------------------------------------------------------------------------------------
function getarg(name, default)
    i = findfirst(==("--$(name)"), ARGS)
    i === nothing && return default
    i == length(ARGS) && error("missing value for --$(name)")
    return default isa AbstractString ? ARGS[i+1] : parse(typeof(default), ARGS[i+1])
end

include("systems.jl")
system = getarg("system", "h6")          # "h6" (default) or "h2o": see systems.jl
sysinfo = system_info(system)
n_x = getarg("n_x", sysinfo.n_x)         # geometry index (H6: 15 = 1.2 A radius; H2O: 11 = O-H 1.5 A)
chi = getarg("chi", sysinfo.chi)
M_max = getarg("M_max", 4)
delta_H = getarg("delta_H", 1e-4)        # notebook "heavy QPU noise": [1e-4, 1e-5]
delta_S = getarg("delta_S", 1e-5)
sweeps1 = getarg("sweeps1", 4)           # single-MPS sweeps per added state
sweeps2 = getarg("sweeps2", 6)           # (FSWAP + Givens) multi-MPS sweep pairs per added state
dmrg_steps = getarg("dmrg_steps", 12)
anneal_iters = getarg("anneal_iters", 300000)
seed = getarg("seed", 1234)
tag = getarg("tag", "")

etol_list = [2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5]
noise_list = [1e-10, 1e-10, 1e-10, 1e-10, 1e-12, 1e-12]    # DMRG "noise" term (cost_estimates settings)
M_max - 1 <= length(etol_list) || error("M_max too large for etol_list/noise_list")
rotypes = ["fswap", "fswap", "givens"]

Random.seed!(seed)

suffix = (isempty(tag) ? "" : "_$(tag)") * ""
nnz_path = "../datasets/tnqe_data/$(sysinfo.prefix)_tnqe_nnz_$(Dates.today())$(suffix).csv"
sweep_path = "../datasets/tnqe_data/$(sysinfo.prefix)_tnqe_sweeps_$(Dates.today())$(suffix).csv"

# ---------------------------------------------------------------------------------------
# Cells 1-2: chemical data
# ---------------------------------------------------------------------------------------
md_fname = sysinfo.data
chemical_data_list = ReadIn("../datasets/pyscf_data/" * md_fname)

conf = ConfParse("../configs/pyscf_configs/" * sysinfo.ini)
parse_conf!(conf)
bond_lengths = parse.(Float64, retrieve(conf, "GEOMETRIES", "xyz_files")) .* sysinfo.bond_factor  # H6: bond sep = sqrt(2)*radius

chemical_data = chemical_data_list[n_x]
println("system = $(system), n_x = $(n_x): bond length = $(bond_lengths[n_x]) Angstrom, $(chemical_data.N_spt) orbitals, $(chemical_data.N_el) electrons")
PrintChemData(chemical_data)

e_fci, e_nuc = chemical_data.e_fci, chemical_data.e_nuc
shift = e_nuc - e_fci                                      # (electronic energy) + shift = energy error
h_1norm = norm(chemical_data.h1e, 1) + norm(chemical_data.h2e, 1)

# ---------------------------------------------------------------------------------------
# Cell 3: orbital ordering from the mutual information of the FCI state
# ---------------------------------------------------------------------------------------
fci_array = FCIArray(chemical_data)
fci_mps = MPS(fci_array, siteinds("Electron", chemical_data.N_spt), cutoff=1e-16, maxdim=2^16);
S1, S2, Ipq = MutualInformation(fci_mps, collect(1:chemical_data.N_spt), chemical_data)

gp = GeomParameters(maxiter=anneal_iters, eta=-2, shrp=2.0, a_alpha=0.8)
opt_ord = InfDistAnnealing(Ipq, 1, gp, verbose=false)[1]
println("Quasi-optimal ordering: $(opt_ord)")

# ---------------------------------------------------------------------------------------
# Cells 4-5: optimisation parameters and the initial M=1 state
# ---------------------------------------------------------------------------------------
op1 = OptimParameters(
    maxiter=1,
    numloop=1,
    thresh="projection",
    eps=1e-12,
    sd_thresh="projection",
    sd_eps=1.0e-12,
    delta=[delta_H, delta_S],   # QPU noise (Gaussian std on H and S matrix elements)
    noise=[0.0],                # DMRG "noise" term
    sd_method="triple_geneig",
    sd_dtol=5e-3,
    sd_etol=1e-3
)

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
    verbose=true
);

# ---------------------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------------------
csv_header() = "# e_fci=$(e_fci) e_nuc=$(e_nuc) N_spt=$(chemical_data.N_spt) N_el=$(chemical_data.N_el) h_1norm=$(h_1norm)\n" *
               "series,index,nnz,energy_Ha,error_Ha,calls,delta_H,delta_S\n"

function write_nnz_csv(tn_e, tn_p, tn_c, dm_e, dm_p)
    open(nnz_path, "w") do io
        print(io, csv_header())
        for k = 1:length(tn_e)
            calls = k == 1 ? 0 : tn_c[k-1]
            println(io, "tnqe_givens,$(k),$(tn_p[k]),$(tn_e[k] + e_nuc),$(tn_e[k] + shift),$(calls),$(delta_H),$(delta_S)")
        end
        for k = 1:length(dm_e)
            println(io, "dmrg,$(k),$(dm_p[k]),$(dm_e[k] + e_nuc),$(dm_e[k] + shift),NaN,NaN,NaN")
        end
    end
end

# ---------------------------------------------------------------------------------------
# Cell 6: the TNQE loop
# ---------------------------------------------------------------------------------------
tnqe3_evec_full = Float64[]     # energy after every sweep
tnqe3_evec = Float64[]          # energy after each M
tnqe3_pvec = Int[]              # non-zero parameters after each M
tnqe3_cvec = Int[]              # cumulative QPU calls after each M (entry k <-> M = k+1)

tnqe3 = deepcopy(tnqe0)

push!(tnqe3_evec, tnqe3.E[1])
push!(tnqe3_evec_full, tnqe3.E[1])
push!(tnqe3_pvec, CountNonZeros(tnqe3.phi_list))

write_nnz_csv(tnqe3_evec, tnqe3_pvec, tnqe3_cvec, Float64[], Int[])

tot_calls = 0
t_start = time()

for k = 1:M_max-1

    op1.delta = [delta_H, delta_S]
    op1.noise = [noise_list[k]]
    op1.sd_etol = etol_list[k]

    AddStates!(
        tnqe3;
        M_new=1,
        G_init="last",
        dmrg_init=(k == 1),
        ovlp_opt=true,
        ovlp_weight=2.0,
        verbose=false
    )

    # Permute so new states are at the front:
    perm = circshift(collect(1:tnqe3.mparams.M), 1)
    ShuffleStates!(tnqe3, perm=perm, no_rev=true)

    println("\n$(tnqe3.mparams.M) states:\n")

    for l = 1:sweeps1

        global tot_calls += TwoSiteBlockSweep!(
            tnqe3,
            op1,
            verbose=false,
            nsite=vcat([2], [0 for i = 2:tnqe3.mparams.M]),
            rotype=rotypes[1],
            jperm=vcat([1], shuffle(2:tnqe3.mparams.M)),
            return_calls=true
        )

        push!(tnqe3_evec_full, tnqe3.E[1])
        println("  [$(round(Int, time() - t_start)) s] M=$(tnqe3.mparams.M) sweep #$(length(tnqe3_evec_full) - 1): error = $(round(tnqe3_evec_full[end] + shift, sigdigits=4)) Ha, QPU calls = $(tot_calls)"); flush(stdout)

    end

    for l = 1:sweeps2

        perm = randperm(tnqe3.mparams.M)
        ShuffleStates!(tnqe3, perm=perm, no_rev=true)

        global tot_calls += TwoSiteBlockSweep!(
            tnqe3,
            op1,
            verbose=false,
            nsite=[2 for i = 1:tnqe3.mparams.M],
            rotype=rotypes[2],
            jperm=collect(1:tnqe3.mparams.M),
            return_calls=true
        )

        push!(tnqe3_evec_full, tnqe3.E[1])
        println("  [$(round(Int, time() - t_start)) s] M=$(tnqe3.mparams.M) sweep #$(length(tnqe3_evec_full) - 1): error = $(round(tnqe3_evec_full[end] + shift, sigdigits=4)) Ha, QPU calls = $(tot_calls)"); flush(stdout)
        ShuffleStates!(tnqe3, perm=invperm(perm), no_rev=true)

        perm = randperm(tnqe3.mparams.M)
        ShuffleStates!(tnqe3, perm=perm, no_rev=true)

        global tot_calls += TwoSiteBlockSweep!(
            tnqe3,
            op1,
            verbose=false,
            nsite=[2 for i = 1:tnqe3.mparams.M],
            rotype=rotypes[3],
            jperm=collect(1:tnqe3.mparams.M),
            return_calls=true
        )

        push!(tnqe3_evec_full, tnqe3.E[1])
        println("  [$(round(Int, time() - t_start)) s] M=$(tnqe3.mparams.M) sweep #$(length(tnqe3_evec_full) - 1): error = $(round(tnqe3_evec_full[end] + shift, sigdigits=4)) Ha, QPU calls = $(tot_calls)"); flush(stdout)
        ShuffleStates!(tnqe3, perm=invperm(perm), no_rev=true)

    end

    push!(tnqe3_evec, tnqe3.E[1])
    push!(tnqe3_pvec, CountNonZeros(tnqe3.phi_list))
    push!(tnqe3_cvec, tot_calls)

    println("M = $(tnqe3.mparams.M): error = $(tnqe3_evec[end] + shift) Ha, nnz = $(tnqe3_pvec[end]), total QPU calls = $(tot_calls)")
    write_nnz_csv(tnqe3_evec, tnqe3_pvec, tnqe3_cvec, Float64[], Int[])   # checkpoint

end

open(sweep_path, "w") do io
    println(io, "sweep,energy_Ha,error_Ha")
    for (s, e) in enumerate(tnqe3_evec_full)
        println(io, "$(s - 1),$(e + e_nuc),$(e + shift)")
    end
end

# ---------------------------------------------------------------------------------------
# Cell 10: DMRG baseline (same starting MPS, growing bond dimension)
# ---------------------------------------------------------------------------------------
dmrg3_evec = Float64[]
dmrg3_pvec = Int[]

dmrg3 = deepcopy(tnqe0)

push!(dmrg3_evec, dmrg3.E[1])
push!(dmrg3_pvec, CountNonZeros(dmrg3.phi_list))

try
    for k = 1:dmrg_steps

        dmrg3.mparams.mps_maxdim = chi + k

        dflt_sweeps = Sweeps(
            20,
            maxdim=dmrg3.mparams.mps_maxdim,
            noise=(1e-3, 1e-4, 1e-6, 1e-8, 1e-10)
        )

        e_dmrg, phi_dmrg = dmrg(dmrg3.H_mpo, dmrg3.phi_list[1], dflt_sweeps, outputlevel=0)

        dmrg3.phi_list[1] = phi_dmrg

        push!(dmrg3_evec, e_dmrg)
        push!(dmrg3_pvec, CountNonZeros(dmrg3.phi_list))

    end
catch err
    @warn "DMRG baseline stopped early: $(err)"
end

write_nnz_csv(tnqe3_evec, tnqe3_pvec, tnqe3_cvec, dmrg3_evec, dmrg3_pvec)

println("\nDone.")
println("  TNQE  errors  (M=1..$(length(tnqe3_evec))): ", round.(tnqe3_evec .+ shift, sigdigits=3))
println("  TNQE  nnz                      : ", tnqe3_pvec)
println("  TNQE  QPU calls                : ", tnqe3_cvec)
println("  DMRG  errors (chi=$(chi)..$(chi + length(dmrg3_evec) - 1)): ", round.(dmrg3_evec .+ shift, sigdigits=3))
println("Wrote $(nnz_path)\nWrote $(sweep_path)")
