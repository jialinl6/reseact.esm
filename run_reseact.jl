#!/usr/bin/env julia
# ===========================================================================
# run_reseact.jl -- run the full ReSEACT model with the NATIVE in-place runner.
# ===========================================================================
# THE DEFAULT RUN IS A ONE-WEEK CONUS SIMULATION: 13x7x72 cells (lon -125..-65,
# lat 26..50; 6,552 cells, 85,176 states) over 168 h of GEOS-FP meteorology,
# macro-stepped at 300 s. Measured on this machine at `julia -t 8`: 683 s build
# + 15,227 s solve (4.2 h wall, ~40x realtime). Override any of it through the
# environment (below) -- nothing about the driver is CONUS-specific.
#
# It builds the operator-split model as two in-place `f!(du,u,p,t)` closures and
# drives a Lie-Trotter operator split entirely on the CPU:
#
#   transport (non-stiff, stencil terms)    -> SSPRK43        (explicit)
#   chemistry (stiff, cell-local pointwise) -> Rosenbrock23   (implicit, with a
#                                              block-diagonal Jacobian: one
#                                              NS x NS block per cell)
#
# The two halves share ONE state vector and ONE set of live GEOS-FP forcing
# buffers, so f_full(u) = f_transport(u) + f_chemistry(u) exactly. This is the
# REFERENCE runner: `run_reseact_reactant.jl` is validated against it.
#
# The Lie-Trotter coupling is done by the REAL SciML operator-splitting solver,
# OrdinaryDiffEqOperatorSplitting.LieTrotterGodunov, via the thin
# `lie_trotter_solve` driver in tools/reactant_handoff/op_split.jl. That package
# USED to be unusable here: it wraps each sub-operator in a plain ODEProblem,
# whose init() densified our BlockDiagonal jac_prototype into an N x N dense
# matrix (O(N^3) LU, the exact cost the split exists to avoid). The root cause
# was a single missing `similar(::BlockDiagonal, ::Type)` method; blockdiag_similar.jl
# supplies it. See SPLIT_SOLVER.md and op_split.jl for the full story.
#
# Two things a week-long run needs that a validation window does not, and that
# are therefore built in rather than optional:
#
#   * BISECTION ON FAILURE. The pre-dawn NO minimum (first hit at sim-hour 11.33)
#     makes Rosenbrock23's TRIAL sub-steps go negative and convergence collapse.
#     `clamp_nonneg` is INERT against it -- it inspects only ACCEPTED states, and
#     those never go negative. `lie_trotter_solve_bisect` retries the failed macro
#     step over two halves instead, which clears it in 2 bisections and costs LESS
#     chemistry work than the failed 300 s attempt. The durable fix is upstream
#     (the splitting package silently drops callbacks, so `PositiveDomain` cannot
#     fire) -- see HELPERS.md §3.
#   * STREAMING OUTPUT. Full spatiotemporal output goes through EarthSciAST's
#     sink protocol (`derive_output_meta` -> `build_zarr_sink` ->
#     sink_open!/write!/flush!/close!), the same surface `simulate` drives via
#     `sinks=`, flushed every FLUSH_EVERY records. Over a multi-day run the
#     difference between "flushed at the end" and "flushed as you go" is the
#     difference between a crash at hour 40 costing an hour and costing the run.
#     The sink is state-only in its current wave, so the store holds SuperFast
#     species + Transport3D.m; j-rates are observeds and do not appear.
#
# The console table is a domain-reduced digest of the same records -- solar
# geometry, O3 min/mean/max, OH (the radical that makes the day/night contrast
# unambiguous), NO2, and the continuity regression check -- for reading progress
# at a glance.
#
# THREADS. Run this under `julia -t 8` (or however many cores you have). The
# threaded codegen tier is what took the CONUS week run from ~1:1 realtime to
# ~40x; it activates only when EarthSciAST's Polyester extension is loadable, so
# the driver reports below whether it is actually on rather than letting a
# 10x-slow run look normal.
#
# Env:
#   RESEACT_CELL_CHEM  off (shared), absolute or combined (independent cells)
#   RESEACT_SHARE_PPM  1 shares PPM faces and edges, 0 keeps the original expressions
#                      (default 1 with independent cells, 0 otherwise)
#   RESEACT_MODEL      .esm to run                    (default: repo-root reseact.esm)
#   RESEACT_CHEM       name of the chemistry system in the document (default "SuperFast"); the digest
#                      columns are its O3, OH and NO2
#   RESEACT_LABEL      tag for the RESULT line        (default "reseact")
#   RESEACT_LON0/LAT0  native GEOS-FP 4x5 slice origin (default 11/29 = CONUS;
#                      14 with NLON=7 is the old central-US box)
#   RESEACT_NLON/NLAT/NLEV  grid dims                 (default 13/7/72 = CONUS.
#                      Native 4x5 bounds: NLON <= 57, NLAT <= 17, NLEV <= 72.)
#   RESEACT_EPOCH      the epoch, yyyy-mm-dd (default 2016-01-01): model time t is seconds
#                      since that day's 00:00Z. One setting for the GEOS-FP day files, the NEI
#                      month and the model's clock (sun angle, deposition season, emission
#                      calendar) -- see EPOCH_DATE in split_common.jl. A run stays inside
#                      the epoch's month.
#   RESEACT_T0         start, s since the epoch (default 5400 = 01:30Z on the epoch day).
#   RESEACT_SOLVE_SECS window length, s               (default 604800 = 7 days)
#   RESEACT_MACRO_DT   Lie-Trotter interval, s        (default 300)
#   RESEACT_MIN_MACRO_DT  bisection floor, s          (default 9 = five halvings)
#   RESEACT_JAC        "sym" (default), "ad" or "fd"  chemistry block Jacobian: EarthSciASTDiff's
#                      symbolic band program, ForwardDiff, or finite difference
#   RESEACT_JAC_CHECK  1: check the sym Jacobian against ForwardDiff's at T0 and stop
#                      on a mismatch (default 0; compiles the ForwardDiff Jacobian)
#   RESEACT_FORCING_TIME  "midstep" (default) or "stage": when the chemistry
#                      evaluates its time-dependent inputs -- once at the macro step's
#                      midpoint, as GEOS-Chem over its chemistry step, or at each stage
#                      time, the exact reference (see where `fc` is built)
#   RESEACT_TRANSPORT_FORCING_TIME  "midstep" (default) or "stage": the same choice for
#                      the transport's time-dependent inputs (see `f_trans_run!`)
#   RESEACT_CACHE_DIR  setup cache directory          (default: none = off). Keeps the
#                      prepared model and the band program's static parts between runs,
#                      keyed on the model, the metaparameters, this repo's HEAD and the
#                      EarthSciAST/Splitter/Diff sources (see setup_cache.jl)
#   RESEACT_NEI_SECTOR EPA's surface sum that is read (default: mrggrid_withbeis_withrwc, with EPA's
#                      biogenic sector and wood combustion; mrggrid_nobeis_norwc is the sum without both)
#   RESEACT_ZARR       gridded output store           (default: none)
#   RESEACT_SEED_NC    start the states a netCDF seed file names from it (tools/seed_state.jl)
#   RESEACT_START_ZARR start from the record at T0 of this store, written by an earlier
#                      run with RESEACT_ZARR          (default: none = the default initial state)
#   RESEACT_CELL_CHECKPOINT=1 also write final cell step proposals next to the store,
#                      and require them when resuming from its final record.
#   RESEACT_OUT_EVERY  write one record every N macro steps  (default 12 = hourly)
#   RESEACT_FLUSH_EVERY  commit the sink every N written records (default 12)
#   RESEACT_CSV        also write the digest as CSV   (default: none)
#   RESEACT_STATEDUMP  raw state written iff the solve fails  (default: none)
#   RESEACT_RUN_ENV    Julia env to activate          (default: <repo>/run-model-jl)
#
# Helper code it pulls in (see HELPERS.md for the migration plan):
#   prototypes/reseact_3d_chem/split_common.jl     prepare_split_docs, build_split_run,
#                                                  reseact_forcing, native_slice,
#                                                  validate_reseact, hydrostatic_dp
#   prototypes/reseact_3d_chem/setup_cache.jl      setup_cache (RESEACT_CACHE_DIR)
#   prototypes/reseact_3d_chem/blockdiag_local.jl  BlockDiagonal (from EarthSciMLBase)
#   prototypes/reseact_3d_chem/block_jac.jl        cellmajor_perm/rhs, block_{fd,ad,sym}_jac
#   tools/rx_band_program.jl                       band_program (the default RESEACT_JAC=sym)
#   tools/reactant_handoff/op_split.jl             lie_trotter_solve{,_bisect}
#   tools/grid_resize.jl                           slice_hybrid_coefs (NLEV < 72)
# ===========================================================================
import Pkg
const REPO = @__DIR__
Pkg.activate(get(ENV, "RESEACT_RUN_ENV", joinpath(REPO, "run-model-jl")); io = devnull)
# The kernel-class merge stays ON. It used to be forced off here, inheriting a
# default measured on a 7x7x7 box where the merged codegen tier's first-call
# compile swamped a ~25 s interpreted solve -- a real result, for a grid small
# enough that the unmerged IR was affordable in the first place. At CONUS that
# trade reverses: the unmerged per-cell IR is the thing that does not fit, and
# paying a fixed compile to keep the kernel count grid-independent is the whole
# point of the merge. ESS_KERNEL_CLASS_MERGE_DISABLE=1 forces the old behaviour.
using SciMLBase, DiffEqCallbacks
import OrdinaryDiffEqRosenbrock, OrdinaryDiffEqSSPRK, OrdinaryDiffEqSDIRK
import LinearSolve
using LinearAlgebra, Printf, Statistics
# EarthSciIO keeps its compressors as WEAKDEPS so a base install stays light; the
# Zarr sink's default :diagnostic profile is Blosc-zstd, and loading Blosc is what
# activates EarthSciIOBloscExt to supply the encode. Without it sink_flush! throws.
using Blosc
# Polyester activates EarthSciASTPolyesterExt, the THREADED codegen tier (on
# EarthSciAST before 2026-10-03; later versions always carry the tier). It is a
# weakdep, so `using` it is the whole activation -- and it is worth ~10x on a long
# run, which is too large a difference to leave to whether the caller remembered.
# Loaded before the build, because the tier has to be live when the kernels are
# generated, not merely by the time they are called. If it is not installed in the
# active environment this stays false and the banner below says so out loud.
const POLYESTER_OK = try; @eval using Polyester; true; catch; false; end

const CHEMDIR = joinpath(REPO, "prototypes", "reseact_3d_chem")
const RXDIR   = joinpath(REPO, "tools", "reactant_handoff")
include(joinpath(CHEMDIR, "split_common.jl"))
include(joinpath(CHEMDIR, "blockdiag_local.jl")); using .BlockDiag
include(joinpath(CHEMDIR, "block_jac.jl"))
include(joinpath(CHEMDIR, "sparse_block.jl"))     # BlockSparse: RESEACT_CHEM_LU=sparse
include(joinpath(RXDIR, "op_split.jl"))
include(joinpath(REPO, "tools", "grid_resize.jl")); using .GridResize
include(joinpath(REPO, "tools", "start_state.jl"))
include(joinpath(REPO, "tools", "seed_state.jl"))
say(s) = (println(s); flush(stdout))

const MODEL      = get(ENV, "RESEACT_MODEL", joinpath(REPO, "reseact.esm"))
# Optional independent-cell chemistry. Keep the shared solver's defaults intact.
const CELL_CHEM = get(ENV, "RESEACT_CELL_CHEM", "off")
CELL_CHEM in ("off", "absolute", "combined") ||
    error("RESEACT_CELL_CHEM must be off, absolute or combined")
const CELL_ENABLED = CELL_CHEM != "off"
const SHARE_PPM = let option = get(ENV,"RESEACT_SHARE_PPM",CELL_ENABLED ? "1" : "0")
    option in ("0","1") || error("RESEACT_SHARE_PPM must be 0 or 1")
    option == "1"
end
# RESEACT_CHEM_LU: how a cell's chemistry matrix is stored and factorised. dense (default, as before) = a full
# NS x NS matrix per cell with a dense pivoted LU. sparse = one shared pattern for every cell (sparse_block.jl): the
# symbolic Jacobian's entries, the diagonal and the fill of an LU without pivoting, in a fill-reducing species order,
# with a precomputed elimination program, as KPP does in GEOS-Chem. Used by the shared solver (BlockSparse against
# BlockDiagonal) and by the independent cells (RESEACT_CELL_CHEM; tools/cell_chemistry/cell_matrix.jl). For a large
# mechanism (GEOS-Chem fullchem: 272 x 272, 4 % nonzero). Needs RESEACT_JAC=sym (the default). The numbers agree with
# dense to round-off per solve, not bit for bit (other pivots, other order).
const CHEM_LU = lowercase(get(ENV, "RESEACT_CHEM_LU", "dense"))
CHEM_LU in ("dense", "sparse") || error("RESEACT_CHEM_LU must be dense or sparse, got $CHEM_LU")
const LABEL      = get(ENV, "RESEACT_LABEL", "reseact")
# One week of GEOS-FP, starting 01:30Z on the epoch day (RESEACT_EPOCH, default
# 2016-01-01). T0=5400 is not arbitrary:
# it is the first A3 record centre, so the very first macro step already has both
# bracketing records of every cadence. `reseact_forcing(...; ndays)` hands the
# providers a `t -> url` resolver and EarthSciIO locates each record inside its
# OWN day's file, so the span is bounded only by how much data is fetched --
# `forcing_days_for` sizes that from the window. A window that crosses a MONTH
# boundary throws by design (NEI is a frozen monthly inventory), which is why the
# week starts on the 1st.
const T0         = parse(Float64, get(ENV, "RESEACT_T0", "5400"))
const SOLVE_SECS = parse(Float64, get(ENV, "RESEACT_SOLVE_SECS", "604800"))
const MACRO_DT   = parse(Float64, get(ENV, "RESEACT_MACRO_DT", "300"))
const CSV        = get(ENV, "RESEACT_CSV", "")
const ZARR       = get(ENV, "RESEACT_ZARR", "")
const OUT_EVERY  = parse(Int, get(ENV, "RESEACT_OUT_EVERY", "12"))     # hourly at macro_dt=300
const FLUSH_EVERY = parse(Int, get(ENV, "RESEACT_FLUSH_EVERY", "12"))  # sink writes per flush
const STATEDUMP  = get(ENV, "RESEACT_STATEDUMP", "")   # raw state written iff the solve fails
# Floor on the bisection retry: five halvings from 300 s. A run needing chemistry
# steps shorter than this has a different problem, and should fail loudly.
const MIN_MACRO_DT = parse(Float64, get(ENV, "RESEACT_MIN_MACRO_DT", "9.0"))
# The chemistry block Jacobian, checked here so a bad value fails before the build.
# The default is exact: the species here span thirty orders (NO titrates to ~1e-26
# through the night, OH lives at 1e-13) and no finite difference step is
# defensible across that range -- see block_jac.jl. RESEACT_JAC=fd forces the old
# finite-difference block Jacobian for an A/B.
# "sym" (the default since 2026-11-12, as in the compiled runner and the adjoint
# driver) evaluates EarthSciASTDiff's symbolic Jacobian of the chemistry part
# (`block_sym_jac`). "ad", the ForwardDiff Jacobian and the default before it,
# stays as the A/B. Measured on the cluster, CONUS, 1 day, each sym run against an
# ad run of the same settings: every digest bit-identical, RESEACT_JAC_CHECK worst
# difference 0; time loop 4x5 8 threads 110.2 -> 82.9 s, 4x5 32 threads 83.9 ->
# 56.3 s, 2x2.5 8 threads 437.3 -> 317.2 s, 2x2.5 32 threads 286.8 -> 209.3 s
# (-25 to -33 %); the first macro step 23-37 s shorter (no Dual compile), against
# 52-78 s to build the band program. The whole run is about even for 1 day at 4x5
# on 8 threads, and shorter for longer runs, more threads or finer grids (2x2.5
# on 8 threads 1,211 -> 1,035 s).
const JACMODE = get(ENV, "RESEACT_JAC", "sym")
JACMODE in ("ad", "fd", "sym") || error("RESEACT_JAC must be ad, fd or sym, got $JACMODE")
const JAC_CHECK = get(ENV, "RESEACT_JAC_CHECK", "0") == "1"
_env(k, d) = parse(Int, get(ENV, "RESEACT_$k", string(d)))
_envi(k)   = haskey(ENV, "RESEACT_$k") ? parse(Int, ENV["RESEACT_$k"]) : nothing
# One origin -> metaparameters + the degree-space parameters + the index base
# hydrostatic_dp and continuity_drift read. See `native_slice`: the .esm cannot
# tie the two currencies together, so nothing else may spell them out.
# RESEACT_RES picks the GEOS-FP grid row (GEOSFP_GRIDS in split_common.jl:
# 4x5, 2x2.5, 0.25x0.3125, 0.25x0.3125_CH). The row carries the URL, the cell
# spacings, the native extent the halo bounds are checked against AND the CONUS
# index box, so LON0/LAT0/NLON/NLAT only need setting to depart from that box --
# hence `nothing` rather than the old 4x5 literals, which would have meant a
# different domain at every other resolution.
const RES   = get(ENV, "RESEACT_RES", "4x5")
const SLICE = native_slice(res = RES, lon0 = _envi("LON0"), lat0 = _envi("LAT0"),
                           nlon = _envi("NLON"), nlat = _envi("NLAT"),
                           nlev = _env("NLEV", 72))
const GRID_MP  = SLICE.metaparameters
const NLEV_EFF = GRID_MP["NLEV"]
const T_END = T0 + SOLVE_SECS
const RTOL, ATOL, ATOL_T = 1e-4, 1e-9, 1e-6
# RESEACT_RTOL_CHEM: relative tolerance of the chemistry half only (default = RTOL,
# so nothing changes when it is unset). GEOS-Chem's own chemistry runs at 1e-2
# (fullchem_mod.F90: RTOL = 1e-2 * KppTolScale). The transport half keeps RTOL.
const RTOL_CHEM = parse(Float64, get(ENV, "RESEACT_RTOL_CHEM", CELL_ENABLED ? "1e-2" : string(RTOL)))
# RESEACT_RTOL_TRANS: relative tolerance of the transport half (default = RTOL = 1e-4, so nothing changes when
# it is unset). The transport's adaptive solver takes more than one step per 300 s macro step, and rejects
# steps, where a whole 300 s step misses this tolerance (0.5 x 0.625 in July: 1.5 steps and 0.4 rejections per
# macro step, four right-hand-side calls each). The MTK paper version steps its transport once per macro step
# with no error control at all.
const RTOL_TRANS = parse(Float64, get(ENV, "RESEACT_RTOL_TRANS", string(RTOL)))
# RESEACT_ATOL_CHEM: absolute tolerance of the chemistry half, in the species' own unit (ppb). Default = ATOL
# (1e-9), so nothing changes when it is unset. The MTK paper version passes no absolute tolerance to its
# chemistry solver, which then takes the solver library's default, 1e-6; GEOS-Chem's is 1e-2 molec/cm3, which
# is far below either, so there the relative tolerance decides everywhere.
const ATOL_CHEM = parse(Float64, get(ENV, "RESEACT_ATOL_CHEM", CELL_ENABLED ? "1e-6" : string(ATOL)))
# GENERIC LU, not LUFactorization: on the BlockDiagonal W, LUFactorization calls
# the non-mutating lu(W), which copies every cell's block into a fresh result one
# block at a time; GenericLUFactorization reaches EarthSciMLBase's fused
# generic_lufact!, which factors the blocks in place, threaded. Same step counts,
# digest equal to round-off, 16% off the CONUS time loop.
const LU = LinearSolve.GenericLUFactorization()
# RESEACT_W_BUILD: how the chemistry method builds its matrix W = J - I/(g dt) from the Jacobian, once per attempt.
# generic (default, as before) = the solver library's own routine: a plain copy of J into W (194 MB at 143,820
# cells) and then the diagonal, both on one thread. threaded = the same two things in one pass over the cells'
# blocks on Polyester's worker pool. Same arithmetic per entry, so the same numbers.
const W_BUILD = lowercase(get(ENV, "RESEACT_W_BUILD", "generic"))
W_BUILD in ("generic", "threaded") || error("RESEACT_W_BUILD must be generic or threaded, got $W_BUILD")
const _W_DEFER = Ref(false)    # true only inside a fused chemistry attempt (RESEACT_CHEM_STEP=fused), which builds W itself
if W_BUILD == "threaded"
    POLYESTER_OK || error("RESEACT_W_BUILD=threaded needs Polyester")
    @eval function OrdinaryDiffEqRosenbrock.OrdinaryDiffEqDifferentiation.jacobian2W!(
            W::BlockDiagonal{T, Array{T, 3}}, mass_matrix::UniformScaling, dtgamma::Number,
            J::BlockDiagonal{T, Array{T, 3}})::Nothing where {T}
        _W_DEFER[] && return nothing
        Wd = W.data; Jd = J.data
        size(Wd) == size(Jd) || throw(DimensionMismatch("jacobian2W!: W and J differ in size"))
        n = W.n; nn = n * n
        λ = -mass_matrix.λ; invdtgamma = inv(dtgamma)       # as the library: W[i, i] = muladd(λ, 1/(g dt), J[i, i])
        Polyester.@batch for b in 1:size(Wd, 3)
            off = (b - 1) * nn
            @inbounds @simd for k in (off + 1):(off + nn)
                Wd[k] = Jd[k]
            end
            @inbounds for i in 1:n
                Wd[i, i, b] = muladd(λ, invdtgamma, Jd[i, i, b])
            end
        end
        return nothing
    end
end

# RESEACT_CHEM_STEP: who does the vector arithmetic of one Rosenbrock23 attempt (the stage states, the right-hand
# sides of the three linear solves, the error estimate and its scaling). library (default, as before) = the solver
# library's routine: about a dozen passes over the whole state, each on one thread (at 143,820 cells that is the
# larger part of the solver's own work). threaded = the same routine (OrdinaryDiffEqRosenbrock 1.31.1,
# `perform_step!` for Rosenbrock23 with the identity mass matrix, copied statement by statement) with those passes
# on Polyester's worker pool, neighbouring passes merged into one loop. Every entry is computed by the same scalar
# expression under the library's own `@muladd`; the Jacobian, W, the three linear solves, the error norm and the
# step-size control around the attempt are the library's calls as before. Same arithmetic per entry, so the same
# numbers. The linear solver's solution vector is the cache's `tmp` (the library builds it so), which the passes
# below read and overwrite entry by entry exactly as the library's statements do in sequence.
# fused = threaded, and in addition the linear algebra of the attempt goes cell by cell inside the same passes:
# pass A builds a cell's W from its Jacobian block, factorises it, does the first solve and the first stage; pass B
# the second solve with its right-hand side and the second stage; pass C the third solve with its right-hand side
# and the error estimate. A cell's 13 x 13 block is then read and written once per pass while it is in the
# thread's cache, instead of in separate sweeps over all blocks (W build, factorisation, each solve). The factors
# and pivots are written where the library keeps them (W itself and the linear solver's pivot array), by the same
# routines it calls per block (LinearSolve.generic_lufact!, BlockDiag.ldiv_factors!); the per-entry expressions
# are those of `threaded`. Same arithmetic per entry, so the same numbers. Needs RESEACT_W_BUILD=threaded. An
# attempt this copy does not cover (the first one, before the library has set its factorisation up; a zero
# pivot) is done by the library's routine. The weights the library computes for iterative linear solvers
# (`cache.weight`) are not computed: the direct solve does not read them.
const CHEM_STEP = lowercase(get(ENV, "RESEACT_CHEM_STEP", "library"))
(CHEM_LU == "dense" || JACMODE == "sym") || error("RESEACT_CHEM_LU=sparse needs RESEACT_JAC=sym")
(CHEM_LU == "dense" || CHEM_STEP != "fused") || error("RESEACT_CHEM_STEP=fused factorises dense blocks itself; it does not take RESEACT_CHEM_LU=sparse")
CHEM_STEP in ("library", "threaded", "fused") || error("RESEACT_CHEM_STEP must be library, threaded or fused, got $CHEM_STEP")
if CHEM_STEP == "threaded"
    POLYESTER_OK || error("RESEACT_CHEM_STEP=threaded needs Polyester")
    pkgversion(OrdinaryDiffEqRosenbrock) == v"1.31.1" ||
        error("RESEACT_CHEM_STEP=threaded copies the Rosenbrock23 step of OrdinaryDiffEqRosenbrock 1.31.1; this is " *
              "$(pkgversion(OrdinaryDiffEqRosenbrock)): compare the library's routine with the copy before using it")
    # slabs of the state per pass: a few per thread, so a slab is long enough to vectorise and short enough to balance
    @eval const _TS_NB = 4 * Threads.nthreads()
    @eval OrdinaryDiffEqRosenbrock.@muladd function _ts_weight!(weight, uprev, abstol, reltol, inorm, t)
        N = length(weight); nb = min(N, _TS_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi     # the library: calculate_residuals!(weight, fill!(weight, 1), uprev, uprev, ...)
                weight[i] = OrdinaryDiffEqRosenbrock.calculate_residuals(1.0, uprev[i], uprev[i], abstol, reltol, inorm, t)
            end
        end
        return nothing
    end
    @eval OrdinaryDiffEqRosenbrock.@muladd function _ts_stage1!(k₁, u, uprev, x, neginvdtγ, dto2)
        N = length(u); nb = min(N, _TS_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi
                k₁[i] = x[i] * neginvdtγ             # @.. veck₁ = vecu * neginvdtγ
                u[i] = uprev[i] + dto2 * k₁[i]       # @.. u = uprev + dto2 * k₁
            end
        end
        return nothing
    end
    @eval OrdinaryDiffEqRosenbrock.@muladd function _ts_rhs2!(linsolve_tmp, tmp, f₁, k₁)
        N = length(tmp); nb = min(N, _TS_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi
                tmp[i] = k₁[i]                       # copyto!(tmp, k₁)
                linsolve_tmp[i] = f₁[i] - tmp[i]     # @.. linsolve_tmp = f₁ - tmp
            end
        end
        return nothing
    end
    @eval OrdinaryDiffEqRosenbrock.@muladd function _ts_stage2!(k₂, u, uprev, x, k₁, neginvdtγ, dt)
        N = length(u); nb = min(N, _TS_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi
                k₂[i] = x[i] * neginvdtγ + k₁[i]     # @.. veck₂ = vecu * neginvdtγ + veck₁
                u[i] = uprev[i] + dt * k₂[i]         # @.. u = uprev + dt * k₂
            end
        end
        return nothing
    end
    @eval OrdinaryDiffEqRosenbrock.@muladd function _ts_rhs3!(linsolve_tmp, fsallast, k₂, f₁, k₁, fsalfirst, dT, c₃₂, dt)
        N = length(linsolve_tmp); nb = min(N, _TS_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi
                linsolve_tmp[i] = fsallast[i] - c₃₂ * (k₂[i] - f₁[i]) - 2(k₁[i] - fsalfirst[i]) + dt * dT[i]
            end
        end
        return nothing
    end
    @eval OrdinaryDiffEqRosenbrock.@muladd function _ts_error!(atmp, tmp, k₃, x, k₁, k₂, uprev, u, neginvdtγ, dto6, abstol, reltol, inorm, t)
        N = length(atmp); nb = min(N, _TS_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi
                k₃[i] = x[i] * neginvdtγ                         # @.. veck3 = vecu * neginvdtγ
                tmp[i] = dto6 * (k₁[i] - 2 * k₂[i] + k₃[i])      # @.. tmp = dto6 * (k₁ - 2 * k₂ + k₃)
                atmp[i] = OrdinaryDiffEqRosenbrock.calculate_residuals(tmp[i], uprev[i], u[i], abstol, reltol, inorm, t)
            end
        end
        return nothing
    end
    @eval function OrdinaryDiffEqRosenbrock.perform_step!(
            integrator,
            cache::OrdinaryDiffEqRosenbrock.Rosenbrock23Cache{Vector{Float64}, Vector{Float64}, <:Any, <:Any, <:BlockDiagonal},
            repeat_step = false)
        (; t, dt, uprev, u, f, p, opts) = integrator
        (; k₁, k₂, k₃, f₁, fsalfirst, fsallast, dT, W, tmp, linsolve_tmp, atmp, weight, stage_limiter!, step_limiter!) = cache
        (; c₃₂, d) = cache.tab
        abstol = opts.abstol; reltol = opts.reltol; inorm = opts.internalnorm
        # anything this copy does not cover goes to the library's own routine
        (integrator.f.mass_matrix === I && opts.adaptive && abstol isa Float64 && reltol isa Float64) ||
            return invoke(OrdinaryDiffEqRosenbrock.perform_step!,
                          Tuple{Any, OrdinaryDiffEqRosenbrock.Rosenbrock23Cache, Any}, integrator, cache, repeat_step)
        dtγ = dt * d
        neginvdtγ = -inv(dtγ)
        dto2 = dt / 2
        dto6 = dt / 6
        if repeat_step
            f(integrator.fsalfirst, uprev, p, t)
            OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.increment_nf!(integrator.stats, 1)
        end
        new_W = OrdinaryDiffEqRosenbrock.calc_rosenbrock_differentiation!(integrator, cache, dtγ, dtγ, repeat_step)
        _ts_weight!(weight, uprev, abstol, reltol, inorm, t)
        linres1 = if repeat_step || !new_W
            OrdinaryDiffEqRosenbrock.dolinsolve(integrator, cache.linsolve; A = nothing,
                b = OrdinaryDiffEqRosenbrock._vec(linsolve_tmp), du = integrator.fsalfirst, u = u, p = p, t = t,
                weight = weight, solverdata = (; gamma = dtγ))
        else
            OrdinaryDiffEqRosenbrock.dolinsolve(integrator, cache.linsolve; A = W,
                b = OrdinaryDiffEqRosenbrock._vec(linsolve_tmp), du = integrator.fsalfirst, u = u, p = p, t = t,
                weight = weight, solverdata = (; gamma = dtγ))
        end
        _ts_stage1!(k₁, u, uprev, OrdinaryDiffEqRosenbrock._vec(linres1.u), neginvdtγ, dto2)
        integrator.stats.nsolve += 1
        stage_limiter!(u, integrator, p, t + dto2)
        f(f₁, u, p, t + dto2)
        OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.increment_nf!(integrator.stats, 1)
        _ts_rhs2!(linsolve_tmp, tmp, f₁, k₁)
        linres2 = OrdinaryDiffEqRosenbrock.dolinsolve(integrator, linres1.cache; b = OrdinaryDiffEqRosenbrock._vec(linsolve_tmp))
        _ts_stage2!(k₂, u, uprev, OrdinaryDiffEqRosenbrock._vec(linres2.u), k₁, neginvdtγ, dt)
        integrator.stats.nsolve += 1
        stage_limiter!(u, integrator, p, t + dt)
        step_limiter!(u, integrator, p, t + dt)
        f(fsallast, u, p, t + dt)
        OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.increment_nf!(integrator.stats, 1)
        _ts_rhs3!(linsolve_tmp, fsallast, k₂, f₁, k₁, fsalfirst, dT, c₃₂, dt)
        linres3 = OrdinaryDiffEqRosenbrock.dolinsolve(integrator, linres2.cache; b = OrdinaryDiffEqRosenbrock._vec(linsolve_tmp))
        _ts_error!(atmp, tmp, k₃, OrdinaryDiffEqRosenbrock._vec(linres3.u), k₁, k₂, uprev, u, neginvdtγ, dto6, abstol, reltol, inorm, t)
        integrator.stats.nsolve += 1
        integrator.EEst = inorm(atmp, t)
        cache.linsolve = linres3.cache
        return nothing
    end
end
if CHEM_STEP == "fused"
    POLYESTER_OK || error("RESEACT_CHEM_STEP=fused needs Polyester")
    W_BUILD == "threaded" || error("RESEACT_CHEM_STEP=fused needs RESEACT_W_BUILD=threaded")
    pkgversion(OrdinaryDiffEqRosenbrock) == v"1.31.1" ||
        error("RESEACT_CHEM_STEP=fused copies the Rosenbrock23 step of OrdinaryDiffEqRosenbrock 1.31.1; this is " *
              "$(pkgversion(OrdinaryDiffEqRosenbrock)): compare the library's routine with the copy before using it")
    # slabs of cells per pass: a few per thread
    @eval const _TF_NB = 4 * Threads.nthreads()
    @eval const _TF_BAD = zeros(Int, _TF_NB)       # per slab: the factorisation's largest return code (0 = no zero pivot)
    # Pass A, per cell: W = J - I/(g dt) (the statements of the threaded W build), its factorisation in place (the
    # library's per-block call), the first solve (solution in `tmp`, as the library), the first stage.
    @eval OrdinaryDiffEqRosenbrock.@muladd function _tf_passA!(bad, Wd, Jd, ipiv, pivot, λ, invdtgamma, tmp, linsolve_tmp, k₁, u, uprev, neginvdtγ, dto2)
        n = size(Wd, 1); nn = n * n; NC = size(Wd, 3); nb = min(NC, _TF_NB)
        Polyester.@batch for b in 1:nb
            clo = div((b - 1) * NC, nb) + 1; chi = div(b * NC, nb)
            worst = 0
            @inbounds for c in clo:chi
                off = (c - 1) * nn
                @simd for k in (off + 1):(off + nn)
                    Wd[k] = Jd[k]
                end
                for i in 1:n
                    Wd[i, i, c] = muladd(λ, invdtgamma, Jd[i, i, c])
                end
                ll = LinearSolve.generic_lufact!(@view(Wd[:, :, c]), pivot, @view(ipiv[:, c]); check = false)
                abs(ll.info) > abs(worst) && (worst = Int(ll.info))
                lo = (c - 1) * n + 1; hi = c * n
                BlockDiag.ldiv_factors!(view(tmp, lo:hi), @view(Wd[:, :, c]), @view(ipiv[:, c]), view(linsolve_tmp, lo:hi))
                @simd for i in lo:hi
                    k₁[i] = tmp[i] * neginvdtγ           # @.. veck₁ = vecu * neginvdtγ
                    u[i] = uprev[i] + dto2 * k₁[i]       # @.. u = uprev + dto2 * k₁
                end
            end
            bad[b] = worst
        end
        return nothing
    end
    # Pass B, per cell: the right-hand side of the second solve, the solve, the second stage.
    @eval OrdinaryDiffEqRosenbrock.@muladd function _tf_passB!(Wd, ipiv, tmp, linsolve_tmp, f₁, k₁, k₂, u, uprev, neginvdtγ, dt)
        n = size(Wd, 1); NC = size(Wd, 3); nb = min(NC, _TF_NB)
        Polyester.@batch for b in 1:nb
            clo = div((b - 1) * NC, nb) + 1; chi = div(b * NC, nb)
            @inbounds for c in clo:chi
                lo = (c - 1) * n + 1; hi = c * n
                @simd for i in lo:hi
                    tmp[i] = k₁[i]                       # copyto!(tmp, k₁)
                    linsolve_tmp[i] = f₁[i] - tmp[i]     # @.. linsolve_tmp = f₁ - tmp
                end
                BlockDiag.ldiv_factors!(view(tmp, lo:hi), @view(Wd[:, :, c]), @view(ipiv[:, c]), view(linsolve_tmp, lo:hi))
                @simd for i in lo:hi
                    k₂[i] = tmp[i] * neginvdtγ + k₁[i]   # @.. veck₂ = vecu * neginvdtγ + veck₁
                    u[i] = uprev[i] + dt * k₂[i]         # @.. u = uprev + dt * k₂
                end
            end
        end
        return nothing
    end
    # Pass C, per cell: the right-hand side of the third solve, the solve, the error estimate and its scaling.
    @eval OrdinaryDiffEqRosenbrock.@muladd function _tf_passC!(Wd, ipiv, tmp, linsolve_tmp, atmp, fsallast, fsalfirst, f₁, k₁, k₂, k₃, dT, u, uprev,
                                                               c₃₂, dt, neginvdtγ, dto6, abstol, reltol, inorm, t)
        n = size(Wd, 1); NC = size(Wd, 3); nb = min(NC, _TF_NB)
        Polyester.@batch for b in 1:nb
            clo = div((b - 1) * NC, nb) + 1; chi = div(b * NC, nb)
            @inbounds for c in clo:chi
                lo = (c - 1) * n + 1; hi = c * n
                @simd for i in lo:hi
                    linsolve_tmp[i] = fsallast[i] - c₃₂ * (k₂[i] - f₁[i]) - 2(k₁[i] - fsalfirst[i]) + dt * dT[i]
                end
                BlockDiag.ldiv_factors!(view(tmp, lo:hi), @view(Wd[:, :, c]), @view(ipiv[:, c]), view(linsolve_tmp, lo:hi))
                @simd for i in lo:hi
                    k₃[i] = tmp[i] * neginvdtγ                       # @.. veck3 = vecu * neginvdtγ
                    tmp[i] = dto6 * (k₁[i] - 2 * k₂[i] + k₃[i])      # @.. tmp = dto6 * (k₁ - 2 * k₂ + k₃)
                    atmp[i] = OrdinaryDiffEqRosenbrock.calculate_residuals(tmp[i], uprev[i], u[i], abstol, reltol, inorm, t)
                end
            end
        end
        return nothing
    end
    @eval function OrdinaryDiffEqRosenbrock.perform_step!(
            integrator,
            cache::OrdinaryDiffEqRosenbrock.Rosenbrock23Cache{Vector{Float64}, Vector{Float64}, <:Any, <:Any, <:BlockDiagonal},
            repeat_step = false)
        (; t, dt, uprev, u, f, p, opts) = integrator
        (; k₁, k₂, k₃, f₁, fsalfirst, fsallast, dT, J, W, tmp, linsolve_tmp, atmp, stage_limiter!, step_limiter!) = cache
        (; c₃₂, d) = cache.tab
        abstol = opts.abstol; reltol = opts.reltol; inorm = opts.internalnorm
        lin = cache.linsolve; cv = lin.cacheval
        # What this copy covers: the identity mass matrix, an adaptive step with scalar tolerances, plain blocks, the
        # generic LU whose factors live in W itself and whose pivots live in the linear solver's own array (true
        # once the library has factorised once), solution vector `tmp`, right-hand side `linsolve_tmp`.
        covered = !repeat_step && integrator.f.mass_matrix === I && opts.adaptive && abstol isa Float64 && reltol isa Float64 &&
                  W isa BlockDiagonal{Float64, Array{Float64, 3}} && J isa BlockDiagonal{Float64, Array{Float64, 3}} &&
                  lin.alg isa LinearSolve.GenericLUFactorization && lin.A === W && lin.u === tmp && lin.b === linsolve_tmp &&
                  !lin.isfresh && cv isa Tuple{BlockDiag.BlockDiagonalLU, Matrix{Int64}} && cv[1].factors === W.data &&
                  cv[1].ipiv === cv[2] && size(cv[2]) == (size(W.data, 1), size(W.data, 3)) && size(J.data) == size(W.data)
        covered || return invoke(OrdinaryDiffEqRosenbrock.perform_step!,
                                 Tuple{Any, OrdinaryDiffEqRosenbrock.Rosenbrock23Cache, Any}, integrator, cache, repeat_step)
        dtγ = dt * d
        neginvdtγ = -inv(dtγ)
        dto2 = dt / 2
        dto6 = dt / 6
        _W_DEFER[] = true           # the library's call makes the time derivative and the Jacobian; W is built in pass A
        new_W = try
            OrdinaryDiffEqRosenbrock.calc_rosenbrock_differentiation!(integrator, cache, dtγ, dtγ, repeat_step)
        finally
            _W_DEFER[] = false
        end
        # the library kept W (it does not for this method on a nonlinear problem): its own routine, with the kept factors
        new_W || return invoke(OrdinaryDiffEqRosenbrock.perform_step!,
                               Tuple{Any, OrdinaryDiffEqRosenbrock.Rosenbrock23Cache, Any}, integrator, cache, repeat_step)
        Wd = W.data; ipiv = cv[2]
        _tf_passA!(_TF_BAD, Wd, J.data, ipiv, lin.alg.pivot, -integrator.f.mass_matrix.λ, inv(dtγ), tmp, linsolve_tmp, k₁, u, uprev, neginvdtγ, dto2)
        # a zero pivot in some cell: the library's routine does the whole attempt again (it rebuilds W from the Jacobian)
        any(!=(0), _TF_BAD) && return invoke(OrdinaryDiffEqRosenbrock.perform_step!,
                                             Tuple{Any, OrdinaryDiffEqRosenbrock.Rosenbrock23Cache, Any}, integrator, cache, repeat_step)
        integrator.stats.nsolve += 1
        stage_limiter!(u, integrator, p, t + dto2)
        f(f₁, u, p, t + dto2)
        OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.increment_nf!(integrator.stats, 1)
        _tf_passB!(Wd, ipiv, tmp, linsolve_tmp, f₁, k₁, k₂, u, uprev, neginvdtγ, dt)
        integrator.stats.nsolve += 1
        stage_limiter!(u, integrator, p, t + dt)
        step_limiter!(u, integrator, p, t + dt)
        f(fsallast, u, p, t + dt)
        OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.increment_nf!(integrator.stats, 1)
        _tf_passC!(Wd, ipiv, tmp, linsolve_tmp, atmp, fsallast, fsalfirst, f₁, k₁, k₂, k₃, dT, u, uprev,
                   c₃₂, dt, neginvdtγ, dto6, abstol, reltol, inorm, t)
        integrator.stats.nsolve += 1
        integrator.EEst = inorm(atmp, t)
        return nothing
    end
end
# RESEACT_CHEM_LOOP: the solver library's own whole-state passes around a chemistry attempt, each on one thread
# (1,869,660 values at 0.5 x 0.625): the zero time derivative and the first solve's right-hand side
# (linsolve_tmp = fsalfirst + g dt dT), the per-cell error norm, and between two attempts the copy of the state
# (uprev <- u) and of its right-hand side (fsalfirst <- fsallast). library (default, unchanged) = as they are.
# threaded = the same statements on Polyester's pool: every entry by the same expression, and the per-cell norm by
# the same routine on slabs of whole cells (the largest of the slabs' values is the value over all cells bit for
# bit: the square root and the division by the number of states keep the order). Same numbers. It acts on
# Rosenbrock23 with the block-diagonal chemistry only; a case it does not cover goes to the library's routine.
# `_TL_ON[] = false` switches every one of them back to the library's routine at run time (for a probe that
# times the two in turn inside one run).
const CHEM_LOOP = lowercase(get(ENV, "RESEACT_CHEM_LOOP", "library"))
CHEM_LOOP in ("library", "threaded") || error("RESEACT_CHEM_LOOP must be library or threaded, got $CHEM_LOOP")
const _TL_ON = Ref(CHEM_LOOP == "threaded")
if CHEM_LOOP == "threaded"
    POLYESTER_OK || error("RESEACT_CHEM_LOOP=threaded needs Polyester")
    (pkgversion(OrdinaryDiffEqRosenbrock) == v"1.31.1" &&
     pkgversion(OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore) == v"3.33.1" &&
     pkgversion(OrdinaryDiffEqRosenbrock.OrdinaryDiffEqDifferentiation) == v"2.9.0") ||
        error("RESEACT_CHEM_LOOP=threaded copies statements of OrdinaryDiffEqRosenbrock 1.31.1, OrdinaryDiffEqCore 3.33.1 and " *
              "OrdinaryDiffEqDifferentiation 2.9.0; installed: $(pkgversion(OrdinaryDiffEqRosenbrock)), " *
              "$(pkgversion(OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore)), " *
              "$(pkgversion(OrdinaryDiffEqRosenbrock.OrdinaryDiffEqDifferentiation)): compare the library's routines with the copies before using it")
    @eval const _TL_NB = 4 * Threads.nthreads()
    @eval const _TL_M = zeros(Float64, _TL_NB)
    @eval function _tl_copy!(dst::Vector{Float64}, src::Vector{Float64})      # copyto!(dst, src)
        N = length(dst)
        N == length(src) || throw(DimensionMismatch("_tl_copy!: lengths differ"))
        nb = min(N, _TL_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi
                dst[i] = src[i]
            end
        end
        return dst
    end
    @eval function _tl_zero!(g::Vector{Float64})                              # fill!(g, 0)
        N = length(g); nb = min(N, _TL_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi
                g[i] = 0.0
            end
        end
        return g
    end
    # the library's statement (calc_tderivative!, not under @muladd): @.. broadcast = false linsolve_tmp = fsalfirst + dtd1 * dT
    @eval function _tl_rhs1!(linsolve_tmp::Vector{Float64}, fsalfirst::Vector{Float64}, dtd1::Float64, dT::Vector{Float64})
        N = length(linsolve_tmp)
        (N == length(fsalfirst) && N == length(dT)) || throw(DimensionMismatch("_tl_rhs1!: lengths differ"))
        nb = min(N, _TL_NB)
        Polyester.@batch for b in 1:nb
            lo = div((b - 1) * N, nb) + 1; hi = div(b * N, nb)
            @inbounds @simd for i in lo:hi
                linsolve_tmp[i] = fsalfirst[i] + dtd1 * dT[i]
            end
        end
        return nothing
    end
    @eval function OrdinaryDiffEqRosenbrock.OrdinaryDiffEqDifferentiation.calc_tderivative!(
            integrator,
            cache::OrdinaryDiffEqRosenbrock.Rosenbrock23Cache{Vector{Float64}, Vector{Float64}, <:Any, <:Any, <:BlockDiagonal},
            dtd1, repeat_step)
        f = integrator.f
        (_TL_ON[] && SciMLBase.has_tgrad(f) && dtd1 isa Float64) ||
            return invoke(OrdinaryDiffEqRosenbrock.OrdinaryDiffEqDifferentiation.calc_tderivative!,
                          Tuple{Any, Any, Any, Any}, integrator, cache, dtd1, repeat_step)
        (; dT, fsalfirst, linsolve_tmp) = cache
        repeat_step || f.tgrad(dT, integrator.uprev, integrator.p, integrator.t)
        _tl_rhs1!(linsolve_tmp, fsalfirst, dtd1, dT)
        return nothing
    end
    # the chemistry solver as the runner builds it: Rosenbrock23, in place, the block-diagonal cache
    @eval const _TLChemIntegrator = OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.ODEIntegrator{
        <:OrdinaryDiffEqRosenbrock.Rosenbrock23, true, Vector{Float64},
        <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
        <:OrdinaryDiffEqRosenbrock.Rosenbrock23Cache{Vector{Float64}, Vector{Float64}, <:Any, <:Any, <:BlockDiagonal}}
    # after an accepted step: uprev <- u (the library: recursivecopy!(integrator.uprev, integrator.u))
    @eval function OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.update_uprev!(integrator::_TLChemIntegrator)
        C = OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore
        (_TL_ON[] && !C.alg_extrapolates(integrator.alg) && integrator.uprev isa Vector{Float64}) ||
            return invoke(C.update_uprev!, Tuple{Any}, integrator)
        _tl_copy!(integrator.uprev, integrator.u)
        return nothing
    end
    # after an accepted step: fsalfirst <- fsallast, in exactly the case in which the library copies (its own
    # conditions, by its own functions); every other case is the library's routine
    @eval function OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.update_fsal!(integrator::_TLChemIntegrator)
        C = OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore
        plain = _TL_ON[] &&
                !(C.has_discontinuity(integrator) && C.first_discontinuity(integrator) == integrator.tdir * integrator.t) &&
                (C.all_fsal(integrator.alg, integrator.cache) || C.get_current_isfsal(integrator.alg, integrator.cache)) &&
                !(integrator.reeval_fsal || integrator.u_modified ||
                  (C.isdp8(integrator.alg) && !integrator.opts.calck) ||
                  (C.only_diagonal_mass_matrix(integrator.alg) && !integrator.opts.adaptive)) &&
                integrator.fsalfirst isa Vector{Float64} && integrator.fsallast isa Vector{Float64}
        plain || return invoke(C.update_fsal!, Tuple{Any}, integrator)
        _tl_copy!(integrator.fsalfirst, integrator.fsallast)
        return nothing
    end
    # the per-cell error norm (op_split.jl, `CellNorm`) on slabs of whole cells; everything else is CellNorm's own
    @eval struct _TLCellNorm
        n::OpSplit.CellNorm
    end
    @eval (w::_TLCellNorm)(u::Number, t) = w.n(u, t)
    @eval (w::_TLCellNorm)(u::AbstractArray, t) = w.n(u, t)
    @eval (w::_TLCellNorm)(f, u::Number, t) = w.n(f, u, t)
    @eval (w::_TLCellNorm)(f, u, t) = w.n(f, u, t)
    @eval function (w::_TLCellNorm)(u::Vector{Float64}, t)
        n = w.n; ns = n.ns; L = length(u); nb = _TL_NB
        (_TL_ON[] && ns > 0 && L % ns == 0 && L >= ns * nb) || return n(u, t)
        NC = L ÷ ns; M = _TL_M
        GC.@preserve u begin
            Polyester.@batch for b in 1:nb
                clo = div((b - 1) * NC, nb); chi = div(b * NC, nb)      # cells clo+1 .. chi
                M[b] = n(unsafe_wrap(Array, pointer(u, clo * ns + 1), (chi - clo) * ns), t)
            end
        end
        m = M[1]
        @inbounds for b in 2:nb
            m = max(m, M[b])
        end
        return m
    end
end

# FastJX's solar chain (NOAA Spencer, as GasChem's FastJX), mirrored here ONLY to
# label the output rows with the sun angle the run is seeing (FastJX's cosSZA is
# an internal observed, not a state, so it is not in `u`). Same constants and
# formulas, with the hour taken continuously where FastJX reads the clock in
# whole seconds; the label is the domain centre's.
const K_GAMMA, D2R = 0.01721420632103996, 0.017453292519943295
const DOY0 = Dates.dayofyear(EPOCH_DATE)
# The digest's cos_sza column labels ONE point -- the domain centre -- so a wider
# slice does not go on being described by the sun over the middle of the old one.
const LON_MID = sum(SLICE.lon_deg) / 2
const LAT_MID = sum(SLICE.lat_deg) / 2
function cos_sza(t, lat, lon)
    g = K_GAMMA * (DOY0 - 1 - 12 / 24 + t / 86400)             # doy0 = the epoch's day of year, hour0=0
    dec = 0.006918 - 0.399912cos(g) + 0.070257sin(g) - 0.006758cos(2g) +
          0.000907sin(2g) - 0.002697cos(3g) + 0.00148sin(3g)
    eqt = 229.18 * (0.000075 + 0.001868cos(g) - 0.032077sin(g) -
                    0.014615cos(2g) - 0.040849sin(2g))
    w = D2R * ((t / 60 + eqt + 4lon) / 4 - 180)
    return clamp(sin(D2R * lat) * sin(dec) + cos(D2R * lat) * cos(dec) * cos(w), -1, 1)
end

const CELL_DIR = joinpath(REPO,"tools","cell_chemistry")
include(joinpath(CELL_DIR,"cell_document.jl"))
include(joinpath(CELL_DIR,"measure.jl"))
if SHARE_PPM
    include(joinpath(CELL_DIR,"shared_faces.jl"))
    include(joinpath(CELL_DIR,"shared_edges.jl"))
    include(joinpath(CELL_DIR,"transport_batches.jl"))
end
if CELL_ENABLED
    include(joinpath(CELL_DIR,"grid_layout.jl"))
    include(joinpath(CELL_DIR,"checkpoint.jl"))
    include(joinpath(CELL_DIR,"driver.jl"))
    validate_cell_mode()
    const CELL_SOURCE = JSON3.read(read(MODEL,String), Dict{String,Any})
    say("    cell chemistry lift = $(cell_components(CELL_SOURCE).root)")
end
say("    shared PPM faces and edges = $SHARE_PPM")
const CELL_CHECKPOINT = get(ENV,"RESEACT_CELL_CHECKPOINT","0") == "1"
if CELL_CHECKPOINT
    CELL_ENABLED && !isempty(ZARR) && iszero(rem(SOLVE_SECS,MACRO_DT*OUT_EVERY)) ||
        error("Cell checkpoints need independent cells and a gridded output at the final step")
end
const NDAYS = forcing_days_for(T0, T_END)
say("=== $LABEL : build ($(basename(MODEL))) grid=$(GRID_MP["NLON"])x$(GRID_MP["NLAT"])x$NLEV_EFF " *
    "T0=$(round(Int,T0)) window=$(round(SOLVE_SECS/3600, digits=2)) h macro_dt=$(round(Int,MACRO_DT)) ===")
say(@sprintf("    slice: lon %.1f..%.1f, lat %.1f..%.1f (native origin %d,%d); forcing spans %d daily files",
    SLICE.lon_deg[1], SLICE.lon_deg[2], SLICE.lat_deg[1], SLICE.lat_deg[2],
    SLICE.lon0, SLICE.lat0, NDAYS))
# Threading is the difference between ~40x realtime and ~1:1, so say which one
# this process is going to be BEFORE spending hours in it.
# EarthSciAST up to 2026-10-03 ships the tier as the EarthSciASTPolyesterExt
# weakdep extension; from e278a0183 on Polyester is a hard dependency and the
# tier is always built in, so either form counts.
let nt = Threads.nthreads(),
    ext = POLYESTER_OK && (Base.get_extension(EA, :EarthSciASTPolyesterExt) !== nothing ||
                           isdefined(EA, :Polyester))
    say(@sprintf("    threads=%d  polyester_ext=%s", nt, ext))
    (nt > 1 && ext) ||
        say("    !! SLOW CONFIGURATION -- the threaded codegen tier is off. Relaunch " *
            "with `julia -t 8`, in an environment where Polyester is installed " *
            "(see HELPERS.md). A week run takes roughly 10x longer without it.")
end
validate_reseact(MODEL; metaparameters = GRID_MP, say = say)
docs, parts = prepare_split_docs(MODEL; metaparameters = GRID_MP, return_parts = true, say = say)
# RESEACT_NEI_SECTOR: which of EPA's surface sums is read (the elevated sector files are read beside it either way).
const NEI_SECTOR = get(ENV, "RESEACT_NEI_SECTOR", "mrggrid_withbeis_withrwc")
NEI_SECTOR == "mrggrid_withbeis_withrwc" || println("NEI surface file: ", NEI_SECTOR, " (RESEACT_NEI_SECTOR; the default is mrggrid_withbeis_withrwc)")
ff = reseact_forcing(CHEMDIR; ndays = NDAYS, res = SLICE.res, nei_sector = NEI_SECTOR, t0 = T0, tf = T_END)
# When NLEV<72 the `lev` axis is shorter than the 72-entry hybrid table; slice the
# vertical coefs to match (a truncated column, k=1 = surface).
ff = merge(ff, (; const_arrays = GridResize.slice_hybrid_coefs(ff.const_arrays, NLEV_EFF)))
# Pull every file the cadence will need BEFORE the solve. A mid-solve fetch is
# not wrong, but it puts a multi-hour run at the mercy of the network at an
# arbitrary macro step; this fails fast instead, while nothing is invested.
let tp = time(), n = sum(length(EarthSciIO.prefetch(pr)) for pr in values(ff.providers))
    say(@sprintf("    prefetch: %d provider-files warm in %.1f s", n, time() - tp))
end
# EarthSciAST splits each generated function into pieces of at most this many
# emitted nodes (default 20,000). For this model 10,000 compiles the first step
# ~175 s faster (612-632 s -> 444-454 s on the CONUS 13x7x30 test), loop unchanged,
# results bit-identical; 5,000 makes the loop 2.7x slower. `get!` keeps a cap
# already set in the environment.
get!(ENV, "ESS_CODEGEN_FN_NODE_CAP", "10000")
# A model whose column photolysis component takes the step's time from a live buffer instead of `t`
# (FJColumn.tclock, a 1-element array) gets that buffer here; the loop below writes each macro step's midpoint
# into it and fills the forcing-derived caches again before the step. Models without it are untouched.
const FJ_CLOCK = haskey(docs[2]["models"]["Flattened"]["variables"], "FJColumn.tclock")
fj_param_arrays = Dict{String,Any}()
FJ_CLOCK && (fj_param_arrays["FJColumn.tclock"] = [T0 + MACRO_DT / 2])
FJ_CLOCK && say("    FJColumn.tclock: the photolysis component's time comes from a step-clock buffer (written per macro step)")
tb = time()
# The input materializer replaces the whole-grid chemical RHS in cell mode.
build_measure("before_transport")
const TRANSPORT_WIDTH = parse(Int,get(ENV,"RESEACT_TRANSPORT_WIDTH","0"))
TRANSPORT_WIDTH >= 0 || error("Invalid RESEACT_TRANSPORT_WIDTH")
TRANSPORT_WIDTH == 0 || (CELL_ENABLED && SHARE_PPM) || error("Batching needs shared PPM and independent cells")
batches = TRANSPORT_WIDTH == 0 ? nothing : transport_batches(docs[1],TRANSPORT_WIDTH)
transport_source = batches === nothing ? docs[1] : batches.doc
transport_doc = SHARE_PPM ? shared_edges!(shared_faces(transport_source)) : transport_source
run_docs = CELL_ENABLED ? [transport_doc] : [transport_doc, docs[2]]
run = build_split_run(run_docs, (T0, T_END);
    providers = ff.providers, const_arrays = ff.const_arrays,
    parameters = ff.parameters, slice = SLICE, param_arrays = fj_param_arrays)
if batches !== nothing
    run = expand_transport(run,batches.columns)
end
say(@sprintf("BUILD %.2f s  nstates=%d", time() - tb, length(run.u0)))
build_measure("transport"; collect_heap=true)

# RESEACT_JAC=sym: the band program of the chemistry part, built :inplace from the
# SAME split part, overrides and live buffers as part 2's RHS (run.build_kwargs),
# with its own DiscreteMaterializer. It joins run.dms, so the forcing refresh
# re-materializes it with both RHS halves. With RESEACT_CACHE_DIR set, its static
# parts (document, pattern, scatter) come from the setup cache, keyed as the prepared
# model is; only the build runs.
JACMODE == "sym" && include(joinpath(REPO, "tools", "rx_band_program.jl"))
JACMODE == "sym" && FJ_CLOCK && include(joinpath(REPO, "tools", "fj_flux_inputs.jl"))
# RESEACT_BAND: how the band program's values are placed in the chemistry matrix. csr (default, as before) =
# band_program: the pattern and the scatter as per-entry tables over the whole grid (and both state maps as
# Dict{String,Int}), O(entries x cells). lanes = band_program_lanes + block_sym_jac_lanes: one per-cell template
# from EarthSciASTDiff's LaneSparseBlocks plan, placed by EarthSciAST's per-array state blocks, O(entries); the same
# band build, the same values. Needs RESEACT_CHEM_LU=sparse (the template places into BlockSparse). For a large
# mechanism at 0.5 x 0.625 (GEOS-Chem fullchem: 423 million entries over the grid) the csr tables do not fit.
# RESEACT_BAND_ORDER (lanes only): mindegree (default, as block_sym_jac) or markowitz (the plan's block order).
# RESEACT_BAND_CHECK=1 (lanes only): also build the csr band program and compare the two chemistry matrices at T0
# on the start state, value by value; stop if they differ beyond round-off. Small grids only.
const BAND_MODE = lowercase(get(ENV, "RESEACT_BAND", "csr"))
BAND_MODE in ("csr", "lanes") || error("RESEACT_BAND must be csr or lanes, got $BAND_MODE")
const BAND_ORDER = Symbol(lowercase(get(ENV, "RESEACT_BAND_ORDER", "mindegree")))
const BAND_CHECK = get(ENV, "RESEACT_BAND_CHECK", "0") == "1"
(BAND_MODE == "csr" || JACMODE == "sym") || error("RESEACT_BAND=lanes needs RESEACT_JAC=sym")
(BAND_MODE == "csr" || CHEM_LU == "sparse") ||
    error("RESEACT_BAND=lanes needs RESEACT_CHEM_LU=sparse")
BAND = nothing; BANDL = nothing
# With the column photolysis component in the model (FJ_CLOCK) the Jacobian program takes its 18 layer fluxes
# as inputs instead of building and evaluating a second copy of the column solver (tools/fj_flux_inputs.jl):
# the fluxes depend on no state, so they are no part of the Jacobian. Set up once here for both band builds
# (csr and lanes), as the column version's runner sets it up for csr.
fj_jacin = !CELL_ENABLED && JACMODE == "sym" && FJ_CLOCK
fj_jac_bufs = Dict{String,Array{Float64}}()
band_tf = identity
if fj_jacin
    run.dms[2].materialize!()
    for nm in sort!(String[k for k in keys(run.dms[2].caches) if occursin(r"^FJColumn\.Fc_\d+$", k)])
        fj_jac_bufs[nm] = copy(run.dms[2].caches[nm])
    end
    length(fj_jac_bufs) == 18 || error("the chemistry part holds $(length(fj_jac_bufs)) of the 18 fields FJColumn.Fc_<band>")
    band_tf = d -> (cut = FJFluxInputs.cut!(d; say = say);
                    sort(cut) == sort!(collect(keys(fj_jac_bufs))) || error("the Jacobian document's flux names are not the chemistry part's");
                    d)
end
fj_band_kw(kw) = fj_jacin ? (; kw..., param_arrays = merge(run.build_kwargs.param_arrays, fj_jac_bufs)) : kw
if !CELL_ENABLED && JACMODE == "sym" && (BAND_MODE == "csr" || BAND_CHECK)
    tj = time()
    band_kw = fj_band_kw((; run.build_kwargs..., materialize_out = EA.DiscreteMaterializer()))
    BAND = band_program(parts[2]; source_layout = (u0 = run.u0, p = run.p, var_map = run.var_map),
                        build_kwargs = band_kw,
                        form = :inplace, doc_transform = band_tf,
                        cache = setup_cache("band program", MODEL, GRID_MP; extra = (; part = 2, fj_jac_input = fj_jacin), say = say),
                        data_sources = EA.load_path(MODEL; metaparameters = GRID_MP).data_sources)
    fj_jacin && FJFluxInputs.link!(BAND.dmJ, run.dms[2], fj_jac_bufs)
    push!(run.dms, BAND.dmJ)
    say(@sprintf("    band program %.1f s (document %.1f, build %.1f, pattern %.1f, scatter %.1f)  %s",
                 time() - tj, BAND.timings.doc, BAND.timings.build, BAND.timings.pattern,
                 BAND.timings.scatter, BAND))
end
if !CELL_ENABLED && JACMODE == "sym" && BAND_MODE == "lanes"
    tj = time()
    BANDL = band_program_lanes(parts[2]; source_layout = (u0 = run.u0, p = run.p, var_map = run.var_map),
                               build_kwargs = fj_band_kw((; run.build_kwargs..., materialize_out = EA.DiscreteMaterializer())),
                               form = :inplace, doc_transform = band_tf,
                               data_sources = EA.load_path(MODEL; metaparameters = GRID_MP).data_sources)
    fj_jacin && FJFluxInputs.link!(BANDL.dmJ, run.dms[2], fj_jac_bufs)
    push!(run.dms, BANDL.dmJ)
    say(@sprintf("    band program, per-cell template (RESEACT_BAND=lanes) %.1f s (document %.1f, build %.1f, plan %.1f)  %s",
                 time() - tj, BANDL.timings.doc, BANDL.timings.build, BANDL.timings.pattern, BANDL))
end

# --------------------------------------------------------------------------- #
# Cell-major reorder + block chemistry Jacobian (the block-diagonal structure is
# only contiguous once the state is permuted species-major -> cell-major).
# --------------------------------------------------------------------------- #
if CELL_ENABLED && get(ENV,"RESEACT_CELL_LAYOUT","0") == "1"
    run = merge(run,(;var_map=CellGrid(run.var_map)))
end
P = cellmajor_perm(run.var_map)
build_measure("permutation")
# RESEACT_REORDER: how the state is moved between the solvers' order (cell-major) and the model functions' order
# (species-major) around every right-hand-side and Jacobian call: two passes over the whole state per
# right-hand-side call (1.87 million values each at 143,820 cells), one per Jacobian. serial (default, as before)
# = on one thread. threaded = the same copies, a cell's values per task, on Polyester's worker pool
# (cellmajor_rhs_blocks; block_sym_jac's gather_on_alg, so under RESEACT_JAC=sym only for the Jacobian). Pure
# copies of the same values to the same places, so the same numbers.
const REORDER = lowercase(get(ENV, "RESEACT_REORDER", CELL_ENABLED ? "threaded" : "serial"))
REORDER in ("serial", "threaded") || error("RESEACT_REORDER must be serial or threaded, got $REORDER")
f_trans_cm! = REORDER == "threaded" ? cellmajor_rhs_blocks(run.funcs[1], P.sm_of_cm, P.NS, P.NC; alg = MapPolyester()) :
                                      cellmajor_rhs(run.funcs[1], P.sm_of_cm)
if !CELL_ENABLED
    f_chem_cm!  = REORDER == "threaded" ? cellmajor_rhs_blocks(run.funcs[2], P.sm_of_cm, P.NS, P.NC; alg = MapPolyester()) :
                                          cellmajor_rhs(run.funcs[2], P.sm_of_cm)
    # The chemistry W's block LU and solve run on Polyester's worker pool (MapPolyester), the pool EarthSciAST's kernels
    # use: handed to ordinary Julia tasks between those kernels they wait on its spinning workers and run nearly serially.
    # Bit-identical digest, 20% off the CONUS time loop on top of the generic LU. Needs an EarthSciMLBase checkout with
    # MapPolyester (src/map_algorithm.jl + ext/polyester_map.jl; see README). Under sym the Jacobian's per-cell block fill
    # runs on the same map (block_sym_jac).
    jac_cm!, mkjp = JACMODE == "fd"  ? block_fd_jac(f_chem_cm!, P.NS, P.NC; alg = MapPolyester()) :
                    JACMODE == "sym" && BAND_MODE == "lanes" ?
                        block_sym_jac_lanes(BANDL, P.sm_of_cm, P.NS, P.NC; alg = MapPolyester(),
                                            gather_on_alg = REORDER == "threaded", order = BAND_ORDER)[1:2] :
                    JACMODE == "sym" ? block_sym_jac(BAND, P.sm_of_cm, P.NS, P.NC; alg = MapPolyester(),
                                                     gather_on_alg = REORDER == "threaded",
                                                     lu = CHEM_LU == "sparse" ? :sparse : :dense) :
                                       block_ad_jac(run.funcs[2], P.sm_of_cm, P.NS, P.NC; alg = MapPolyester())
    if CHEM_LU == "sparse"
        let J0 = mkjp(), pat = J0.pat
            sc = bs_selfcheck(pat)
            say(@sprintf("    chemistry matrix: sparse per cell (RESEACT_CHEM_LU=sparse): %d x %d blocks, %d structural nonzeros with the diagonal, %d slots with the fill (%.1f %% of a dense block), %d eliminations and %d updates per factorisation; %.1f MB per matrix copy; self-check against a dense pivoted LU: %.1e",
                         pat.n, pat.n, pat.nnz_struct, pat.nnz, 100 * pat.nnz / pat.n^2, length(pat.lpos), length(pat.uij),
                         sizeof(J0.vals) / 1e6, sc))
            sc < 1e-8 || error("RESEACT_CHEM_LU=sparse: the self-check of the elimination program failed ($sc)")
            BAND_MODE == "lanes" && say(@sprintf("    chemistry matrix order %s (RESEACT_BAND_ORDER); for comparison, the plan's own Markowitz LU pattern has %d slots",
                                                 BAND_ORDER, BANDL.lu_len))
        end
    end
    say("    chem Jacobian: " * (JACMODE == "fd"  ? "finite difference" :
                                 JACMODE == "sym" ? "symbolic (EarthSciASTDiff band program, exact)" :
                                                    "ForwardDiff (exact)") * "; block LU/solve on MapPolyester")
else
    say("    independent cells ($CELL_CHEM), symbolic Jacobian, $CELL_H_MAX s maximum")
end
say("    state reorder around the model functions: " * (REORDER == "threaded" ?
    "a cell's values per task on MapPolyester (RESEACT_REORDER=threaded)" : "one thread (RESEACT_REORDER=serial)"))
say(@sprintf("    tolerances: chemistry rtol %.1e atol %.1e (RESEACT_RTOL_CHEM, RESEACT_ATOL_CHEM); transport rtol %.1e (RESEACT_RTOL_TRANS) atol %.1e",
    RTOL_CHEM, ATOL_CHEM, RTOL_TRANS, ATOL_T))
# RESEACT_SEED_NC: the states a seed file names start from it (tools/seed_state.jl). Done HERE, on the state in
# the model's own order and before the air mass m(0) is set from the surface pressure below, so the air mass and
# every state the file does not name start as usual. Not together with a restart.
if !isempty(SEED_NC)
    isempty(START_ZARR) || error("set RESEACT_START_ZARR (a restart) or RESEACT_SEED_NC (a seed), not both")
    seed_state!(run.u0, run.var_map, SEED_NC; say = say)
end
u = run.u0[P.sm_of_cm]
foreach(d -> d.materialize!(), run.dms)
# RESEACT_JAC_CHECK=1: the symbolic Jacobian against ForwardDiff's, at T0 on the
# initial state. Each entry's difference is taken relative to the largest entry of
# its cell's ForwardDiff block. Off by default: it compiles the ForwardDiff
# Jacobian (~40 s at CONUS).
"Worst |a - b| / (largest |b| in b's cell block) over NS x NS x NC block data, and its (row, col, cell)."
function block_rel_diff(a::AbstractArray{<:Real,3}, b::AbstractArray{<:Real,3})
    worst = 0.0; at = (0, 0, 0)
    for c in axes(b, 3)
        sc = maximum(abs, view(b, :, :, c))
        for s in axes(b, 2), r in axes(b, 1)
            d = abs(a[r, s, c] - b[r, s, c])
            e = d == 0 ? 0.0 : (isfinite(d) && sc > 0 ? d / sc : Inf)
            e > worst && (worst = e; at = (r, s, c))
        end
    end
    return worst, at
end
JAC_CHECK && JACMODE != "sym" && say("    RESEACT_JAC_CHECK applies to RESEACT_JAC=sym only; ignored")
if JAC_CHECK && JACMODE == "sym"
    let tc = time(), uc = run.u0[P.sm_of_cm], Js = mkjp()
        jad!, mkad = block_ad_jac(run.funcs[2], P.sm_of_cm, P.NS, P.NC; alg = MapPolyester())
        Ja = mkad()
        jac_cm!(Js, uc, run.p, T0)
        jad!(Ja, uc, run.p, T0)
        worst, at = block_rel_diff(Js.data, Ja.data)
        loc = worst == 0 ? "" : " at d $(P.bases[at[1]]) / d $(P.bases[at[2]]), cell $(P.cells[at[3]])"
        say(@sprintf("    RESEACT_JAC_CHECK: sym vs ForwardDiff at T0: worst |difference| / block max %.3e%s; nonzeros %d vs %d  %s  (%.1f s)",
                     worst, loc, count(!iszero, Js.data), count(!iszero, Ja.data),
                     worst <= 1e-10 ? "PASS" : "FAIL", time() - tc))
        worst <= 1e-10 || error("RESEACT_JAC_CHECK: the symbolic chemistry Jacobian differs from ForwardDiff's by $worst$loc")
    end
end
# RESEACT_BAND_CHECK=1 (with RESEACT_BAND=lanes): the template-placed chemistry matrix against the csr band
# program's (block_sym_jac, sparse), at T0 on the start state, entry by entry over every cell's structural pattern.
# Each difference relative to the largest entry of its cell. The two sum a slot's bands in different orders, so a
# slot with three or more bands may differ in the last bits.
"Entry-by-entry comparison of two BlockSparse matrices over the union of their structural patterns, each difference relative to the largest |entry| of its cell in `Jc`."
function band_check_compare(Jl, Jc, NS, NC)
    pl = Jl.pat; pc = Jc.pat
    ents = [(i, j) for i in 1:NS, j in 1:NS if pl.lookup[i, j] > 0 || pc.lookup[i, j] > 0]
    worst = 0.0; nexact = 0; nmiss = 0
    for c in 1:NC
        sc = 0.0
        for (i, j) in ents
            pc.lookup[i, j] > 0 && (sc = max(sc, abs(Jc.vals[pc.lookup[i, j], c])))
        end
        for (i, j) in ents
            (pl.lookup[i, j] > 0 && pc.lookup[i, j] > 0) || (nmiss += 1; continue)
            a = Jl.vals[pl.lookup[i, j], c]; b = Jc.vals[pc.lookup[i, j], c]
            a == b && (nexact += 1)
            d = abs(a - b); worst = max(worst, d == 0 ? 0.0 : (sc > 0 ? d / sc : Inf))
        end
    end
    return (; nent = length(ents), nexact, worst, nmiss)
end
if BAND_CHECK && BAND_MODE == "lanes"
    let tc = time(), uc = run.u0[P.sm_of_cm]
        jc!, mkc = block_sym_jac(BAND, P.sm_of_cm, P.NS, P.NC; alg = MapPolyester(), lu = :sparse)
        Jc = mkc(); jc!(Jc, uc, run.p, T0)
        other = BAND_ORDER === :mindegree ? :markowitz : :mindegree
        jo!, mko = block_sym_jac_lanes(BANDL, P.sm_of_cm, P.NS, P.NC; alg = MapPolyester(), order = other)
        ok = true
        for (nm, jf!, mk) in ((string(BAND_ORDER), jac_cm!, mkjp), (string(other), jo!, mko))
            Jl = mk(); jf!(Jl, uc, run.p, T0)
            r = band_check_compare(Jl, Jc, P.NS, P.NC)
            pass = r.worst <= 1e-14 && r.nmiss == 0
            ok &= pass
            say(@sprintf("    RESEACT_BAND_CHECK: lanes (order %s: %d slots with the fill, self-check %.1e) vs csr at T0: %d entries x %d cells, %d values identical, worst |difference| / cell max %.3e; entries in one pattern only %d  %s",
                         nm, Jl.pat.nnz, bs_selfcheck(Jl.pat), r.nent, P.NC, r.nexact, r.worst, r.nmiss, pass ? "PASS" : "FAIL"))
        end
        say(@sprintf("    RESEACT_BAND_CHECK done in %.1f s", time() - tc))
        ok || error("RESEACT_BAND_CHECK: the template-placed chemistry matrix differs from the csr one")
    end
end
# m(0) from the REAL GEOS-FP PS, not a constant -- see hydrostatic_dp.
let dp0 = hydrostatic_dp(run.merged_param, ff.const_arrays, T0; slice = run.slice),
    mb = P.base_pos["Transport3D.m"]
    for c in P.cells
        u[(P.cell_pos[c] - 1) * P.NS + mb] = dp0(c[1], c[2], c[3])
    end
end
# RESEACT_START_ZARR: every state from saved fields instead (tools/start_state.jl).
if !isempty(START_ZARR)
    start_state!(run.u0, run.var_map, START_ZARR, T0; say = say)
    u = run.u0[P.sm_of_cm]
end
o3rng = diagnostic_range(P,"O3")
ohrng = diagnostic_range(P,"OH")
no2rng = diagnostic_range(P,"NO2")

if CHEM_LOOP == "threaded"   # chem tgrad is zero (autonomous over a step)
    tgz(g, u, p, t) = ((_TL_ON[] && g isa Vector{Float64}) ? _tl_zero!(g) : fill!(g, 0); nothing)
else
    tgz(g, u, p, t) = (fill!(g, 0); nothing)
end
# WHEN THE CHEMISTRY SEES ITS TIME-DEPENDENT INPUTS. "midstep" (the default) evaluates the
# time-blended GEOS-FP fields, the sun angle and Fast-JX photolysis, the emissions and the
# rate constants they feed ONCE per macro step, at its midpoint, for every chemistry RHS
# and Jacobian call in it -- what GEOS-Chem does over its chemistry timestep (fullchem:
# Update_RCONST once per box before KPP's Integrate, ICNTRL(15) = -1 so no per-call
# updates, photolysis at SUNCOS_MID). The chemistry is then autonomous over the step, so
# tgz above is exact. "stage" evaluates them at every Rosenbrock stage time: the exact
# reference, and the default until 2026-11-09. Transport is unchanged in both. Measured at
# CONUS 13x7x30, 1 day, 8 threads: time loop 232.0 -> 125.9 s, chemistry steps 9,092 ->
# 5,140; surface O3 mean -8e-5 ppb (max 0.017 ppb), NO2 RMS relative 0.17 %. Over 5 days
# of CONUS (2016-01-17 + 120 h) the loop is -48 % on every day and the difference from
# stage does not accumulate: surface O3 mean -8e-5 ppb on day 1, -4.2e-4 ppb on day 5.
const FORCING_TIME = get(ENV, "RESEACT_FORCING_TIME", "midstep")
FORCING_TIME in ("stage", "midstep") ||
    error("RESEACT_FORCING_TIME must be stage or midstep, got $FORCING_TIME")
# THE TRANSPORT'S TIME-DEPENDENT INPUTS -- the GEOS-FP fields it blends in time between
# records, the winds and the surface pressure among them -- under the same two modes.
# "midstep" (the default) reads them once per macro step, at its midpoint (TFORCE, as
# the chemistry's), for every transport RHS call in it; GEOS-Chem likewise holds its A3
# winds constant over each 3-h interval. "stage" reads them at every SSPRK43 stage
# time: the exact reference, and the default until 2026-11-14. Measured on the cluster
# (CONUS, 1 day, native, against stage): the transport takes one step per 5-min macro
# step (4x5 379 -> 288 steps, 2x2.5 411 -> 288) and the chemistry step counts do not
# change; time loop 4x5 8 threads 79.3 (stage, mean of 4 runs) -> 66.9 s (-16 %),
# 2x2.5 8 threads 292.4 -> 234.6 s (-20 %); relative differences O3 mean 1.1e-6, O3
# min 2.5e-4, O3 max 2.9e-5, OH max 6.4e-4, NO2 mean 1.5e-5, minimum air mass 2.6e-15,
# and the continuity diagnostic unchanged.
const TRANSPORT_FORCING_TIME = get(ENV, "RESEACT_TRANSPORT_FORCING_TIME", "midstep")
TRANSPORT_FORCING_TIME in ("stage", "midstep") ||
    error("RESEACT_TRANSPORT_FORCING_TIME must be stage or midstep, got $TRANSPORT_FORCING_TIME")
const ANY_MIDSTEP = FORCING_TIME == "midstep" || TRANSPORT_FORCING_TIME == "midstep"
const TFORCE = Ref(NaN)          # the current macro step's midpoint, set in the loop below
if !CELL_ENABLED
    f_chem_run!, jac_run! = FORCING_TIME == "midstep" ?
        let f = f_chem_cm!, j = jac_cm!
            ((du, u, p, t) -> f(du, u, p, TFORCE[]), (J, u, p, t) -> j(J, u, p, TFORCE[]))
        end : (f_chem_cm!, jac_cm!)
end
say("    chemistry time-dependent inputs at: " *
    (FORCING_TIME == "midstep" ?
        "the macro-step midpoint, as GEOS-Chem over its chemistry step (RESEACT_FORCING_TIME=midstep)" :
        "each stage time, the exact reference (RESEACT_FORCING_TIME=stage)"))
FORCING_TIME == "midstep" && MACRO_DT > 600 &&
    say("    !! RESEACT_MACRO_DT=$(round(Int, MACRO_DT)) s under midstep: the chemistry's " *
        "time-dependent inputs are held fixed over each whole macro step (GEOS-Chem-like at 300 s)")
f_trans_run! = TRANSPORT_FORCING_TIME == "midstep" ?
    let f = f_trans_cm!
        (du, u, p, t) -> f(du, u, p, TFORCE[])
    end : f_trans_cm!
say("    transport time-dependent inputs at: " *
    (TRANSPORT_FORCING_TIME == "midstep" ?
        "the macro-step midpoint, as GEOS-Chem holds its A3 winds (RESEACT_TRANSPORT_FORCING_TIME=midstep)" :
        "each stage time, the exact reference (RESEACT_TRANSPORT_FORCING_TIME=stage)"))
# `lie_trotter_solve` refreshes the forcing at any GEOS-FP boundary INSIDE a macro
# step, and the rest of that step would then read the step's midpoint against a
# bracket that no longer contains it. The default lattice (T0 on the cadence,
# MACRO_DT dividing 1800) puts every boundary on a macro edge; refuse one that does not.
if ANY_MIDSTEP
    let inside = [b for b in run.tstops if T0 + 1e-6 < b < T_END - 1e-6 &&
                                           abs(rem(b - T0, MACRO_DT, RoundNearest)) > 1e-6],
        which = join([k for (k, v) in ("RESEACT_FORCING_TIME" => FORCING_TIME,
                                       "RESEACT_TRANSPORT_FORCING_TIME" => TRANSPORT_FORCING_TIME)
                      if v == "midstep"], " and ")
        isempty(inside) ||
            error("$which=midstep: $(length(inside)) GEOS-FP refresh times fall " *
                  "inside a macro step (first at t=$(first(inside))); pick RESEACT_T0 / " *
                  "RESEACT_MACRO_DT so every refresh lands on a macro-step edge, or run " *
                  "with $which=stage")
    end
end
fc = CELL_ENABLED ? nothing : SciMLBase.ODEFunction(f_chem_run!; jac = jac_run!, jac_prototype = mkjp(), tgrad = tgz)
# RESEACT_CHEM_ALG: the method of the chemistry half. rosenbrock23 (the default: nothing changes) or trbdf2, the
# method of the MTK paper version (there with a sparse factorisation per cell and each cell's own step sizes;
# here on the block-diagonal system of all cells, with one step size for all of them).
const CHEM_ALG = lowercase(get(ENV, "RESEACT_CHEM_ALG", "rosenbrock23"))
# RESEACT_CHEM_JAC_GTOL (rosenbrock23 only): how long the chemistry keeps a Jacobian. The solver library treats
# Rosenbrock23 as a W-method (its order does not rest on an exact Jacobian) and can reuse the Jacobian from one
# attempt to the next (OrdinaryDiffEqDifferentiation 2.9.0, `_rosenbrock_jac_reuse_decision`). As that code runs
# for this method, a new Jacobian is made: at the first attempt of every chemistry half (the state was changed
# from outside), after every rejected attempt, and whenever the step size differs from the step size at which the
# kept Jacobian was made by more than the fraction GTOL (|dt / dt_J - 1| > GTOL). The library's `max_jac_age` has
# no effect in this version (its counter is reset at every accepted step), so it is not offered here.
# Default 0.03 = the library's default and the constructor call as before: nothing changes (a Jacobian is then
# kept only across attempts of nearly equal step size). `inf` = one Jacobian per chemistry half plus one per
# rejection. W = J - I/(g dt) is rebuilt and factorised at every attempt in all cases, and the error test is
# unchanged; with a kept Jacobian the numbers differ from a run that makes one at every attempt.
const CHEM_JAC_GTOL = parse(Float64, get(ENV, "RESEACT_CHEM_JAC_GTOL", "0.03"))
(CHEM_JAC_GTOL > 0 && !isnan(CHEM_JAC_GTOL)) || error("RESEACT_CHEM_JAC_GTOL must be positive (or inf), got $CHEM_JAC_GTOL")
(CHEM_JAC_GTOL == 0.03 || CHEM_ALG == "rosenbrock23") || error("RESEACT_CHEM_JAC_GTOL is set up for rosenbrock23 only")
chem_alg = CHEM_ALG == "rosenbrock23" ?
               (CHEM_JAC_GTOL == 0.03 ? OrdinaryDiffEqRosenbrock.Rosenbrock23(autodiff = false, linsolve = LU) :
                    OrdinaryDiffEqRosenbrock.Rosenbrock23(autodiff = false, linsolve = LU, max_jac_age = 20,
                                                          jac_reuse_gamma_tol = CHEM_JAC_GTOL)) :
           CHEM_ALG == "trbdf2"       ? OrdinaryDiffEqSDIRK.TRBDF2(autodiff = false, linsolve = LU) :
           error("RESEACT_CHEM_ALG must be rosenbrock23 or trbdf2, got $CHEM_ALG")
# RESEACT_TRANS_ALG: the method of the transport half. ssprk43 (the default: nothing changes) is adaptive, with
# four right-hand-side calls per attempt. ssprk22 (two calls per step; the MTK paper version's transport method,
# there too one step per macro step) and ssprk33 (three calls) are FIXED-STEP methods: one step per macro step,
# the whole macro step, with no error estimate, so no rejection and no check on the step either. Needs
# RESEACT_KEEP_SOLVER=2 with the transport's first-step rule macro (its default). A macro step that fails and
# is bisected is retried with ssprk43, as before.
const TRANS_ALG = lowercase(get(ENV, "RESEACT_TRANS_ALG", CELL_ENABLED ? "ssprk22" : "ssprk43"))
const TRANS_FIXED = TRANS_ALG == "ssprk43" ? nothing :
                    TRANS_ALG == "ssprk22" ? OrdinaryDiffEqSSPRK.SSPRK22() :
                    TRANS_ALG == "ssprk33" ? OrdinaryDiffEqSSPRK.SSPRK33() :
                    error("RESEACT_TRANS_ALG must be ssprk43, ssprk22 or ssprk33, got $TRANS_ALG")
say("    chemistry method: $CHEM_ALG (RESEACT_CHEM_ALG); transport: " *
    (TRANS_FIXED === nothing ? "SSPRK43, adaptive" :
     uppercase(TRANS_ALG) * ", one fixed step per macro step, no error control (RESEACT_TRANS_ALG)"))
if !CELL_ENABLED
    say("    chemistry W = J - I/(g dt): " * (W_BUILD == "threaded" ? "built in one threaded pass over the blocks (RESEACT_W_BUILD=threaded)" :
                                                                  "built by the solver library, one thread (RESEACT_W_BUILD=generic)"))
    say("    chemistry Jacobian: " * (CHEM_JAC_GTOL == 0.03 ? "kept only across attempts of nearly equal step size, the library's default (RESEACT_CHEM_JAC_GTOL=0.03)" :
        "kept until the step size differs by more than the fraction $CHEM_JAC_GTOL from the one it was made at, a rejection, or the next chemistry half (RESEACT_CHEM_JAC_GTOL)"))
    say("    chemistry attempt's vector arithmetic: " * (CHEM_STEP == "threaded" ? "the library's Rosenbrock23 routine copied, its passes on Polyester's pool (RESEACT_CHEM_STEP=threaded)" :
        CHEM_STEP == "fused" ? "the library's Rosenbrock23 routine copied, its passes on Polyester's pool with W, the factorisation and the solves cell by cell inside them (RESEACT_CHEM_STEP=fused)" :
                                                        "the solver library's routine, one thread (RESEACT_CHEM_STEP=library)"))
    say("    chemistry solver's own whole-state passes (first right-hand side, error norm, copies between attempts): " *
        (CHEM_LOOP == "threaded" ? "on Polyester's pool (RESEACT_CHEM_LOOP=threaded)" : "the solver library's, one thread (RESEACT_CHEM_LOOP=library)"))
end
inner_algs = (OrdinaryDiffEqSSPRK.SSPRK43(), chem_alg)
# RESEACT_KEEP_SOLVER: 0 (default, as before) = the splitting problem and both solvers are built anew for every
# macro step, 288 times a simulated day. 1 = built once and re-initialised through the splitting package for every
# macro step (op_split.jl, `kept_split`). 2 = built once and the two inner solvers driven directly (`direct_split`),
# which is what makes the first trial step of a macro step a choice:
# RESEACT_FIRST_DT (with 2 only): the first trial step of a macro step, one rule for both solvers or two as
# "<transport>,<chemistry>". macro (default) = the solver is restarted and first tries the whole macro step, as
# a fresh build does; last = it goes on from the step size proposed when the previous macro step ended (as
# GEOS-Chem keeps KPP's last step per cell); first = it starts from what was proposed after the first accepted
# step of the previous macro step; auto = the solver library's automatic first step from the state the macro
# step starts from (as the MTK paper version does per cell).
# RESEACT_STEP_TRACE=<file> (with 2 only): one line per accepted inner step (size, rejected attempts before it).
const KEEP_MODE = get(ENV, "RESEACT_KEEP_SOLVER", CELL_ENABLED ? "2" : "0")
KEEP_MODE in ("0", "1", "2") || error("RESEACT_KEEP_SOLVER must be 0, 1 or 2, got $KEEP_MODE")
const KEEP_SOLVER = KEEP_MODE != "0"
const DIRECT_SPLIT = KEEP_MODE == "2"
const FIRST_DT = let w = Symbol.(strip.(split(lowercase(get(ENV, "RESEACT_FIRST_DT", CELL_ENABLED ? "macro,first" : "macro")), ',')))
    length(w) in (1, 2) && all(r -> r in (:macro, :last, :first, :auto), w) ||
        error("RESEACT_FIRST_DT must be macro, last, first or auto, or two of them as <transport>,<chemistry>; got " *
              get(ENV, "RESEACT_FIRST_DT", "macro"))
    (w[1], w[end])
end
(FIRST_DT == (:macro, :macro) || DIRECT_SPLIT) || error("RESEACT_FIRST_DT=$(join(FIRST_DT, ',')) needs RESEACT_KEEP_SOLVER=2")
(TRANS_FIXED === nothing || (DIRECT_SPLIT && FIRST_DT[1] == :macro)) ||
    error("RESEACT_TRANS_ALG=$TRANS_ALG needs RESEACT_KEEP_SOLVER=2 and the transport's first-step rule macro")
const STEP_TRACE = get(ENV, "RESEACT_STEP_TRACE", "")
(isempty(STEP_TRACE) || DIRECT_SPLIT) || error("RESEACT_STEP_TRACE needs RESEACT_KEEP_SOLVER=2")
const TRACE_IO = isempty(STEP_TRACE) ? nothing : open(STEP_TRACE, "w")
const KEPT = KEEP_SOLVER ? Ref{Any}(nothing) : nothing
say("    solvers: " * (KEEP_MODE == "0" ? "built anew for every macro step" :
                       KEEP_MODE == "1" ? "built once, re-initialised for every macro step (RESEACT_KEEP_SOLVER=1)" :
                       "built once, the two inner solvers driven directly (RESEACT_KEEP_SOLVER=2); first trial " *
                       "step of a macro step (RESEACT_FIRST_DT; macro = the macro step, solver restarted; last = " *
                       "proposed when the previous macro step ended; first = proposed after its first accepted " *
                       "step; auto = the library's automatic first step): transport $(FIRST_DT[1]), chemistry $(FIRST_DT[2])"))
# RESEACT_CHEM_CONTROL: the chemistry solver's step-size rule after each attempt. damped (default, as before) =
# the solver library's default for this method, a PI rule: factor = 0.9 / (err^0.35 / err_prev^0.2), which grows
# the step only as err^-0.15 once the error is steady. standard = factor = 0.9 / err^(1/3), the textbook rule
# for a third-order error estimate (KPP in GEOS-Chem: FacSafe / Err^(1/ELO)). Both keep the library's limits
# (at most 10 times larger, at most 5 times smaller per step). Rosenbrock23 only.
const CHEM_CONTROL = lowercase(get(ENV, "RESEACT_CHEM_CONTROL", CELL_ENABLED ? "standard" : "damped"))
CHEM_CONTROL in ("damped", "standard") || error("RESEACT_CHEM_CONTROL must be damped or standard, got $CHEM_CONTROL")
(CHEM_CONTROL == "damped" || CHEM_ALG == "rosenbrock23") || error("RESEACT_CHEM_CONTROL=standard is set up for rosenbrock23 only")
const CHEM_TUNE = CHEM_CONTROL == "damped" ? nothing : function (children)
    c = children[2].opts.controller
    c isa OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.PIController ||
        error("RESEACT_CHEM_CONTROL=standard: the chemistry solver's controller is a $(typeof(c)), not the PI rule")
    c.beta1 = oftype(c.beta1, 1 / 3); c.beta2 = zero(c.beta2)
    return nothing
end
say("    chemistry step-size rule: " * (CHEM_CONTROL == "damped" ? "the library's PI default (RESEACT_CHEM_CONTROL=damped)" :
                                        "0.9 / err^(1/3) (RESEACT_CHEM_CONTROL=standard)"))
# RESEACT_CHEM_NORM (with RESEACT_KEEP_SOLVER=2 only): what "the error is within tolerance" means for a chemistry
# step. domain (default, as before) = the solver library's norm: one root mean square over all states of all
# cells, so a step passes when the error is within tolerance on average over the domain. cell = the largest of
# the cells' own root-mean-square errors (op_split.jl, `CellNorm`): a step passes only when every cell is within
# tolerance, which is what the MTK paper version and KPP guarantee by solving each cell on its own.
# domain_own = the library's norm on a chemistry solver built by the runner the way `cell` builds it: the same
# numbers as domain, kept as the check of that build.
const CHEM_NORM = lowercase(get(ENV, "RESEACT_CHEM_NORM", CELL_ENABLED ? "cell" : "domain"))
CHEM_NORM in ("domain", "domain_own", "cell") || error("RESEACT_CHEM_NORM must be domain, domain_own or cell, got $CHEM_NORM")
(CHEM_NORM == "domain" || DIRECT_SPLIT) || error("RESEACT_CHEM_NORM=$CHEM_NORM needs RESEACT_KEEP_SOLVER=2")
const CHEM_NORM_ARG = CHEM_NORM == "domain" ? nothing : CHEM_NORM == "domain_own" ? :default :
                      CHEM_LOOP == "threaded" ? _TLCellNorm(OpSplit.CellNorm(P.NS)) : OpSplit.CellNorm(P.NS)
if !CELL_ENABLED
    say("    chemistry error norm: " * (CHEM_NORM == "cell" ? "the largest of the cells' own root-mean-square errors (RESEACT_CHEM_NORM=cell)" :
                                        "one root mean square over all cells (RESEACT_CHEM_NORM=$CHEM_NORM)"))
else
    say("    per-cell acceptance with rapid decay check. Chemistry step counts sum over cells.")

end
# Forcing refresh at cadence boundaries: rewrite the live buffers in
# run.merged_param from the discrete providers at time t, then rebuild the derived
# discrete caches -- the functional equivalent of run.cb's affect!, which the
# split solver cannot fire.
# Optional for independent cells with a midpoint photolysis clock. advance_cells!
# refreshes weather after chemistry. Until the next clock write, the only
# consumers are diagnostics and output, which read the state and native pressure
# buffer directly. The clock write rebuilds every cache before transport. Avoid
# filling them in between with the previous midpoint and the new weather.
# Leave the final boundary, shared integrator and unclocked models unchanged.
const CELL_DEFER_REFRESH = CELL_ENABLED && FJ_CLOCK &&
    get(ENV, "RESEACT_CELL_DEFER_REFRESH", "0") == "1"
const DEFERRED_REFILLS = Ref(0)
disc = Dict(String(k) => prov for (k, prov) in ff.providers if !EA.provider_is_const(prov))
refresh_forcing = t -> begin
    for (k, prov) in disc
        run.merged_param[k] .= EA._provider_const_field(EA.provider_sample(prov, t), k)
    end
    if CELL_DEFER_REFRESH && t < T_END
        DEFERRED_REFILLS[] += 1
    else
        foreach(d -> d.materialize!(), run.dms)
    end
    nothing
end

# --- gridded streaming output (EarthSciAST sink protocol; EarthSciIO Zarr v3) ---
# The sink writes the flat state in var_map (species-major) order, but the solve
# runs cell-major, so un-permute before every write.
to_sm(ucm) = (usm = similar(ucm); @inbounds for i in 1:P.N; usm[P.sm_of_cm[i]] = ucm[i]; end; usm)
sink = nothing
if !isempty(ZARR)
    out_times = collect(T0:(MACRO_DT * OUT_EVERY):T_END)
    sink = EA.build_zarr_sink(run.var_map, ZARR; output_times = out_times,
                              meta = EA.derive_output_meta(docs[1]))
    EA.sink_open!(sink)
    say("  gridded output -> $ZARR  ($(length(out_times)) records)")
end
sink_put!(t, ucm) = sink === nothing ? nothing :
    EA.sink_write!(sink, EA.StateSnapshot(Float64(t),
        [(to_sm(ucm), (1:P.N,))], Dict{String,Array}()))

# --------------------------------------------------------------------------- #
# CONTINUITY DIAGNOSTIC.
#
# The drift between the integrated air mass m and the hydrostatic thickness
# dp = dA[k] + dB[k]*PS(t) that m is supposed to equal. This is the quantity the
# pressure fixer exists to kill, and it is what long runs used to die of: the
# face fluxes are built from GEOS-FP's time-AVERAGED A3 winds while PS is
# INSTANTANEOUS I3, so the raw discrete identity d(dp)/dt + div(M) = 0 does not
# hold (Jockel et al. 2001) and m wandered away from dp at ~3e-6 1/s.
#
# With the column-local fixer in place -- Mz diagnosed from the CORRECTED
# horizontal divergence and the continuity equation reading the same divh_fix --
# this should now sit at ROUNDOFF (measured 1.3e-17 1/s rms on the RHS itself;
# see tools/continuity_residual.jl). So the numbers below are no longer a
# characterisation of a known defect, they are a REGRESSION CHECK: anything that
# climbs off 1e-16 means the fixer has been broken, most likely by the m equation
# and Mz falling out of step about which divergence they use.
#
# Interior and wall are reported separately. The open lateral walls prescribe
# inflow tracer mixing ratios (qbc_*) but take the AIR-MASS flux straight from the
# wind field, which is not constrained to close the interior column budget -- a
# different defect from an interior continuity bias, and one a pressure fixer
# would NOT correct. Which of the two moved is what decides where to look.
# --------------------------------------------------------------------------- #
const _PSk = "GEOSFP.PS"
const _dA = Float64.(ff.const_arrays["Transport3D.dA"])
const _dB = Float64.(ff.const_arrays["Transport3D.dB"])
const NLON_ = maximum(c[1] for c in P.cells); const NLAT_ = maximum(c[2] for c in P.cells)
"w_I3 for the I3 cadence: 3-hourly instantaneous anchored at 00:00Z."
w_I3(t) = (t - 10800.0 * floor(t / 10800.0)) / 10800.0
# Each cell's place in the state, its indices and whether it lies on a wall, found ONCE. The check runs after
# every macro step; with the two dictionary look-ups per cell it used to do inside its loop it cost 0.2 s a step at
# 143,820 cells (measured 2026-12-11). Same cells in the same order with the same arithmetic: the same numbers.
const _CD_M = Int[(P.cell_pos[c] - 1) * P.NS + P.base_pos["Transport3D.m"] for c in P.cells]
const _CD_I = Int[c[1] for c in P.cells]
const _CD_J = Int[c[2] for c in P.cells]
const _CD_K = Int[c[3] for c in P.cells]
const _CD_WALL = Bool[c[1] == 1 || c[1] == NLON_ || c[2] == 1 || c[2] == NLAT_ for c in P.cells]
function _cd_core(u, F, w::Float64, lat0::Int, lon0::Int)
    s2i = 0.0; ni = 0; s2w = 0.0; nw = 0; worsti = 0.0; nworst = 0
    @inbounds for n in eachindex(_CD_M)
        i = _CD_I[n]; j = _CD_J[n]; k = _CD_K[n]
        ps = 100.0 * ((1 - w) * F[1, lat0 + j, lon0 + i] +
                            w * F[2, lat0 + j, lon0 + i])
        dp = _dA[k] + _dB[k] * ps
        mv = u[_CD_M[n]]
        r = (mv - dp) / dp
        if _CD_WALL[n]
            s2w += r * r; nw += 1
        else
            s2i += r * r; ni += 1
            abs(r) > abs(worsti) && (worsti = r; nworst = n)
        end
    end
    return s2i, ni, s2w, nw, worsti, nworst
end
function continuity_drift(u, t)
    F = run.merged_param[_PSk]          # NATIVE [time, lat, lon], hPa
    s2i, ni, s2w, nw, worsti, nworst = _cd_core(u, F, Float64(w_I3(t)), Int(SLICE.lat0), Int(SLICE.lon0))
    wci = nworst == 0 ? (0, 0, 0) : (_CD_I[nworst], _CD_J[nworst], _CD_K[nworst])
    return (rms_int = sqrt(s2i / max(ni, 1)), rms_wall = sqrt(s2w / max(nw, 1)),
            worst_int = worsti, cell_int = wci)
end

rows = NamedTuple[]
push_row!(t, u, wall) = push!(rows, (t = t, hours = t / 3600,
    cos_sza = cos_sza(t, LAT_MID, LON_MID),
    o3_min = minimum(u[o3rng]), o3_mean = mean(u[o3rng]), o3_max = maximum(u[o3rng]),
    oh_max = maximum(u[ohrng]), no2_mean = mean(u[no2rng]),
    m_min = minimum(u[P.base_pos["Transport3D.m"]:P.NS:P.N]), wall = wall))
report(t, u, wall) = begin
    push_row!(t, u, wall); local r = rows[end]; local d = continuity_drift(u, t)
    say(@sprintf("   %6.2f  %7.4f  %9.5f  %9.5f  %9.5f  %10.3e  %9.3e  | %8.2e %9.2e %9.2e %-12s %6.1f",
        r.hours, r.cos_sza, r.o3_min, r.o3_mean, r.o3_max, r.oh_max, r.no2_mean,
        d.rms_int, d.rms_wall, d.worst_int, string(d.cell_int), r.wall))
end

# --------------------------------------------------------------------------- #
const CELL_SPLIT = CELL_ENABLED ? build_cell_split(run,docs[2],P,u,f_trans_run!,CELL_SOURCE) : nothing
if CELL_CHECKPOINT && !isempty(START_ZARR)
    cell_checkpoint!(:read,START_ZARR,cell_checkpoint_header(T0,P),CELL_SPLIT.chem.guesses)
end
build_measure("ready"; collect_heap=true)
# The macro-step loop.
# --------------------------------------------------------------------------- #
say("  t_hours  cos_sza     O3_min     O3_mean     O3_max      OH_max     NO2_mean  | rms_int  rms_wall  worst_int @cell_int    wall_s")
report(T0, u, 0.0); sink_put!(T0, u)

fj_clock_s = 0.0                                  # seconds spent on the column photolysis' evaluation per step
ts = time(); nT = nC = 0; ok = true; nstep = 0; nbisect = 0
nrT = 0; nrC = 0                                  # rejected inner steps, transport and chemistry
t = T0
while t < T_END - 1e-9
    global nstep += 1
    local step_start = CELL_PROFILE ? time_ns() : 0x0000000000000000
    local step_gc = CELL_PROFILE ? Base.gc_time_ns() : 0
    tnext = min(t + MACRO_DT, T_END)
    # Read only under RESEACT_FORCING_TIME / RESEACT_TRANSPORT_FORCING_TIME=midstep. A
    # bisected macro step keeps the midpoint of the WHOLE step [t, tnext] for both
    # halves: the retry exists to get the same map through the solver, not to change
    # the chemistry's or the transport's inputs.
    TFORCE[] = t + (tnext - t) / 2
    # The column photolysis component (if the model has one) is evaluated once per macro step, for the step's
    # midpoint: its clock buffer is written and the forcing-derived caches are filled again.
    if FJ_CLOCK
        local tc0 = time()
        run.merged_param["FJColumn.tclock"][1] = TFORCE[]
        foreach(d -> d.materialize!(), run.dms)
        global fj_clock_s += time() - tc0
    end
    res = if CELL_ENABLED
        advance_cells!(CELL_SPLIT,u,t,tnext,TFORCE[],refresh_forcing)
    else
        lie_trotter_solve_bisect(f_trans_run!, fc, u, (t, tnext), run.p, inner_algs;
            macro_dt = tnext - t, min_macro_dt = MIN_MACRO_DT,
            reltols = (RTOL_TRANS, RTOL_CHEM), abstols = (ATOL_T, ATOL_CHEM), tune = CHEM_TUNE,
            refresh = refresh_forcing, forcing_tstops = run.tstops, clamp_nonneg = true, keep = KEPT,
            direct = DIRECT_SPLIT, first_dt = FIRST_DT, chem_norm = CHEM_NORM_ARG, trans_fixed = TRANS_FIXED,
            trace = TRACE_IO,
            on_bisect = (a, b) -> (global nbisect += 1;
                                   say(@sprintf("    bisecting [%.0f, %.0f]", a, b))))
    end
    # A macro step that did not succeed must NOT be papered over by advancing t:
    # the state comes back unchanged, so the run marches on producing a frozen
    # trajectory that still LOOKS like a completed simulation. Report which
    # species is responsible and stop.
    if !(res.retcode == SciMLBase.ReturnCode.Success ||
         res.retcode == SciMLBase.ReturnCode.Default)
        global ok = false
        say("  !! macro step [$t, $tnext] retcode=$(res.retcode) -- diagnosing state:")
        for (nm, b) in sort(collect(P.base_pos), by = last)
            v = res.u[b:P.NS:P.N]
            say(@sprintf("     %-22s min=%- .6e max=%- .6e  nneg=%d nnan=%d",
                nm, minimum(v), maximum(v), count(<(0), v), count(isnan, v)))
        end
        # Dump the raw CELL-MAJOR state that failed. A failure reached after hours
        # of simulation is otherwise reproducible only by re-simulating to it.
        # Dump the PRE-STEP state `u`, not `res.u`: `lie_trotter_solve` returns
        # `copy(integ.u)` taken AFTER the failed `step!` and the clamp, so `res.u`
        # is where the integrator gave up -- past the transition, and restarting
        # from it does NOT reproduce the failure. `u` is the last state a macro
        # step accepted, so restarting there re-runs exactly the step that failed.
        # Both are written: `u` to restart from, `res.u` because it is what the
        # diagnostic above prints.
        if !isempty(STATEDUMP)
            open(STATEDUMP, "w") do io
                write(io, Int64(P.NS), Int64(P.NC), Float64(t))
                write(io, u)          # pre-step, RESTARTABLE
                write(io, res.u)      # post-failure, matches the printout above
            end
            open(STATEDUMP * ".names", "w") do io
                println(io, "# NS=$(P.NS) NC=$(P.NC) t=$t  layout: cell-major, u[(c-1)*NS+s]")
                for (nm, b) in sort(collect(P.base_pos), by = last)
                    println(io, b, "\t", nm)
                end
            end
            say("  !! failing state dumped -> $STATEDUMP")
        end
        say("  !! stopping at t=$t (see above); partial series below")
        break
    end
    global u = res.u; global nT += res.naT; global nC += res.naC
    global nrT += res.nrT; global nrC += res.nrC
    global t = tnext
    local model_end = CELL_PROFILE ? time_ns() : step_start
    report(t, u, time() - ts)
    local report_end = CELL_PROFILE ? time_ns() : step_start
    if nstep % OUT_EVERY == 0
        sink_put!(t, u)
        sink === nothing || (nstep % (OUT_EVERY * FLUSH_EVERY) == 0 && EA.sink_flush!(sink))
    end
    if CELL_PROFILE
        local step_end = time_ns()
        say(@sprintf("WALL step=%d model=%.6f report=%.6f output=%.6f gc=%.6f", nstep, (model_end-step_start)*1e-9, (report_end-model_end)*1e-9, (step_end-report_end)*1e-9, (Base.gc_time_ns()-step_gc)*1e-9))
        (nstep == 1 || nstep % OUT_EVERY == 0) && build_measure("step$nstep")
    end
end
solve_s = time() - ts
CELL_DEFER_REFRESH && say("CELL deferred weather cache refills=$(DEFERRED_REFILLS[])")
FJ_CLOCK && say(@sprintf("FJCLOCK buffer writes + re-materialization of all discrete caches: %.3f s over %d macro steps (%.4f s per step), inside solve_s", fj_clock_s, nstep, fj_clock_s / max(nstep, 1)))
if sink !== nothing
    EA.sink_flush!(sink); EA.sink_close!(sink)
    say("  gridded output committed: $ZARR")
    if CELL_CHECKPOINT && ok && t == T_END
        cell_checkpoint!(:write,ZARR,cell_checkpoint_header(t,P),CELL_SPLIT.chem.guesses)
    end
end

o3m = [r.o3_mean for r in rows]
TRACE_IO === nothing || close(TRACE_IO)
say(@sprintf("STEPS inner steps accepted / rejected: transport %d / %d, chemistry %d / %d", nT, nrT, nC, nrC))
say(@sprintf("RESULT label=%s cells=%d nstates=%d NS=%d window_h=%.2f macro_dt=%.0f nmacro=%d nT=%d nC=%d nbisect=%d solve_s=%.1f",
    LABEL, P.NC, P.N, P.NS, SOLVE_SECS / 3600, MACRO_DT, length(rows) - 1, nT, nC, nbisect, solve_s))
say(@sprintf("DIURNAL O3_mean: start=%.5f min=%.5f max=%.5f end=%.5f  peak-to-trough=%.5f ppb  ok=%s",
    o3m[1], minimum(o3m), maximum(o3m), o3m[end], maximum(o3m) - minimum(o3m),
    ok && all(isfinite, u)))

if !isempty(CSV)
    open(CSV, "w") do io
        println(io, "t,hours,cos_sza,o3_min,o3_mean,o3_max,oh_max,no2_mean,m_min,wall")
        for r in rows
            println(io, join((r.t, r.hours, r.cos_sza, r.o3_min, r.o3_mean, r.o3_max,
                              r.oh_max, r.no2_mean, r.m_min, r.wall), ","))
        end
    end
    say("wrote $CSV")
end
say("DONE $LABEL")
