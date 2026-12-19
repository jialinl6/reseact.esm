# ===========================================================================
# op_split.jl -- drive the ReSEACT Lie-Trotter split with the REAL SciML
# operator-splitting solver, OrdinaryDiffEqOperatorSplitting.LieTrotterGodunov.
# ===========================================================================
# This replaces the hand-rolled transport-then-chemistry step the runners used
# to carry. It is now usable because `blockdiag_similar.jl` (included below)
# stops LieTrotterGodunov's plain-`ODEProblem` wrapping from densifying the
# block-diagonal chemistry Jacobian at `init` (see that file for the root cause).
#
#   f_full(u) = f_transport(u) + f_chemistry(u)
#     transport (non-stiff, stencil)  -> SSPRK43            (explicit, adaptive)
#     chemistry (stiff, cell-local)   -> Rosenbrock23/BD    (implicit, adaptive,
#                                        block-diagonal FD Jacobian preserved)
#
# GenericSplitFunction((f_trans, f_chem), (1:N, 1:N)) : both operators act on the
# whole state; LieTrotterGodunov steps transport by the macro dt, writes back,
# then steps chemistry from that state -- a first-order Lie-Trotter step.
#
# Why a macro-step driver loop instead of a bare `solve(prob, alg)`:
# OrdinaryDiffEqOperatorSplitting (v0.3.2) does NOT apply discrete callbacks
# during its step loop and does NOT forward reltol/abstol to the inner solvers.
# So the two things the ReSEACT solve needs -- positivity and forcing refresh at
# GEOS-FP cadence boundaries -- have to be driven here, between macro steps:
#   * `adaptive=true` + `verbose=false` : the OUTER algorithm is not adaptive
#     (LieTrotter is fixed-macro-dt), but this flag flows down to the INNER
#     integrators so SSPRK43/Rosenbrock23 sub-step adaptively inside each macro
#     step (without it they take one fixed step of size macro_dt and blow up).
#   * clamp to >= 0 after each macro step  -- PositiveDomain substitute.
#   * `refresh!(t)` at cadence boundaries  -- rewrites the shared forcing buffers
#     (the runner supplies a closure; boundaries come from `forcing_tstops`).
# Inner tolerances take OrdinaryDiffEq defaults (reltol 1e-3, abstol 1e-6); the
# package gives no hook to set them per operator. `macro_dt` is the Lie-Trotter
# splitting interval (first-order splitting error grows ~linearly with it).
#
# Requires `BlockDiagonal` in scope (runner does `using .BlockDiag` first) so the
# similar-patch can attach.

import OrdinaryDiffEqOperatorSplitting as OS
import OrdinaryDiffEqCore

include(joinpath(@__DIR__, "blockdiag_similar.jl"))   # the densification fix

# --------------------------------------------------------------------------- #
# UPSTREAM BUG SHIM: a REJECTED outer step crashes OrdinaryDiffEqOperatorSplitting.
#
# `step_footer!` (integrator.jl:635) takes the rejection branch and calls
#   OrdinaryDiffEqCore.post_newton_controller!(integrator, integrator.alg)
# whose 2-arg method (OrdinaryDiffEqCore controllers.jl:123) forwards through
#   integrator.opts.controller
# -- but this package's own `IntegratorOptions` has no `controller` field (only
# adaptive / dtmin / dtmax / failfactor / verbose / isoutofdomain), so the call
# dies with
#   FieldError: type IntegratorOptions has no field `controller`
#
# The 3-arg method it is trying to reach IGNORES the controller entirely:
#   post_newton_controller!(integrator, controller, alg) = (integrator.dt /= failfactor)
# so the 2-arg indirection is pure overhead on this integrator, and skipping
# straight to that body is exact, not an approximation.
#
# This is latent for a short run and fatal for a long one: nothing rejects during
# a 60 s validation window, but a multi-hour run hits a rejected step eventually
# and dies mid-solve (first seen at t = 3.6 h of a 19.5 h diurnal run). It is NOT
# specific to the diurnal driver -- run_reseact.jl is exposed to the same crash.
#
# Type piracy, like blockdiag_similar.jl next door; durable home is upstream
# OrdinaryDiffEqOperatorSplitting (either give IntegratorOptions a `controller`
# field or define this method there).
OrdinaryDiffEqCore.post_newton_controller!(integrator::OS.AnySplitIntegrator, alg) =
    (integrator.dt = integrator.dt / integrator.opts.failfactor; nothing)

module OpSplit
import ..OS
import SciMLBase
# `step!` is CommonSolve's generic, re-exported by SciMLBase; the operator-
# splitting package defines its `step!(::AnySplitIntegrator, dt, stop)` method on
# that same function, so SciMLBase.step! dispatches to it (DiffEqBase is not a
# direct dep of this env, so we cannot `import` it here).
const step! = SciMLBase.step!

"""
    lie_trotter_solve(f_trans!, fc, u0, tspan, p, inner_algs; kw...) -> NamedTuple

Advance `u0` over `tspan` with LieTrotterGodunov((alg_transport, alg_chem)).

- `f_trans!(du,u,p,t)` : in-place transport RHS (wrapped in an `ODEFunction`).
- `fc::ODEFunction`    : chemistry RHS carrying `jac` + BlockDiagonal `jac_prototype`.
- `p`                  : parameters passed to BOTH operators (as `(p, p)`).
- `inner_algs`         : `(alg_transport, alg_chem)`, e.g. `(SSPRK43(), Rosenbrock23(...))`.

Keywords: `macro_dt` (Lie-Trotter interval, required); `reltols`/`abstols` (tuples,
one entry per operator, applied to the inner integrators after init -- the package
forwards no tolerances, so without these the inner solvers use OrdinaryDiffEq
defaults reltol 1e-3 / abstol 1e-6); `refresh(t)` (forcing refresh at cadence
boundaries; default no-op), `forcing_tstops` (cadence boundary times), `clamp_nonneg`
(clamp state to >= 0 after each macro step; default true).

Returns `(; u, retcode, naT, nrT, naC, nrC, nmacro)` -- end state, outer retcode,
and accepted/rejected inner step counts for transport (T) and chemistry (C).
"""
function lie_trotter_solve(f_trans!, fc, u0, tspan, p, inner_algs;
                           macro_dt::Real,
                           reltols = nothing, abstols = nothing,
                           refresh = (_t -> nothing),
                           forcing_tstops = Float64[],
                           clamp_nonneg::Bool = true, tune = nothing)
    N   = length(u0)
    idx = Base.OneTo(N)                          # both operators see the full state
    gsf = OS.GenericSplitFunction(
        (SciMLBase.ODEFunction(f_trans!), fc), (idx, idx))
    t0  = Float64(tspan[1]); tf = Float64(tspan[2])
    prob = OS.OperatorSplittingProblem(gsf, collect(float(u0)), (t0, tf), (p, p))
    integ = SciMLBase.init(prob, OS.LieTrotterGodunov(inner_algs);
                           dt = Float64(macro_dt), adaptive = true, verbose = false)

    # The operator-splitting package forwards no reltol/abstol to the inner
    # integrators; set them directly on the (mutable) child DEOptions post-init.
    for (i, ch) in enumerate(integ.child_subintegrators)
        reltols === nothing || (ch.opts.reltol = reltols[i])
        abstols === nothing || (ch.opts.abstol = abstols[i])
    end
    # `tune(children)`: the caller's further settings of the inner solvers (e.g. their step-size control),
    # applied to every build alike: fresh, kept, and the fresh ones of a bisected retry.
    tune === nothing || tune(integ.child_subintegrators)

    # Stop grid: macro-dt lattice ∪ forcing cadence boundaries, then the window end.
    # Stopping AT each cadence boundary lets `refresh` swap the forcing so it is
    # never stale across a boundary.
    #
    # The interval is HALF-OPEN ON THE RIGHT — `t0 < x <= tf`, not `t0 < x < tf`.
    # Strict interiority looks like the safe choice and is in fact a silent
    # forcing-freeze: callers drive this ONE MACRO STEP AT A TIME, so a boundary
    # that lands on a macro-step edge is excluded from the step that ENDS there
    # (not < tf) and again from the step that STARTS there (not > t0), and is
    # never refreshed at all. Every GEOS-FP tstop is a multiple of 1800 (I3 at
    # 10800k, A3 at 5400+10800k, A1 at 1800+3600k), so with the usual macro_dt=300
    # and a T0 on the cadence, EVERY boundary was skipped: measured 0 refreshes
    # over a 9 h run, i.e. U/V/PS/T/PBLH frozen at t0 for the whole simulation.
    # (macro_dt=250, which does not divide 1800, fired 9 times — which is what made
    # it invisible in ad-hoc testing.)
    #
    # Refreshing AT tf is correct, not a fencepost fudge: at a boundary time both
    # brackets are valid, since the old bracket's right record and the new
    # bracket's left record are the same record. Swapping there hands the next
    # macro step fresh forcing. It cannot double-fire — the next call has that
    # instant as its t0, which the strict left bound excludes.
    fstops = Set(round(t; digits = 6) for t in forcing_tstops if t0 + 1e-6 < t <= tf + 1e-6)
    grid   = collect((t0 + macro_dt):macro_dt:(tf - 1e-9))
    stops  = sort!(unique!(vcat(grid, collect(fstops), Float64[tf])))

    tcur = t0
    nmacro = 0
    for tnext in stops
        tnext <= tcur + 1e-9 && continue
        step!(integ, tnext - tcur, true)                 # inner solvers sub-step adaptively
        clamp_nonneg && (integ.u .= max.(integ.u, 0.0))
        tcur = integ.t
        nmacro += 1
        round(tcur; digits = 6) in fstops && refresh(tcur)
    end

    subT, subC = integ.child_subintegrators
    return (; u = copy(integ.u),
            retcode = integ.sol.retcode,
            naT = Int(subT.stats.naccept), nrT = Int(subT.stats.nreject),
            naC = Int(subC.stats.naccept), nrC = Int(subC.stats.nreject),
            nmacro = nmacro)
end

_ltg_ok(r) = r.retcode == SciMLBase.ReturnCode.Success ||
             r.retcode == SciMLBase.ReturnCode.Default

# --------------------------------------------------------------------------- #
# The same macro step on solvers that are KEPT between macro steps.
#
# `lie_trotter_solve` builds the splitting problem and both inner solvers anew at
# every call, and a runner that calls it once per macro step pays that 288 times a
# simulated day: at 143,820 cells it is 0.6 s and about 1.2 GB of fresh arrays per
# call (the block Jacobian and W alone are 194 MB each), measured 2026-12-11.
# `kept_split` builds them ONCE; `kept_split_step!` re-initialises them for the next
# macro step with the package's own `reinit!` -- the state, the time, and the first
# trial step of the inner solvers set to the macro step exactly as a fresh `init`
# with `dt = macro_dt` sets it -- and then steps as `lie_trotter_solve` does. The
# numbers are meant to be the same as with fresh solvers; that is checked by
# comparing whole runs, not assumed.
# --------------------------------------------------------------------------- #
mutable struct KeptSplit{I}
    integ::I
    ubuf::Vector{Float64}        # the end state handed back (the integrator's own `u` is reused)
end

"""
    kept_split(f_trans!, fc, u0, t0, p, inner_algs; macro_dt, reltols, abstols) -> KeptSplit

Build the Lie-Trotter problem and its two inner solvers once, as `lie_trotter_solve` does at every call.
"""
function kept_split(f_trans!, fc, u0, t0, p, inner_algs; macro_dt::Real,
                    reltols = nothing, abstols = nothing, tune = nothing)
    N   = length(u0)
    idx = Base.OneTo(N)
    gsf = OS.GenericSplitFunction(
        (SciMLBase.ODEFunction(f_trans!), fc), (idx, idx))
    t0 = Float64(t0)
    prob = OS.OperatorSplittingProblem(gsf, collect(float(u0)), (t0, t0 + Float64(macro_dt)), (p, p))
    integ = SciMLBase.init(prob, OS.LieTrotterGodunov(inner_algs); dt = Float64(macro_dt),
                           adaptive = true, verbose = false)          # as in lie_trotter_solve
    for (i, ch) in enumerate(integ.child_subintegrators)
        reltols === nothing || (ch.opts.reltol = reltols[i])
        abstols === nothing || (ch.opts.abstol = abstols[i])
    end
    tune === nothing || tune(integ.child_subintegrators)
    return KeptSplit(integ, collect(float(u0)))
end

"""
    kept_split_step!(ks, u0, tspan; refresh, forcing_tstops, clamp_nonneg)

One call of `lie_trotter_solve` over `tspan` (one macro step) on the kept solvers. Returns the same NamedTuple;
its `u` is `ks.ubuf` (valid until the next call) when the step succeeded, a copy of the failed state otherwise,
so a failed attempt never overwrites the state it started from.
"""
function kept_split_step!(ks::KeptSplit, u0, tspan;
                          refresh = (_t -> nothing), forcing_tstops = Float64[],
                          clamp_nonneg::Bool = true)
    integ = ks.integ
    t0 = Float64(tspan[1]); tf = Float64(tspan[2])
    SciMLBase.reinit!(integ, u0; t0 = t0, tf = tf, dt = tf - t0)
    subT, subC = integ.child_subintegrators
    a0T = Int(subT.stats.naccept); r0T = Int(subT.stats.nreject)
    a0C = Int(subC.stats.naccept); r0C = Int(subC.stats.nreject)
    fstops = Set(round(t; digits = 6) for t in forcing_tstops if t0 + 1e-6 < t <= tf + 1e-6)
    stops  = sort!(unique!(vcat(collect(fstops), Float64[tf])))
    tcur = t0
    nmacro = 0
    for tnext in stops
        tnext <= tcur + 1e-9 && continue
        step!(integ, tnext - tcur, true)
        clamp_nonneg && (integ.u .= max.(integ.u, 0.0))          # as in lie_trotter_solve
        tcur = integ.t
        nmacro += 1
        round(tcur; digits = 6) in fstops && refresh(tcur)
    end
    rc = integ.sol.retcode
    ok = rc == SciMLBase.ReturnCode.Success || rc == SciMLBase.ReturnCode.Default
    ok && copyto!(ks.ubuf, integ.u)
    return (; u = ok ? ks.ubuf : copy(integ.u),
            retcode = rc,
            naT = Int(subT.stats.naccept) - a0T, nrT = Int(subT.stats.nreject) - r0T,
            naC = Int(subC.stats.naccept) - a0C, nrC = Int(subC.stats.nreject) - r0C,
            nmacro = nmacro)
end

# --------------------------------------------------------------------------- #
# The same macro step with the two inner solvers DRIVEN DIRECTLY.
#
# For two plain ODE solvers the package's Lie-Trotter step is, per solver: copy the state into the solver and
# mark it modified (its "forward sync"), `step!(solver, dt, true)`, copy the state back. `direct_split` takes
# the two solvers the package builds (so they are built exactly as before) and does those three things itself.
# What that buys is the choice of the FIRST TRIAL STEP of each solver in a macro step (`first_dt`, one rule
# for the transport solver and one for the chemistry solver):
#
#   :macro  the whole macro step, with the solver re-initialised, as a fresh build does. This is the old
#           behaviour (measured 2026-12-11: about half of all chemistry attempts are then rejected, because
#           every macro step begins by trying 300 s; for the transport it is the right rule wherever a whole
#           macro step is usually accepted).
#   :last   the solver is NOT re-initialised: it goes on from the step size its controller proposed when
#           the previous macro step ended (what GEOS-Chem does with KPP: the last predicted step is kept per
#           grid cell and is the next call's starting step).
#   :first  as :last, but the first trial step is what the controller proposed after the FIRST accepted step
#           of the previous macro step: every macro step starts from a freshly transported state, so the
#           start of the previous one is the nearer guide than its end.
#   :auto   as :last, but the first trial step is the solver library's automatic first step, computed from
#           the state the macro step starts from (two right-hand-side calls; what the MTK paper version does
#           for every cell at every macro step).
#
# Under every rule but :macro the solver's step counter runs on, so its own limit on the number of steps
# (`maxiters`, 1e5 by default: about two weeks of 300 s steps) is lifted.
# --------------------------------------------------------------------------- #
mutable struct DirectSplit{IT, IC}
    it::IT                        # transport solver
    ic::IC                        # chemistry solver
    ubuf::Vector{Float64}         # the end state handed back
    tst::Any                      # the package integrator's stop and save settings: passed on when re-initialising
    sav::Any
    ruleT::Symbol                 # the first-trial-step rule of the transport solver and of the chemistry solver
    ruleC::Symbol
    memT::Float64                 # :first -- what each controller proposed after its first accepted step of the
    memC::Float64                 #           previous macro step (0 = no macro step done yet)
    trace::Union{Nothing, IO}     # one line per accepted inner step, when given
end

"""
    CellNorm(ns)

Error norm for a block system of cells with `ns` states each, laid out cell by cell (`u[(c - 1) * ns + s]`): the
LARGEST of the cells' own root-mean-square values. The solver library's default is one root mean square over the
whole vector, i.e. over all cells at once: a step then passes when the error is within tolerance ON AVERAGE over
the domain, and the many quiet cells (night side, upper levels) hide the few active ones. With `CellNorm` a step
passes only when EVERY cell is within tolerance, which is what a solver that integrates each cell as its own
problem (the MTK paper version, KPP in GEOS-Chem) guarantees.
"""
struct CellNorm
    ns::Int
end
(n::CellNorm)(u::Number, t) = abs(u)
function (n::CellNorm)(u::AbstractArray{T}, t) where {T <: Number}
    ns = n.ns; L = length(u)
    (ns > 0 && L > 0 && L % ns == 0) || return sqrt(sum(abs2, u) / max(L, 1))
    m = zero(real(T))
    @inbounds for c in 0:(L ÷ ns - 1)
        x = zero(real(T))
        @simd for k in 1:ns
            x += abs2(u[c * ns + k])
        end
        m = max(m, x)
    end
    return sqrt(m / ns)
end
(n::CellNorm)(f, u::Number, t) = abs(f(u))
(n::CellNorm)(f, u, t) = n(map(f, u), t)

# One inner solver built as the splitting package builds it for a plain ODE solver (its `_build_child`), with the
# error norm `norm` (`:default` = the library's own). `adaptive = false` is for a fixed-step method: the package
# builds every inner solver with `adaptive = true`, which the solver library refuses for such a method.
function _direct_build(f, u0, t0::Float64, dt::Float64, p, alg, norm; adaptive::Bool = true)
    prob = SciMLBase.ODEProblem(f, collect(float(u0)), (t0, t0 + dt), p)
    kw = (; dt = dt, tstops = (), saveat = (), d_discontinuities = (), save_everystep = false,
          advance_to_tstop = false, adaptive = adaptive, controller = nothing, verbose = OS._inner_verbose(false))
    return norm === :default ? SciMLBase.__init(prob, alg; kw...) :
                               SciMLBase.__init(prob, alg; kw..., internalnorm = norm)
end

"""
    direct_split(f_trans!, fc, u0, t0, p, inner_algs; macro_dt, reltols, abstols, first_dt, chem_norm, trace) -> DirectSplit

Build the two inner solvers as `kept_split` does (through the package) and keep them for `direct_split_step!`.
`chem_norm` (default `nothing` = the package's build untouched): the chemistry solver's error norm; the chemistry
solver is then built here, as the package builds it, with that norm (`:default` = the library's own norm: the
same numbers as the package's build, which is how this build is checked).
`trans_fixed` (default `nothing` = the transport solver of `inner_algs`, untouched): a FIXED-STEP method for the
transport half (the MTK paper version's is SSPRK22). The transport solver is then built here with that method
and takes one step per macro step (per stretch between forcing refreshes), the whole stretch, with no error
estimate and so no rejection; its rule in `first_dt` must be `:macro`. `inner_algs[1]` is then used only for the
package's own build, whose transport solver is dropped.
"""
function direct_split(f_trans!, fc, u0, t0, p, inner_algs; macro_dt::Real, reltols = nothing, abstols = nothing,
                      first_dt::Tuple{Symbol, Symbol} = (:macro, :macro), tune = nothing, chem_norm = nothing,
                      trans_fixed = nothing, trace::Union{Nothing, IO} = nothing)
    all(r -> r in (:macro, :last, :first, :auto), first_dt) ||
        error("first_dt: each rule must be :macro, :last, :first or :auto, got $first_dt")
    (trans_fixed === nothing || first_dt[1] == :macro) ||
        error("direct_split: a fixed-step transport method takes the rule :macro, got $(first_dt[1])")
    ks = kept_split(f_trans!, fc, u0, t0, p, inner_algs; macro_dt = macro_dt, reltols = reltols, abstols = abstols,
                    tune = chem_norm === nothing ? tune : nothing)
    it, ic = ks.integ.child_subintegrators
    if chem_norm !== nothing
        ic = _direct_build(fc, u0, Float64(t0), Float64(macro_dt), p, inner_algs[2], chem_norm)
        for (i, ch) in enumerate((it, ic))
            reltols === nothing || (ch.opts.reltol = reltols[i])
            abstols === nothing || (ch.opts.abstol = abstols[i])
        end
        tune === nothing || tune((it, ic))
    end
    if trans_fixed !== nothing                                # after `tune`, which is written for the chemistry solver
        it = _direct_build(SciMLBase.ODEFunction(f_trans!), u0, Float64(t0), Float64(macro_dt), p, trans_fixed,
                           :default; adaptive = false)
    end
    first_dt[1] == :macro || (it.opts.maxiters = typemax(Int))
    first_dt[2] == :macro || (ic.opts.maxiters = typemax(Int))
    trace === nothing || println(trace, "macro_t0,solver,t,dt,rejected_before,eest,proposed_next")
    return DirectSplit(it, ic, ks.ubuf, ks.integ._tstops, ks.integ._saveat, first_dt[1], first_dt[2], 0.0, 0.0, trace)
end

_direct_ok(ch) = ch.sol.retcode == SciMLBase.ReturnCode.Success || ch.sol.retcode == SciMLBase.ReturnCode.Default

# The package's re-initialisation of one inner solver for a new macro step (its `_subreinit_child!`): the first
# trial step set to the macro step, then the solver's own `reinit!`.
function _direct_restart!(ch, t0::Float64, tf::Float64, tst, sav)
    if ch.dtchangeable
        SciMLBase.set_proposed_dt!(ch, tf - t0)
        ch.dt = tf - t0
    end
    SciMLBase.reinit!(ch; t0 = t0, tf = tf, erase_sol = false, tstops = tst, saveat = sav,
                      reinit_callbacks = true, reinit_retcode = true)
    return nothing
end

# One inner solver over [tcur, tcur + d] from the state `src`; its end state is `ch.u`. `dt0 > 0`: the first
# trial step; `dt0 < 0`: the library's automatic first step from the state just copied in.
# Returns (ok, what the controller proposed after the first accepted step).
function _direct_half!(ch, src::Vector{Float64}, tcur::Float64, d::Float64, dt0::Float64,
                       trace, tag::Char, t0macro::Float64)
    ch.u === src || copyto!(ch.u, src)                       # the package's forward sync ...
    copyto!(ch.uprev, ch.u)
    @static if isdefined(SciMLBase, :derivative_discontinuity!)
        SciMLBase.derivative_discontinuity!(ch, true)
    else
        SciMLBase.u_modified!(ch, true)
    end
    abs(ch.t - tcur) <= 1e-6 || error("direct_split: inner solver at t=$(ch.t), macro step at t=$tcur")
    if dt0 > 0
        SciMLBase.set_proposed_dt!(ch, min(dt0, d))
    elseif dt0 < 0
        SciMLBase.auto_dt_reset!(ch)                         # sets the step and the proposed step
    end
    next_t = ch.t + d                                        # ... and `step!(child, d, true)`, one accepted
    SciMLBase.add_tstop!(ch, next_t)                         # step at a time
    prop = 0.0; isfirst = true
    while ch.t < next_t
        r0 = Int(ch.stats.nreject)
        SciMLBase.step!(ch)
        _direct_ok(ch) || return (false, prop)
        isfirst && (prop = abs(ch.dtpropose); isfirst = false)
        trace === nothing || println(trace, t0macro, ',', tag, ',', ch.t, ',', ch.t - ch.tprev, ',',
                                     Int(ch.stats.nreject) - r0, ',', ch.EEst, ',', ch.dtpropose)
    end
    return (true, prop)
end

"""
    direct_split_step!(ds, u0, tspan; refresh, forcing_tstops, clamp_nonneg)

One call of `lie_trotter_solve` over `tspan` (one macro step) on the two solvers of `ds`. Returns the same
NamedTuple; its `u` is `ds.ubuf` (valid until the next call) when the step succeeded, a copy of the failed state
otherwise. `u0` is never written.
"""
function direct_split_step!(ds::DirectSplit, u0, tspan;
                            refresh = (_t -> nothing), forcing_tstops = Float64[],
                            clamp_nonneg::Bool = true)
    it = ds.it; ic = ds.ic
    t0 = Float64(tspan[1]); tf = Float64(tspan[2])
    ds.ruleT == :macro && _direct_restart!(it, t0, tf, ds.tst, ds.sav)
    ds.ruleC == :macro && _direct_restart!(ic, t0, tf, ds.tst, ds.sav)
    a0T = Int(it.stats.naccept); r0T = Int(it.stats.nreject)
    a0C = Int(ic.stats.naccept); r0C = Int(ic.stats.nreject)
    fstops = Set(round(t; digits = 6) for t in forcing_tstops if t0 + 1e-6 < t <= tf + 1e-6)
    stops  = sort!(unique!(vcat(collect(fstops), Float64[tf])))
    tcur = t0
    nmacro = 0
    ok = true
    src = u0 isa Vector{Float64} ? u0 : collect(float(u0))
    for tnext in stops
        tnext <= tcur + 1e-9 && continue
        d = tnext - tcur
        head = nmacro == 0                                       # the rules act at the start of the macro step
        dT = !head ? 0.0 : ds.ruleT == :first ? ds.memT : ds.ruleT == :auto ? -1.0 : 0.0
        dC = !head ? 0.0 : ds.ruleC == :first ? ds.memC : ds.ruleC == :auto ? -1.0 : 0.0
        ok, pT = _direct_half!(it, src, tcur, d, dT, ds.trace, 'T', t0)
        ok || break
        ok, pC = _direct_half!(ic, it.u, tcur, d, dC, ds.trace, 'C', t0)
        ok || break
        if nmacro == 0
            ds.memT = pT; ds.memC = pC
        end
        clamp_nonneg && (ic.u .= max.(ic.u, 0.0))                # as in lie_trotter_solve
        src = ic.u
        tcur = tnext
        nmacro += 1
        round(tcur; digits = 6) in fstops && refresh(tcur)
    end
    ok && copyto!(ds.ubuf, ic.u)
    return (; u = ok ? ds.ubuf : copy(_direct_ok(it) ? ic.u : it.u),
            retcode = ok ? SciMLBase.ReturnCode.Success : (_direct_ok(it) ? ic.sol.retcode : it.sol.retcode),
            naT = Int(it.stats.naccept) - a0T, nrT = Int(it.stats.nreject) - r0T,
            naC = Int(ic.stats.naccept) - a0C, nrC = Int(ic.stats.nreject) - r0C,
            nmacro = nmacro)
end

"""
    lie_trotter_solve_bisect(f_trans!, fc, u0, tspan, p, inner_algs;
                             macro_dt, min_macro_dt = 9.0, kwargs...)

`lie_trotter_solve`, but a FAILED macro step is retried over two half-intervals
instead of aborting the run. Recurses until the sub-interval would fall below
`min_macro_dt`, then propagates the failure.

WHY THIS EXISTS, and why it is not a clamp. The chemistry dies at the pre-dawn
NO minimum: the inner Rosenbrock23 proposes TRIAL sub-steps that take species
negative, the RHS is evaluated there (rate = k * [negative]) and convergence
collapses. MEASURED on the reproduced 11.33 h failure -- `clamp_nonneg` is INERT
against this (turning it off is bit-identical, and both arms end `nneg=0`),
because a macro-boundary clamp only ever inspects ACCEPTED states and what goes
negative is a trial state inside the step. Only shortening the step can prevent
it, which is what `PositiveDomain`/`isoutofdomain` do -- they reject the step and
retry smaller, they do NOT modify values. Measured: the failing step succeeds at
macro_dt 60 and at 30.

Doing it HERE rather than with the real callback is forced. OrdinaryDiffEq-
OperatorSplitting v0.3.2 accepts a `callback` at both levels and applies it at
NEITHER: the outer integrator stores, initializes and finalizes a CallbackSet but
never applies it in its step loop (no `apply_discrete_callback!` anywhere in the
package), and the leaf builder takes `callback` as a parameter and then omits it
from its `SciMLBase.__init` call. So `callback = PositiveDomain(...)` is silently
IGNORED today -- worse than an error, since it looks like it worked. See
HELPERS.md for the one-line upstream fix and how to validate it.

Bisecting only pays on the steps that actually need it, unlike lowering
`macro_dt` globally (which would cost 5-10x more macro steps across the whole run
to rescue a handful of pre-dawn ones). A retry is not free -- the failed attempt
is wasted work -- but it is bounded by `min_macro_dt`.

Each retry calls `lie_trotter_solve`, which builds a FRESH integrator, so no
failed-integrator state has to be reset. Note the splitting error grows ~linearly
with the interval, so sub-stepping is also the more accurate arm.

LIMITATION -- CALL THIS ONE MACRO STEP AT A TIME. Bisection halves the whole
`tspan`, not the individual macro step that failed, because a failed integrator
cannot be resumed mid-window. `tools/diurnal_run.jl` drives it correctly: it
calls once per macro step with `tspan = (t, tnext)` and `macro_dt = tnext - t`,
so the halved interval IS the failed step. Handed a MULTI-STEP window it is still
correct but wasteful -- it discards every macro step already completed in that
window and redoes them at half `macro_dt`. `run_reseact.jl` passes a whole
`(T0, T_END)` window and is deliberately NOT switched over: its windows are short
(a validation run), and for a long one this would be the wrong shape. Making it
resumable needs the per-step retry to live inside the macro loop, which in turn
needs `reinit!` of a failed split integrator -- or, better, the upstream callback
fix that makes all of this unnecessary (HELPERS.md §3).
"""
function lie_trotter_solve_bisect(f_trans!, fc, u0, tspan, p, inner_algs;
                                  macro_dt, min_macro_dt::Real = 9.0,
                                  on_bisect = (_t0, _tf) -> nothing,
                                  keep::Union{Nothing,Base.RefValue{Any}} = nothing,
                                  direct::Bool = false, first_dt::Tuple{Symbol, Symbol} = (:macro, :macro),
                                  chem_norm = nothing, trans_fixed = nothing,
                                  trace::Union{Nothing, IO} = nothing, kwargs...)
    t0 = Float64(tspan[1]); tf = Float64(tspan[2])
    (trans_fixed === nothing || (keep !== nothing && direct)) ||
        error("lie_trotter_solve_bisect: trans_fixed needs the directly driven solvers (keep and direct = true)")
    # `keep` (a `Ref{Any}(nothing)` the caller holds for the whole run): the FIRST attempt of the step runs on
    # solvers kept between calls (built at the first call: `kept_split`, or with `direct` the two inner solvers
    # driven directly, `direct_split`). A failed attempt is retried over two halves on fresh solvers exactly as
    # before: the recursive calls below pass no `keep`. After a failure the directly driven solvers are dropped
    # and built again at the next call (their clocks and step sizes are those of the failed attempt). The fresh
    # solvers of a retry are the package's own, so a retried step runs with the library's error norm even when
    # `chem_norm` is given, and with the adaptive transport method of `inner_algs` even when `trans_fixed` is
    # given: the caller is told through `on_bisect`.
    if keep === nothing
        r = lie_trotter_solve(f_trans!, fc, u0, (t0, tf), p, inner_algs;
                              macro_dt = macro_dt, kwargs...)
    elseif direct
        keep[] === nothing && (keep[] = direct_split(f_trans!, fc, u0, t0, p, inner_algs; macro_dt = macro_dt,
            reltols = get(kwargs, :reltols, nothing), abstols = get(kwargs, :abstols, nothing),
            tune = get(kwargs, :tune, nothing), first_dt = first_dt, chem_norm = chem_norm,
            trans_fixed = trans_fixed, trace = trace))
        r = direct_split_step!(keep[], u0, (t0, tf);
            refresh = get(kwargs, :refresh, (_t -> nothing)),
            forcing_tstops = get(kwargs, :forcing_tstops, Float64[]),
            clamp_nonneg = get(kwargs, :clamp_nonneg, true))
        _ltg_ok(r) || (keep[] = nothing)
    else
        keep[] === nothing && (keep[] = kept_split(f_trans!, fc, u0, t0, p, inner_algs; macro_dt = macro_dt,
            reltols = get(kwargs, :reltols, nothing), abstols = get(kwargs, :abstols, nothing),
            tune = get(kwargs, :tune, nothing)))
        r = kept_split_step!(keep[], u0, (t0, tf);
            refresh = get(kwargs, :refresh, (_t -> nothing)),
            forcing_tstops = get(kwargs, :forcing_tstops, Float64[]),
            clamp_nonneg = get(kwargs, :clamp_nonneg, true))
    end
    (_ltg_ok(r) || (tf - t0) <= min_macro_dt + 1e-9) && return r
    tm = 0.5 * (t0 + tf)
    on_bisect(t0, tf)
    half = min(Float64(macro_dt), tm - t0)
    r1 = lie_trotter_solve_bisect(f_trans!, fc, u0, (t0, tm), p, inner_algs;
                                  macro_dt = half, min_macro_dt, on_bisect, kwargs...)
    _ltg_ok(r1) || return r1
    r2 = lie_trotter_solve_bisect(f_trans!, fc, r1.u, (tm, tf), p, inner_algs;
                                  macro_dt = min(Float64(macro_dt), tf - tm),
                                  min_macro_dt, on_bisect, kwargs...)
    _ltg_ok(r2) || return r2
    # Counts are summed across the halves; the wasted failed attempt is NOT
    # subtracted, so naC reflects the true work done.
    return (; u = r2.u, retcode = r2.retcode,
            naT = r1.naT + r2.naT, nrT = r1.nrT + r2.nrT,
            naC = r1.naC + r2.naC, nrC = r1.nrC + r2.nrC,
            nmacro = r1.nmacro + r2.nmacro)
end

end # module OpSplit
using .OpSplit: lie_trotter_solve, lie_trotter_solve_bisect
