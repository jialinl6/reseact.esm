# Shared glue for the operator-split / IMEX Stage-C runs.
#
# The reseact model is TOO STIFF for a monolithic dense solve (4459 states => a
# dense finite-difference Jacobian is O(N) RHS evals + O(N^3) LU per step). The
# fix is operator splitting: the PDE (transport) terms and the pointwise
# (chemistry) terms go to two sub-systems that share ONE state vector, so
#   f_full(u) = f_transport(u) + f_chemistry(u)   (exactly).
# Transport is non-stiff => an explicit SSP-RK solver; chemistry is stiff but
# BLOCK-DIAGONAL (each grid cell's chemistry couples only its own species) => an
# implicit solver whose Jacobian is a BlockDiagonal (343 blocks of 13x13).
#
# The split itself is EarthSciASTSplitter's `split_system` with the
# `stencil_vs_pointwise` rule (a term is transport iff it carries a `makearray`
# stencil). The forcing (GEOS-FP winds/T/pressure) is wired exactly as
# `EarthSciAST.esm_problem` does — both parts are built over the SAME live forcing
# buffers so one refresh callback drives both.

using EarthSciAST
using EarthSciASTSplitter
using EarthSciASTSplitter: split_system, stencil_vs_pointwise, spatially_coupled,
                           contains_op, references
using EarthSciIO, JSON3, Dates
const EA = EarthSciAST
# EarthSciAST 0.11+ dropped `_provider_const_field` (a one-line wrapper of `_sample_field`, which remains): the
# runner and tools call it at every forcing refresh, so define the same thing where it is missing.
isdefined(EA, :_provider_const_field) ||
    @eval EA _provider_const_field(sample, var::AbstractString) = Array{Float64}(_sample_field(sample, String(var)))

# --------------------------------------------------------------------------- #
# 0. The splitting rule: stencil_vs_pointwise, but following OBSERVEDS.
#
# `stencil_vs_pointwise` asks a purely SYNTACTIC question of each additive term:
# does the term itself contain a materialized `makearray`? That is exactly right
# for a term spelled `D(Mx, wrt: lon)`, which lowers to one in place. It is wrong
# for a term spelled as a bare reference to an OBSERVED that is itself a stencil.
# The term is then just a name, the rule sees no makearray, and the term lands in
# the POINTWISE half.
#
# The air-mass equation is exactly that case. Written
#     dm/dt = -(divh_fix + D(Mz, wrt: lev))
# the splitter distributes over the `+` and sends `-D(Mz,lev)` to transport and
# `-divh_fix` to CHEMISTRY -- so the horizontal mass divergence gets evaluated at
# every Rosenbrock stage of the stiff solve (part 2's compile_calls went 1.7e3 ->
# 9.7e4), and no single part's RHS is the air-mass tendency any more, which makes
# the continuity diagnostic in tools/continuity_residual.jl silently measure half
# an equation.
#
# It is not a CORRECTNESS bug -- Lie-Trotter integrates f1+f2 and the term is pure
# forcing (Mx/My/Mz/dp all come from GEOS-FP, not from the state, so its Jacobian
# contribution is exactly zero and the block-diagonal chemistry Jacobian stays
# exact) -- but it is the wrong operator, and it costs.
#
# So: mark an observed as "stencil-valued" if its own definition contains a
# makearray, transitively through the observeds it reads, and treat any term that
# references one as transport. Aggregates list their array operands in `args`, so
# the shipped `references` walk (args-only) sees the dependency edges. The result
# reduces to `stencil_vs_pointwise` on a system whose observeds are all pointwise.
# esm 1.0.0 removed `ModelVariable.expression`: an observed unknown's definition
# now lives in the system's `equations`, as the equation whose LHS is the bare
# variable (esm-spec 6.3.1, EarthSciAST.observed_definitions). This is the same
# lookup for a FlattenedSystem, which has no `Model` to hand to that API.
function _obs_defs(flat)
    defs = Dict{String,Any}()
    for eq in flat.equations
        eq.lhs isa EA.VarExpr || continue
        n = String(eq.lhs.name)
        haskey(flat.observed_variables, n) || continue
        haskey(defs, n) || (defs[n] = eq.rhs)
    end
    return defs
end

function stencil_following_rule(flat)
    obs = flat.observed_variables
    obsdefs = _obs_defs(flat)
    # Names an expression reads, collected once per observed (the same args-only
    # walk `references` does, inverted so the dependency scan is O(E) not O(E*V)).
    function readnames!(acc::Set{String}, e)
        e isa EA.VarExpr && (push!(acc, e.name); return acc)
        e isa EA.OpExpr && for a in e.args; readnames!(acc, a); end
        return acc
    end
    deps = Dict{String,Set{String}}()
    direct = Dict{String,Bool}()
    # An aggregate that CONTRACTS a spatial axis -- an index that appears in
    # `ranges` but not in `output_idx`, drawn from lon/lat/lev -- couples cells
    # just as surely as a stencil does, and carries no `makearray` to advertise
    # it. A column integral is the case in hand: the GEOS-Chem PBL mean
    # sum_k dp_k f_k q_k / sum_k dp_k f_k reduces [lon,lat,lev] to [lon,lat] out
    # of purely pointwise operands. Left unmarked it goes to the CHEMISTRY half,
    # whose whole premise is that each cell's block is independent -- so a term
    # reaching down the column would silently violate the block-diagonal Jacobian
    # rather than fail loudly.
    function contracts_space(e)::Bool
        e isa EA.OpExpr || return false
        # `faq` is the esm 1.1.0 spelling, and `EA.load_path` normalizes the
        # pre-1.1.0 `aggregate` alias on load — so by the time this detector runs
        # there is no `aggregate` node left to match, and matching one made the
        # test never fire (the misrouting the note above warns about).
        if e.op == "faq" && e.ranges !== nothing
            outs = Set{String}(string(x) for x in something(e.output_idx, Any[]))
            for (nm, spec) in e.ranges
                nm in outs && continue
                # After `EA.load_path` a range spec is an `IndexSetRef` STRUCT, not the
                # `{"from": ...}` dict of the JSON source. Reading it as a dict
                # silently yields `nothing`, so the test never fires and the term
                # is misrouted with no error -- which is exactly what happened.
                src = spec isa EA.IndexSetRef ? spec.from :
                      spec isa AbstractDict ? get(spec, "from", nothing) : nothing
                src in ("lon", "lat", "lev") && return true
            end
        end
        return any(contracts_space, e.args) ||
               (e.expr_body !== nothing && contracts_space(e.expr_body))
    end
    for (n, v) in obs
        e = get(obsdefs, String(n), nothing)
        direct[n] = e !== nothing && (contains_op(e, "makearray") || contracts_space(e))
        deps[n] = e === nothing ? Set{String}() : readnames!(Set{String}(), e)
    end
    memo = Dict{String,Bool}()
    function is_stencil(name::AbstractString)::Bool
        haskey(memo, name) && return memo[name]
        haskey(direct, name) || return false
        memo[name] = false                                  # cycle guard
        r = direct[name] || any(d -> d != name && is_stencil(d), deps[name])
        memo[name] = r
        return r
    end
    stencil_obs = Set{String}(n for n in keys(obs) if is_stencil(n))
    # An UNLOWERED SPATIAL DERIVATIVE is a stencil by definition, and at split
    # time it is still spelled `D(..., wrt = lon|lat|lev)` -- the rewrite rules
    # have not run yet, so it carries no `makearray` and reads no stencil-valued
    # observed. The three advection terms only reach transport because they
    # happen to reference Mx/My/Mz, which ARE stencil-valued; a term whose
    # operands are all pointwise slips through.
    #
    # That is exactly what vertical mixing looks like: D(Kz_rho*D(q,lev),lev)
    # reads only Kz_rho and rho_c, both plain pointwise aggregates. It was posted
    # to the CHEMISTRY half, which carries no lev stencil rules, so the `D` never
    # lowered and the build died with `unlowered_operator` -- in part 2, which is
    # the tell. Checking for the operator itself is both more direct and more
    # general than following operand provenance.
    has_spatial_D(e) = e isa EA.OpExpr &&
        ((e.op == "D" && e.wrt !== nothing && e.wrt in ("lon", "lat", "lev")) ||
         any(has_spatial_D, e.args))
    return function (term, ctx)
        (contains_op(term, "makearray") || spatially_coupled(term, ctx) ||
         has_spatial_D(term) || references(term, stencil_obs)) ? 1 : 2
    end
end

# --------------------------------------------------------------------------- #
# 1. Split the reseact document into [transport, chemistry] run docs.
#    Replicates EarthSciAST._prepare_run_doc(preserve_refs=true) up to the
#    transformed FlattenedSystem, then splits and re-emits each part.
#    `return_parts = true` returns `(docs, parts)`: `parts` is split_system's
#    FlattenedSystem output, which the band program (tools/rx_band_program.jl)
#    is built from -- it needs the part, not its re-emitted document.
#    With RESEACT_CACHE_DIR set, `(docs, parts)` come from the setup cache
#    (setup_cache.jl) when it holds them, for the default rule only (a custom
#    `rule` is a function, which the key cannot capture).
# --------------------------------------------------------------------------- #
include(joinpath(@__DIR__, "setup_cache.jl"))

function prepare_split_docs(model_path; rule = nothing, nparts = 2,
                            preserve_refs::Bool = true,
                            metaparameters::AbstractDict = Dict{String,Int}(),
                            return_parts::Bool = false, say = println)
    cache = rule === nothing ?
        setup_cache("model preparation", model_path, metaparameters;
                    extra = (; nparts, preserve_refs), say = say) : nothing
    docs, parts = setup_cached(cache) do
        file = isempty(metaparameters) ? EA.load_path(model_path) :
               EA.load_path(model_path; metaparameters = metaparameters)
        flat = EA.flatten(file)                            # carries refs by default now (tier at build)
        preserve_refs || (flat = EA.expand_flattened_refs(flat))
        pre  = EA.algebraic_states_to_observeds(flat)
        flat = EA.promote_downstream_shapes(pre)
        promoted = EA.promoted_array_names(pre, flat)     # scalar chains lifted to the grid
        r = rule === nothing ? stencil_following_rule(flat) : rule
        ps = split_system(flat, r; nparts = nparts)       # [transport, chemistry]
        ([index_promoted_refs_by_loop!(EA.flattened_to_esm(p), promoted) for p in ps], ps)
    end
    # RESEACT_PRUNE_UNREAD = "" (default: nothing is pruned) | a name prefix, e.g. "FJColumn."
    # Every split part carries EVERY observed definition of the model. A part whose state equations read none of a
    # component's fields (the transport part and the column photolysis) still builds that component's recurrences
    # ("materialized whether or not anything reads it", EarthSciAST build.jl) while leaving their unread inputs
    # inline, and an inlined input cannot be resolved inside a sweep body: the build stops with
    # E_TREEWALK_UNSUPPORTED_RECURRENCE. With a prefix set, the observeds with that prefix that no state equation
    # of a part reaches are removed from that part's document before it is built.
    prefix = get(ENV, "RESEACT_PRUNE_UNREAD", "")
    isempty(prefix) || foreach(d -> prune_unread_observeds!(d, prefix; say = say), docs)
    return return_parts ? (docs, parts) : docs
end

"""
    prune_unread_observeds!(doc, prefix; say = println) -> doc

Remove from the emitted part document `doc` the observed definitions (and their variable entries) whose name starts
with `prefix` and that no state equation reaches through the observed definitions. See RESEACT_PRUNE_UNREAD.
"""
function prune_unread_observeds!(doc::AbstractDict, prefix::AbstractString; say = println)
    M = doc["models"]["Flattened"]
    function names!(acc::Vector{String}, e)
        if e isa AbstractString
            push!(acc, e)
        elseif e isa AbstractDict
            for (_, v) in e; names!(acc, v); end            # every field: args, expr, filter, ranges, bindings, ...
        elseif e isa AbstractVector
            for a in e; names!(acc, a); end
        end
        return acc
    end
    obsdef = Dict{String,Any}(); stack = String[]
    for eq in M["equations"]
        l = get(eq, "lhs", nothing)
        if l isa AbstractString
            haskey(obsdef, l) || (obsdef[l] = eq["rhs"])
        else
            names!(stack, eq)
        end
    end
    for (k, v) in M                                          # anything else in the model block that holds expressions
        k in ("equations", "variables") || names!(stack, v)
    end
    need = Set{String}()
    while !isempty(stack)
        n = pop!(stack)
        n in need && continue
        push!(need, n)
        haskey(obsdef, n) && names!(stack, obsdef[n])
    end
    drop = Set{String}(l for l in keys(obsdef) if startswith(l, prefix) && !(l in need))
    isempty(drop) && return doc
    filter!(eq -> !(get(eq, "lhs", nothing) isa AbstractString && eq["lhs"] in drop), M["equations"])
    for l in drop; delete!(M["variables"], l); end
    say("    pruned $(length(drop)) unread observeds with prefix \"$prefix\" from a split part ($(length(obsdef) - length(drop)) observeds left)")
    return doc
end

# --------------------------------------------------------------------------- #
# 1b. Gather-ify bare references to shape-PROMOTED variables inside equations
#     that were ALREADY array-shaped before the promotion.
#
# `promote_downstream_shapes` lifts a scalar 0-D physics chain fed by array
# sources into the grid shape (FastJX: lat/lon/T/P come in as [lon,lat,lev], so
# every j-rate becomes [lon,lat,lev]). It rewrites each promoted variable's OWN
# defining equation into an `arrayop` with its leaves indexed — but it leaves its
# CONSUMERS alone, and returns the promoted-name set for the caller to finish the
# job (`promoted_array_names` -> `index_promoted_refs!`, its documented companion).
#
# For reseact the consumers that matter are the pointwise-lifted species ODEs.
# Those were array-ified earlier, inside `flatten`'s pointwise lift, which indexes
# only the operands that carried a shape AT THAT MOMENT — the promotion has not
# run yet, so `FastJX.j_NO2` is still scalar there and survives as a bare name
# inside a per-cell `aggregate` body. The evaluator then fails to bind it
# (E_TREEWALK_UNBOUND_VARIABLE: FastJX.j_NO2) because an array has no scalar slot.
#
# `index_promoted_refs!` takes ONE `spatial_loops` list, but our equations do not
# share one: the lifted species ODEs iterate the lift's `["i","j","k"]` while a
# promoted definition's own `arrayop` iterates `["_p0","_p1","_p2"]`. So drive it
# per equation with that equation's own `output_idx`, which is exactly the loop
# context its body is evaluated in. Scalar equations (no `output_idx`) are skipped:
# nothing there can legally reference an array bare.
#
# Belongs upstream — `promote_downstream_shapes` knows the promoted set and the
# consumer equations' loop names, so it could close this itself (and `simulate`
# would then get it for free; today it has the same hole).
function index_promoted_refs_by_loop!(doc::AbstractDict, promoted)
    isempty(promoted) && return doc
    models = get(doc, "models", nothing)
    models isa AbstractDict || return doc
    for (_, m) in models
        eqs = get(m, "equations", nothing)
        eqs isa AbstractVector || continue
        for eq in eqs
            rhs = get(eq, "rhs", nothing)
            rhs isa AbstractDict || continue
            oi = get(rhs, "output_idx", nothing)
            oi isa AbstractVector || continue
            # All-symbolic output_idx only. A literal `1` entry (esm-spec §4.3.1
            # singleton dim) has no loop name, so dropping it would emit a gather
            # of the wrong rank -- skip the equation rather than mis-index it.
            all(x -> x isa AbstractString, oi) || continue
            loops = String[String(x) for x in oi]
            isempty(loops) && continue
            # One-equation view; `index_promoted_refs!` mutates eq["rhs"] in place.
            EA.index_promoted_refs!(
                Dict{String,Any}("models" => Dict{String,Any}(
                    "_" => Dict{String,Any}("equations" => Any[eq]))),
                promoted; spatial_loops = loops)
        end
    end
    return doc
end

# --------------------------------------------------------------------------- #
# 2. The GEOS-FP forcing chain (identical to run_c1.jl / Stage A).
#
# `ndays` is how many DAILY GEOS-FP files the cadence spans. GEOS-FP publishes
# one file per collection per day, so a run longer than a day needs more than
# one, and the provider gets a `t -> url` resolver instead of a fixed string:
# every tick names the day it falls in and EarthSciIO locates the record INSIDE
# that day's file (`_file_record`; before that existed, tick 9 of a 3-hourly
# cadence asked an 8-record file for record 9 and threw).
#
# Size the span from the RUN, not the window: the last tick's bracket wants a
# SUCCESSOR, and if there is none the bracket degenerates to [last, last] and
# the forcing silently freezes for the rest of the run. `ndays` must therefore
# cover the run end plus one more tick -- `forcing_days_for` does that.
#
# Model time is seconds since EPOCH_DATE 00:00Z, so day d is EPOCH_DATE + d.
# The .esm carries the epoch as the parameters Transport3D.t_ref (which FastJX's
# solar position and the deposition season read as t + t_ref) and
# NEIRegrid.t_ref; `check_epoch` below stops a build whose two values are not
# EPOCH_DATE.
#
# 2016, not 2013, so the meteorology year matches the NEI2016 emissions
# inventory -- there is only one year of NEI, and running 2016 emissions under
# 2013 weather would be a silent inconsistency of exactly the kind the
# LON0/LAT0-vs-lon0_deg seam was made to prevent.
#
# RESEACT_EPOCH (yyyy-mm-dd, default 2016-01-01) is the ONE setting for the
# epoch. It picks the GEOS-FP day files and the NEI month here, and
# `reseact_forcing` hands the same instant to the model as the overrides
# Transport3D.t_ref and NEIRegrid.t_ref, so the weather, the emission month, the
# sun angle, the deposition season and the emission calendar cannot disagree.
# The .esm defaults (2016-01-01) are what the default reproduces.
# --------------------------------------------------------------------------- #
const EPOCH_DATE = Dates.Date(get(ENV, "RESEACT_EPOCH", "2016-01-01"))
"""The epoch as Unix seconds: the value of the model's two `t_ref` parameters."""
epoch_unix() = Dates.datetime2unix(Dates.DateTime(EPOCH_DATE))

"""
    check_epoch(overrides)

Stop unless the model clock a build is about to receive is `EPOCH_DATE`, then
print the epoch. `overrides` is the parameter-override dictionary of the build; a
missing `t_ref` means the .esm default (2016-01-01). Without this, a runner that
drops `reseact_forcing(...).parameters` reads the day files and NEI month of
`RESEACT_EPOCH` under a January sun and emission calendar, and nothing fails.
"""
function check_epoch(overrides::AbstractDict)
    for k in ("Transport3D.t_ref", "NEIRegrid.t_ref")
        v = Float64(get(overrides, k, 1451606400.0))
        v == epoch_unix() || throw(ArgumentError(
            "$k = $v, but the epoch (RESEACT_EPOCH) is $EPOCH_DATE = $(epoch_unix()); " *
            "pass reseact_forcing(...).parameters to the build"))
    end
    println("EPOCH ", EPOCH_DATE, "  model clock t_ref = ", Int64(epoch_unix()),
            " s (Transport3D.t_ref, NEIRegrid.t_ref)")
    flush(stdout)
    return nothing
end

# The resolution table lives in its own dependency-free file so that
# run_reseact_adjoint.jl -- a LAUNCHER, which must know the CONUS index box for
# the chosen resolution before it includes any driver -- can read the same rows
# without pulling EarthSciAST and the rest of this file's `using` list into the
# launcher process.
include(joinpath(@__DIR__, "geosfp_grids.jl"))

"""Daily GEOS-FP files needed to cover `[t0, tf]` in model seconds, including
the one extra day the last bracket's successor may land in."""
forcing_days_for(t0, tf) = Int(floor(tf / 86400)) + 2

function reseact_forcing(dir; ndays::Integer = 1, res::AbstractString = "4x5",
                         nei_sector::AbstractString = "mrggrid_withbeis_withrwc",
                         t0::Union{Real,Nothing} = nothing, tf::Union{Real,Nothing} = nothing)
    ndays >= 1 || throw(ArgumentError("ndays must be >= 1, got $ndays"))
    g = geosfp_grid(res)
    cache = EarthSciIO.Cache()
    # RESEACT_GEOSFP_ROOT: where the GEOS_<grid>/GEOS_FP/yyyy/mm/ day files are
    # read from. Default = the public archive. A grid that exists only on local
    # disk (0.5x0.625_NA) is read with a file:// root; EarthSciIO copies each file
    # into its cache on the first (online) read like any other source.
    root = rstrip(get(ENV, "RESEACT_GEOSFP_ROOT",
                      "https://geos-chem.s3-us-west-2.amazonaws.com"), '/')
    function url(coll, t)
        d = EPOCH_DATE + Dates.Day(floor(Int, t / 86400))
        return string(root, "/", g.dir, "/GEOS_FP/",
                      Dates.format(d, "yyyy/mm"), "/GEOSFP.", Dates.format(d, "yyyymmdd"),
                      ".", coll, ".", g.suffix, ".nc")
    end
    # `n` is the record count PER DAY; the cadence repeats it for each day.
    mk(coll, var, phase, dt, n) = EarthSciIO.discrete_provider(
        cache, t -> url(coll, t), [phase + dt * k for k in 0:(n * ndays - 1)];
        format = "netcdf", variables = [var], time_dim = "time", records_per_sample = 2)
    providers = Dict(
        "GEOSFP.PS"       => mk("I3", "PS", 0.0, 10800.0, 8),
        "GEOSFP.U"     => mk("A3dyn", "U", 5400.0, 10800.0, 8),
        "GEOSFP.V"     => mk("A3dyn", "V", 5400.0, 10800.0, 8),
        "GEOSFP.OMEGA" => mk("A3dyn", "OMEGA", 5400.0, 10800.0, 8),
        "GEOSFP.PBLH"     => mk("A1", "PBLH", 1800.0, 3600.0, 24),
        "GEOSFP.T"        => mk("I3", "T", 0.0, 10800.0, 8),
        # Specific humidity at the level and at 2 m, plus the 2 m temperature: the
        # first-level midpoint height Zagl (DryDepositionGas.z) uses the mean of the
        # level and 2 m virtual temperatures, as DepositionMTK.jl's
        # first_level_midpoint_height does.
        "GEOSFP.QV"       => mk("I3", "QV", 0.0, 10800.0, 8),
        "GEOSFP.T2M"      => mk("A1", "T2M", 1800.0, 3600.0, 24),
        "GEOSFP.QV2M"     => mk("A1", "QV2M", 1800.0, 3600.0, 24),
        # Relative humidity, A3dyn collection/cadence (NOT I3 -- so it blends with
        # w_A3). Feeds Transport3D.H2Oc -> FastJX.H2O and SuperFast.H2O. RH is what
        # the reference uses: GasChem.jl ext/EarthSciDataExt.jl derives H2O from
        # `water_concentration_ppb(g.A3dyn_RH, g.P, g.I3_T)` for BOTH systems.
        "GEOSFP.RH"    => mk("A3dyn", "RH", 5400.0, 10800.0, 8),
        # --- deposition drivers -------------------------------------------------
        # Wesley (1989) dry deposition + EMEP wet deposition, wired as
        # AtmosphericDeposition.jl ext/EarthSciDataExt.jl does:
        #   dry: Ts<-A1.TS, z0<-A1.Z0M, u_star<-A1.USTAR, G<-A1.SWGDN,
        #        L<-MoninObhukov(rho,TS,USTAR,A1.HFLUX), rho_A<-P/(R T) MW_air,
        #        del_P<-first_level_pressure_thickness(PS),
        #        z<-first_level_midpoint_height(PS,T,QV,T2M,QV2M)
        #   wet: cloudFrac<-A3cld.CLOUD, qrain<-(A3mstE.PFLCU+PFLLSAN)/Vdr/rho_air
        "GEOSFP.TS"       => mk("A1", "TS", 1800.0, 3600.0, 24),
        "GEOSFP.Z0M"      => mk("A1", "Z0M", 1800.0, 3600.0, 24),
        "GEOSFP.USTAR"    => mk("A1", "USTAR", 1800.0, 3600.0, 24),
        "GEOSFP.SWGDN"    => mk("A1", "SWGDN", 1800.0, 3600.0, 24),
        "GEOSFP.HFLUX"    => mk("A1", "HFLUX", 1800.0, 3600.0, 24),
        "GEOSFP.CLOUD" => mk("A3cld", "CLOUD", 5400.0, 10800.0, 8),
        "GEOSFP.PFLCU"   => mk("A3mstE", "PFLCU", 5400.0, 10800.0, 8),
        "GEOSFP.PFLLSAN" => mk("A3mstE", "PFLLSAN", 5400.0, 10800.0, 8),
        # The cloud fields and the total ozone of the column photolysis component FJColumn
        # (reseact_fjreal_*.esm), same pattern as CLOUD.
        "GEOSFP.QL"     => mk("A3cld", "QL", 5400.0, 10800.0, 8),
        "GEOSFP.QI"     => mk("A3cld", "QI", 5400.0, 10800.0, 8),
        "GEOSFP.TAUCLW" => mk("A3cld", "TAUCLW", 5400.0, 10800.0, 8),
        "GEOSFP.TAUCLI" => mk("A3cld", "TAUCLI", 5400.0, 10800.0, 8),
        "GEOSFP.TO3"    => mk("A1", "TO3", 1800.0, 3600.0, 24))
    # These five fields are read only by a model that mounts the column photolysis component. RESEACT_FJ_COLUMN=1
    # keeps them; without it they are not provided, so a run of the base model (table Fast-JX) builds exactly as
    # it did before the column version existed.
    if get(ENV, "RESEACT_FJ_COLUMN", "0") != "1"
        for k in ("GEOSFP.QL", "GEOSFP.QI", "GEOSFP.TAUCLW", "GEOSFP.TAUCLI", "GEOSFP.TO3")
            delete!(providers, k)
        end
    end
    # RESEACT_GEOSFP_A3CLD_EXTRA: further fields of the A3cld collection given a reader, comma separated, e.g.
    # "QL" for a document that reads cloud liquid water (default: none, nothing changes). With the column version
    # on, QL is already provided above; naming it here again sets the same reader.
    for v in split(get(ENV, "RESEACT_GEOSFP_A3CLD_EXTRA", ""), ','; keepempty = false)
        providers["GEOSFP." * String(strip(v))] = mk("A3cld", String(strip(v)), 5400.0, 10800.0, 8)
    end
    params = Dict(
        "GEOSFP.t_interp_ref_I3" => 0.0, "GEOSFP.dt_interp_I3" => 10800.0,
        "GEOSFP.t_interp_ref_A3" => 5400.0, "GEOSFP.dt_interp_A3" => 10800.0,
        "GEOSFP.t_interp_ref_A1" => 1800.0, "GEOSFP.dt_interp_A1" => 3600.0,
        # The model's clock: t + t_ref is UTC. Both come from EPOCH_DATE, the
        # date the day files and the NEI month above are picked from.
        "Transport3D.t_ref" => epoch_unix(), "NEIRegrid.t_ref" => epoch_unix())
    # --- NEI2016 emissions ---------------------------------------------------
    # CONST, not discrete, and that is a design decision worth stating.
    #
    # The inventory changes once a MONTH, but the regrid that carries it onto the
    # model grid is a sum over ~137k source cells per target cell. As a live
    # (discrete) parameter that sum would be per-step RHS IR -- the Mz situation
    # again, ~1M nodes of it. As CONST data the whole chain (reproject, clip,
    # weight, apply) collapses at build time into a 91-element array and the RHS
    # never sees the source grid at all. Nothing physical is lost: every
    # sub-monthly signal -- diurnal, day-of-week, days-in-month -- stays live on
    # the target grid in NEIRegrid, where it is 91 evaluations, not 137,241.
    #
    # The price is that ONE month's map is frozen for the whole run, so a run
    # that crosses a month boundary would silently use the wrong month for its
    # tail. Refuse that rather than allow it.
    #
    # RESEACT_NEI_MONTH (1..12) names the emission month on its own. Unset, it is
    # the epoch's month and the check below is the old one: epoch + `ndays` (the
    # weather days, two more than the run needs) must stay inside the month. Set,
    # the clock (the epoch) is free of the emission month: an epoch on the last
    # day of the previous month lets a run start at 00:00Z on the 1st, which an
    # epoch on the 1st cannot (its first weather record is 01:30Z). The check is
    # then on the run itself when the caller passes its window `t0`, `tf` (model
    # seconds): start and end inside the emission month, the end allowed ON the
    # first instant of the next month. A caller that passes no window with the
    # month set (a download tool) is not checked.
    nei_env = get(ENV, "RESEACT_NEI_MONTH", "")
    nei_m = isempty(nei_env) ? Dates.month(EPOCH_DATE) : parse(Int, nei_env)
    1 <= nei_m <= 12 || throw(ArgumentError("RESEACT_NEI_MONTH must be 1..12, got $nei_env"))
    if t0 !== nothing && tf !== nothing && !isempty(nei_env)
        a = Dates.DateTime(EPOCH_DATE) + Dates.Second(round(Int, t0))
        b = Dates.DateTime(EPOCH_DATE) + Dates.Second(round(Int, tf))
        lo = Dates.DateTime(Dates.year(a), nei_m, 1); hi = lo + Dates.Month(1)
        (lo <= a && a < b && b <= hi) || throw(ArgumentError(
            "the run $a .. $b is not inside the emission month RESEACT_NEI_MONTH=" *
            "$nei_m ($lo .. $hi); the NEI2016 emissions map is regridded ONCE at " *
            "build time from a single monthly file. Run one segment per month."))
        println("NEI month ", nei_m, " (RESEACT_NEI_MONTH); run ", a, " .. ", b, " lies inside it")
    elseif isempty(nei_env)
        t_end = EPOCH_DATE + Dates.Day(ndays)
        Dates.month(t_end) == Dates.month(EPOCH_DATE) &&
            Dates.year(t_end) == Dates.year(EPOCH_DATE) || throw(ArgumentError(
                "ndays=$ndays runs from $EPOCH_DATE to $t_end, crossing a month " *
                "boundary; the NEI2016 emissions map is regridded ONCE at build " *
                "time from a single monthly file and would be stale after the " *
                "boundary. Shorten the run, set RESEACT_NEI_MONTH and run one " *
                "segment per month, or make the F_* providers discrete " *
                "with monthly ticks and re-measure the RHS IR cost first."))
    else
        println("NEI month ", nei_m, " (RESEACT_NEI_MONTH); no run window given, not checked")
    end
    nei_url = string("https://gaftp.epa.gov/Air/emismod/2016/v1/gridded/",
                     "monthly_netCDF/2016fh_16j_", nei_sector, "_12US1_month_",
                     lpad(nei_m, 2, '0'), ".ncf")
    # NEI species -> the chemistry's counterpart is resolved in the .esm; here we
    # only name the ones the coupling needs. Default: the five of the SuperFast
    # document (FORM feeds SuperFast.CH2O).
    # RESEACT_NEI_SPECIES: the inventory species of the merged file given a reader, comma separated.
    # RESEACT_NEI_ELEVATED: the same for each sector file, "ptegu:NO,NO2;othpt:NO,..." (a sector not named gets
    # none); unset = the merged file's list in all six sectors, as before.
    nei_species = String.(strip.(split(get(ENV, "RESEACT_NEI_SPECIES", "NO,NO2,CO,ISOP,FORM"), ','; keepempty = false)))
    nei_elev_env = get(ENV, "RESEACT_NEI_ELEVATED", "")
    nei_elev = Dict{String, Vector{String}}()
    for part in split(nei_elev_env, ';'; keepempty = false)
        kv = split(part, ':')
        length(kv) == 2 || throw(ArgumentError("RESEACT_NEI_ELEVATED: cannot read '$part' (want sector:SP,SP)"))
        nei_elev[String(strip(kv[1]))] = String.(strip.(split(kv[2], ','; keepempty = false)))
    end
    for sp in nei_species
        providers["NEI2016Emis.flux_$sp"] = EarthSciIO.const_provider(
            cache, nei_url; format = "netcdf", variables = [sp])
    end
    # The six inline point sectors (NEI2016Elevated, EarthSciModels
    # nei2016_elevated.esm), same grid and units as the merged file. NEIRegrid
    # adds emln_othpt to the surface layer and spreads the other five over the
    # column by GEOS-Chem's vertical profiles.
    for (sector, short) in (("emln_ptegu", "ptegu"), ("emln_ptnonipm", "ptnonipm"),
                            ("emln_pt_oilgas", "pt_oilgas"), ("emln_othpt", "othpt"),
                            ("emln_cmv_c3_12", "cmv_c3"), ("emln_cmv_c1c2_12", "cmv_c1c2"))
        url_s = replace(nei_url, nei_sector => sector)
        for sp in (isempty(nei_elev_env) ? nei_species : get(nei_elev, short, String[]))
            providers["NEI2016Elevated.flux_$(sp)_$short"] = EarthSciIO.const_provider(
                cache, url_s; format = "netcdf", variables = [sp])
        end
    end

    # --- Wesely land use ------------------------------------------------------
    # The 0.05 deg MODIS class percentages of EarthSciModels wesely_landuse.esm,
    # one class per provider. CONST, for the same reason the NEI map is: the
    # area-average onto the model grid (LandUseRemap) folds to a [lon, lat]
    # array at build time. The class axis is selected with `indices` (EarthSciIO
    # does not take the spec's `fixed`), which keeps it as a length-1 axis.
    lu_url = "https://raw.githubusercontent.com/jialinl6/DepositionMTK.jl/" *
             "cbe7d7db0a86bd6945f6b06d1fdc8274399b33de/data/landuse_wesely_conus_0p05.nc"
    for (c, name) in enumerate(("urban", "agricultural", "range", "deciduous", "coniferous",
                                "mixedforest", "water", "barren", "wetland", "rangeag",
                                "rockyshrubs"))
        providers["WeselyLandUse.f_$name"] = EarthSciIO.const_provider(
            cache, lu_url; format = "netcdf", variables = ["percent"],
            reader_kwargs = Dict{Symbol,Any}(
                :select => Dict("axes" => Any[Dict("indices" => [c - 1]), "all", "all"])))
    end

    # --- The two monthly climatologies of the column photolysis (FJClim) ------------------------------------
    # The UV surface albedo and the ozone profile shape are the only inputs of FJColumn that GEOS-FP does not
    # carry. A document that mounts the loader FJClim (EarthSciModels earthsci_data/fjclim.esm) gets them as
    # TIME-DEPENDENT data that FOLLOW THE MODEL DATE, as the loader file declares them: one file per calendar
    # month, one record, held through its month. The refresh times are the month starts from the epoch's month
    # to the month of the last weather day, in model seconds (the first is <= 0). No setting chooses the month,
    # so photolysis and weather cannot disagree. The files are at the fields' source resolution (the component
    # averages onto the model grid), one per month for every grid, and lie beside the loader
    # (`earthsci_data/fjclim/`); RESEACT_FJ_CLIM_DIR names another folder.
    # Time-dependent on purpose, also for the build: such fields are live buffers, so the component's averaging
    # arrays become caches filled once per refresh. Bound as constants (the first form of this block), the
    # compiler copied the whole averaging sum into every reader of the albedo: the chemistry part then built in
    # 1,310 s against 103 s (4 x 5, measured 11 Dec 2026).
    # A document with ONE month's numbers written into the component (the earlier form) is refused when that
    # month is not the run's.
    fjmount = fj_clim_mount()
    if fjmount.loader
        climdir = get(ENV, "RESEACT_FJ_CLIM_DIR", joinpath(dirname(fjmount.component), "fjclim"))
        climpath(d) = joinpath(climdir, string("fjclim.m", lpad(Dates.month(d), 2, '0'), ".nc"))
        climmonths = collect(Dates.firstdayofmonth(EPOCH_DATE):Dates.Month(1):
                             Dates.firstdayofmonth(EPOCH_DATE + Dates.Day(ndays - 1)))
        for d in climmonths
            isfile(climpath(d)) || error("the model mounts FJClim, but the climatology file of month " *
                "$(Dates.month(d)) does not exist: $(climpath(d)) (made by EarthSciModels " *
                "components/gaschem/fastjx/column/make_fjclim_files.py; RESEACT_FJ_CLIM_DIR names the folder)")
        end
        climticks = [86400.0 * Dates.value(d - EPOCH_DATE) for d in climmonths]
        climfile(t) = climpath(EPOCH_DATE + Dates.Day(floor(Int, t / 86400)))
        # Local files with their own reader cache: a local copy, never a download, also under EARTHSCI_OFFLINE=1
        # (the weather cache is then read-only), and a file rewritten at the same path is noticed. The cache lies
        # outside the checkout: RESEACT_FJ_CLIM_CACHE, or a temporary folder of this process (the files are small).
        # No `time_dim`: the whole one-record file is the sample, so the fields keep the file's shape
        # ([1, 91, 144] and [1, 18, 51], what FJColumn declares).
        climcache = EarthSciIO.Cache(; root = get(ENV, "RESEACT_FJ_CLIM_CACHE", mktempdir()), offline = false)
        for v in ("UVALB", "O3CLIM")
            providers["FJClim.$v"] = EarthSciIO.discrete_provider(
                climcache, t -> string("file://", climfile(t)), climticks; format = "netcdf", variables = [v])
        end
        println("    photolysis climatologies (UV albedo, ozone profile shape): follow the model date, month",
                length(climmonths) == 1 ? " " : "s ", join((lpad(Dates.month(d), 2, '0') for d in climmonths), ", "),
                " over the weather days; at the start ",
                climfile(t0 === nothing ? 0.0 : Float64(t0)))
    elseif fjmount.inline_month !== nothing
        fjmount.inline_month == nei_m || error(
            "the photolysis component of $(fjmount.component) carries the albedo and ozone climatology of month " *
            "$(fjmount.inline_month), but the run's month is $nei_m (epoch $EPOCH_DATE): generate it with " *
            "--clim input (any month) or for this month")
        println("    photolysis climatologies: month $(fjmount.inline_month), written into the component (matches the run)")
    end

    co = JSON3.read(read(joinpath(dir, "hybrid_coefs.json"), String))
    const_arrays = Dict{String,Any}(
        "Transport3D.dA" => Float64.(co.dA), "Transport3D.dB" => Float64.(co.dB),
        "Transport3D.Ap" => Float64.(co.Ap), "Transport3D.Bp" => Float64.(co.Bp))
    return (; providers, parameters = params, const_arrays)
end

"""
    fj_clim_mount() -> (; loader, inline_month, component)

How the model document in use (`RESEACT_MODEL`, default: none of this) gets the two monthly climatologies of the
column photolysis: `loader` = it mounts `FJClim` (time-dependent data inputs that follow the model date; `component` is then the loader's
file); otherwise `inline_month` = the month whose numbers are written into its `FJColumn` component (read from the
component's description, "Month N (albedo and ozone climatology inline)"), or `nothing` when the document has no
such component.
"""
function fj_clim_mount()
    path = get(ENV, "RESEACT_MODEL", "")
    (isempty(path) || !isfile(path)) && return (; loader = false, inline_month = nothing, component = "")
    models = JSON3.read(read(path, String)).models
    if haskey(models, :FJClim)
        lref = get(models.FJClim, :ref, nothing)
        lref === nothing && error("the model's FJClim is not mounted by reference; RESEACT_FJ_CLIM_DIR must name the monthly files")
        return (; loader = true, inline_month = nothing, component = normpath(joinpath(dirname(path), String(lref))))
    end
    haskey(models, :FJColumn) || return (; loader = false, inline_month = nothing, component = "")
    ref = get(models.FJColumn, :ref, nothing)
    ref === nothing && return (; loader = false, inline_month = nothing, component = "")
    comp = normpath(joinpath(dirname(path), String(ref)))
    isfile(comp) || return (; loader = false, inline_month = nothing, component = comp)
    desc = String(get(get(JSON3.read(read(comp, String)), :metadata, (;)), :description, ""))
    m = match(r"Month (\d+) \(albedo and ozone climatology inline\)", desc)
    return (; loader = false, inline_month = m === nothing ? nothing : parse(Int, m.captures[1]), component = comp)
end

# --------------------------------------------------------------------------- #
# 2a. The native slice: ONE origin, six places that have to agree.
#
# The slice is described twice over, in two different currencies, and neither
# derives the other:
#   * LON0 / LAT0    -- METAPARAMETERS, folded into the index expressions that
#                       read the GEOS-FP arrays (local i -> native LON0+i).
#   * lon0_deg /
#     lat0_deg /
#     dlon_deg /
#     dlat_deg       -- PARAMETERS in degrees, which the model's own geometry
#                       (cell edges, areas) and solar chain use to place each
#                       cell and the sun over it.
# An .esm parameter default cannot be an expression over a metaparameter, so the
# .esm cannot tie them together; a caller that sets only the metaparameters gets
# meteorology from one place and SUNLIGHT from another, with nothing to complain.
# `hydrostatic_dp` (below) is a third consumer of the same origin, NEIRegrid's
# own copy of all four a fourth, the .esm's parameter defaults a fifth, and the
# GEOS-FP URL -- which decides what the index origin even MEANS -- a sixth.
#
# So derive all of them here, from one (res, lon0, lat0), and never write the
# literals at a call site again.
#
#   native_slice()                          -> CONUS at 4x5,   13x7x72
#   native_slice(res = "2x2.5")             -> the SAME footprint, 25x13x72
#   native_slice(lon0 = 14, nlon = 7)       -> the old 7x7x72 central-US box
#
# RESOLUTION IS PART OF THE SLICE, not of the forcing alone. `res` selects a row
# of GEOSFP_GRIDS, and that row fixes (a) which files `reseact_forcing` fetches,
# (b) the degree twins and the cell spacings this returns, (c) the native extent
# the halo bounds are checked against, and (d) the default index box. Pass the
# SAME `res` to `reseact_forcing` -- `slice.res` is carried in the returned
# NamedTuple precisely so a caller can hand it straight over, and every runner
# in this repo does. Mixing them (4x5 files, 2x2.5 spacings) is the one failure
# this refactor cannot detect for you: the arrays would still be in bounds and
# the numbers would still be finite.
#
# The 4x5 DEFAULT is CONUS, and it agrees with `reseact.esm`'s own metaparameter
# defaults (NLON=13, LON0=11) and its lon0_deg/dlon_deg parameter defaults
# (-127.5, 5.0). All three have to say the same thing: this function is the only
# place that derives the degree-space twins from the index origin, but the .esm
# defaults are what a bare `EA.load_path(model)` gets, so a disagreement between
# them would put a metaparameter-free load on a different domain than a
# slice-driven one -- the same silent class of failure the degree/index seam
# already invites. A NON-default `res` therefore MUST go through this function:
# the .esm defaults are 4x5 and nothing in the file can derive anything else.
#
# Grid geometry, per row: lon CENTRES are lon_first + dlon*(i-1) with cell edges
# half a width either side; lat POINTS are lat_first + dlat*(j-1) (the polar rows
# are half cells, which is caveat (3) in the model description, not something
# this fixes).
function native_slice(; res::AbstractString = "4x5",
                        lon0::Union{Integer,Nothing} = nothing,
                        lat0::Union{Integer,Nothing} = nothing,
                        nlon::Union{Integer,Nothing} = nothing,
                        nlat::Union{Integer,Nothing} = nothing,
                        nlev::Integer = 72)
    g = geosfp_grid(res)
    clon0, clat0, cnlon, cnlat = g.conus
    lon0 = lon0 === nothing ? clon0 : Int(lon0)
    lat0 = lat0 === nothing ? clat0 : Int(lat0)
    nlon = nlon === nothing ? cnlon : Int(nlon)
    nlat = nlat === nothing ? cnlat : Int(nlat)
    lon0 >= 1 || throw(ArgumentError("lon0 >= 1: the west halo reads native cell lon0"))
    lat0 >= 1 || throw(ArgumentError("lat0 >= 1: the south flank reads native point lat0"))
    lon0 + nlon + 1 <= g.nlon || throw(ArgumentError(
        "lon0+nlon+1 = $(lon0+nlon+1) > $(g.nlon): the east halo runs off the " *
        "native $res grid"))
    lat0 + nlat <= g.nlat || throw(ArgumentError(
        "lat0+nlat = $(lat0+nlat) > $(g.nlat): the top lat point runs off the " *
        "native $res grid"))
    1 <= nlev <= 72 || throw(ArgumentError("nlev in 1..72 (hybrid-coef table length)"))
    # West EDGE of local cell 1 = centre of native cell lon0+1, minus half a cell.
    lon0_deg = g.lon_first + g.dlon * lon0 - g.dlon / 2
    # Southern-most lat POINT = native point lat0+1.
    lat0_deg = g.lat_first + g.dlat * lat0
    return (; res = String(res), grid = g, lon0 = lon0, lat0 = lat0,
            # GF_NLON/GF_NLAT declare the NATIVE extent of the arrays the
            # loader hands over (the gf_lon/gf_lat index sets, which are shape
            # dims of the F_* forcing parameters and nothing else). They were
            # the literals 72/46 in the .esm, i.e. false at every resolution but
            # 4x5. The emitted indexing does not depend on them -- the runtime
            # array shape drives it, verified by tools/diag/native_window_probe.jl
            # -- but a declaration that contradicts the data is exactly the kind
            # of seam this function exists to close.
            # LU_WX/LU_WY size LandUseRemap's per-cell window: the 0.05 deg
            # land-use columns/rows one model cell can touch.
            metaparameters = Dict("NLON" => nlon, "NLAT" => nlat,
                                  "NLEV" => Int(nlev),
                                  "LON0" => lon0, "LAT0" => lat0,
                                  "GF_NLON" => g.nlon, "GF_NLAT" => g.nlat,
                                  "LU_WX" => ceil(Int, g.dlon / 0.05 - 1e-9) + 1,
                                  "LU_WY" => ceil(Int, g.dlat / 0.05 - 1e-9) + 1),
            # NEIRegrid is the FOURTH consumer of this origin (see the note
            # above): it builds the target polygon rings the emissions are
            # clipped onto, and if its copy disagreed the inventory would land
            # on a grid offset from -- or a different size than -- the
            # meteorology, again with nothing to complain.
            parameters = Dict("Transport3D.lon0_deg" => lon0_deg,
                              "Transport3D.lat0_deg" => lat0_deg,
                              "Transport3D.dlon_deg" => g.dlon,
                              "Transport3D.dlat_deg" => g.dlat,
                              "NEIRegrid.lon0_deg" => lon0_deg,
                              "NEIRegrid.lat0_deg" => lat0_deg,
                              "NEIRegrid.dlon_deg" => g.dlon,
                              "NEIRegrid.dlat_deg" => g.dlat,
                              # the elevated profiles fold at the domain top
                              "NEIRegrid.ktop" => Float64(nlev),
                              # LandUseRemap is the FIFTH consumer: the cells it
                              # area-averages the land use onto
                              "LandUseRemap.lon0_deg" => lon0_deg,
                              "LandUseRemap.lat0_deg" => lat0_deg,
                              "LandUseRemap.dlon_deg" => g.dlon,
                              "LandUseRemap.dlat_deg" => g.dlat),
            # human-readable extent, for logging a run's actual footprint
            lon_deg = (g.lon_first + g.dlon * lon0,
                       g.lon_first + g.dlon * (lon0 + nlon - 1)),
            lat_deg = (g.lat_first + g.dlat * lat0,
                       g.lat_first + g.dlat * (lat0 + nlat - 1)))
end

# --------------------------------------------------------------------------- #
# 2a. Structural validation, with ONE known-false diagnostic exempted by exact
#     shape and nothing else.
#
# `manifold` is a SCALAR-FIELD substitution site (esm-spec §9.6.1): a geometry
# kernel's manifold is bound to the LITERAL "planar"/"spherical"/"geodesic", and
# §9.6.9 discharges its admissibility on the EXPANDED form. But validate's
# reference walk descends `apply_expression_template` bindings as expressions, so
# it parses the literal as a bare variable and reports it undefined. This is not
# reseact's: it reproduces on a four-variable fixture containing one
# conservative_overlap call and nothing else, and wildlandfire.esm's Era5Regrid
# spells its manifold binding identically. The tree-walk BUILD is unaffected --
# it expands the template and sees the scalar field, which is why NEIRegrid
# builds and runs.
#
# Exempted narrowly (this error_type, this literal set) so a genuinely undefined
# variable anywhere else still stops the run before a multi-hour build is spent
# on a model that cannot be right.
const _MANIFOLD_LITERALS = ("planar", "spherical", "geodesic")
_is_manifold_false_positive(e) =
    e.error_type == "undefined_variable" &&
    any(m -> occursin("Variable '$m' referenced", e.message), _MANIFOLD_LITERALS)

"""
    validate_reseact(model; metaparameters, say = println) -> Int

Validate `model` at the given metaparameters, throwing on any structural error
that is not the known-false `manifold` scalar-field diagnostic. Returns the
number of exemptions applied (0 means the model validated outright).
"""
function validate_reseact(model; metaparameters::AbstractDict = Dict{String,Int}(),
                          say = println)
    r = isempty(metaparameters) ? EA.validate_path(model) :
        EA.validate(EA.load_path(model; metaparameters = metaparameters))
    real_errors = filter(!_is_manifold_false_positive, r.structural_errors)
    exempted = length(r.structural_errors) - length(real_errors)
    exempted == 0 ||
        say("    ($exempted manifold scalar-field diagnostic(s) exempted; see validate_reseact)")
    if !isempty(real_errors)
        for e in real_errors[1:min(6, end)]
            say("    $(e.error_type)@$(e.path): $(e.message)")
        end
        error("invalid model: $(length(real_errors)) structural error(s)")
    end
    return exempted
end

# --------------------------------------------------------------------------- #
# 3. Build one forcing-wired RHS closure PER part, sharing u0/p/var_map and the
#    live forcing buffers. Mirrors `EarthSciAST.esm_problem`'s provider wiring, minus
#    the solve. Returns funcs=(f_transport!, f_chem!, …), u0, p, var_map, and the
#    single refresh callback (cb, tstops) that drives every part's forcing.
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 2b. Hydrostatic air mass at time t, on the local grid.
#
# The prognostic state `Transport3D.m` IS the pressure thickness of its cell:
#   dp(i,j,k,t) = dA[k] + dB[k] * PS(i,j,t)
# so m(0) MUST be seeded from the real GEOS-FP surface pressure. The runners used
# to seed it from a CONSTANT `PS_REF = 101325 Pa` -- a leftover from the Stage-B
# configuration where PS really was constant (see the `PS` variable's own
# description, "Replaces the Stage-B constant 1013..."). With real GEOS-FP
# meteorology that seed is wrong by the terrain: measured 16% RMS and 48% in the
# worst column (lon -105, lat 38 -- the Colorado Rockies, PS ~ 80 kPa not 101.3),
# BEFORE a single step is taken. The tracer/air-mass consistency the whole scheme
# rests on starts violated, and any measurement of continuity DRIFT is swamped by
# that constant offset.
#
# Mirrors Transport3D.PS exactly: the I3 field at NATIVE (lat = lat0+j,
# lon = lon0+i), blended across its two bracketing records with w_I3, scaled
# hPa -> Pa. `slice` MUST be the one the model was built with -- pass
# `run.slice`, which `build_split_run` echoes back for exactly this. A mismatch
# does not throw: it seeds every column from the wrong terrain, which then reads
# downstream as a continuity violation the model never committed.
function hydrostatic_dp(merged_param::AbstractDict, const_arrays::AbstractDict, t::Real;
                        slice = native_slice())
    lon0, lat0 = slice.lon0, slice.lat0
    F  = merged_param["GEOSFP.PS"]
    dA = Float64.(const_arrays["Transport3D.dA"])
    dB = Float64.(const_arrays["Transport3D.dB"])
    w  = (t - 10800.0 * floor(t / 10800.0)) / 10800.0     # I3: 3-hourly, anchored 00:00Z
    return function (i::Integer, j::Integer, k::Integer)
        ps = 100.0 * ((1 - w) * F[1, lat0 + j, lon0 + i] + w * F[2, lat0 + j, lon0 + i])
        return dA[k] + dB[k] * ps
    end
end

# --------------------------------------------------------------------------- #
# Data-fed parameters nothing reads.
#
# reseact mounts whole data components -- NEI2016Emis (69 species),
# NEI2016Elevated (348 fields), GEOSFP -- and feeds only the fields the model
# reads. EarthSciAST from 04d471203 (2026-09-29) refuses to build a data-fed
# parameter with no default that nothing supplies (E_TREEWALK_MISSING_DATA),
# whether or not any equation reads it. `unread_data_params` names the ones no
# equation reaches, and `bind_unread_data!` binds them to 0.0 -- every build of
# the split model calls it, `build_split_run` and the runners that call
# `EA.build_evaluator` themselves. One that IS read is left alone, so a genuinely
# missing provider is still refused, by name. (The capacity builds need nothing:
# `capacity_doc` prunes the document to what the chemistry reads.)
# --------------------------------------------------------------------------- #
function _names_in!(acc::Vector{String}, e)
    if e isa AbstractString
        push!(acc, e)
    elseif e isa AbstractDict
        for k in ("args", "expr", "expr_body", "body")
            haskey(e, k) && _names_in!(acc, e[k])
        end
        if haskey(e, "bindings") && e["bindings"] isa AbstractDict
            for (_, v) in e["bindings"]; _names_in!(acc, v); end
        end
    elseif e isa AbstractVector
        for a in e; _names_in!(acc, a); end
    end
    return acc
end

function unread_data_params(doc::AbstractDict, bound)
    M = doc["models"]["Flattened"]
    obsdef = Dict{String,Any}(); stack = String[]
    for eq in M["equations"]
        l = get(eq, "lhs", nothing)
        if l isa AbstractString
            haskey(obsdef, l) || (obsdef[l] = eq["rhs"])
        else                                   # a derivative: a root of the RHS
            _names_in!(stack, eq["rhs"]); _names_in!(stack, l)
        end
    end
    need = Set{String}()
    while !isempty(stack)
        n = pop!(stack)
        n in need && continue
        push!(need, n)
        haskey(obsdef, n) && _names_in!(stack, obsdef[n])
    end
    out = String[]
    for (k, v) in M["variables"]
        get(v, "type", "") == "parameter" || continue
        haskey(v, "default") && continue
        upd = get(v, "update", nothing); upd === nothing && continue
        any(r -> r isa AbstractDict && get(r, "kind", "") == "data",
            upd isa AbstractVector ? upd : Any[upd]) || continue
        (k in need || any(b -> haskey(b, k), bound)) && continue
        push!(out, String(k))
    end
    return out
end

"""
    bind_unread_data!(overrides, docs, const_arrays, param_arrays; say = println)

Bind every data-fed parameter that no equation of `docs` reads, and that nothing
in `overrides` / `const_arrays` / `param_arrays` supplies, to 0.0 in `overrides`.
See `unread_data_params`.
"""
function bind_unread_data!(overrides, docs, const_arrays, param_arrays; say = println)
    unread = unique(vcat([unread_data_params(d, (overrides, const_arrays, param_arrays))
                          for d in docs]...))
    for k in unread; overrides[k] = 0.0; end
    isempty(unread) || say("    unread data-fed parameters bound to 0: $(length(unread))")
    return overrides
end

function build_split_run(docs, tspan; providers = nothing,
                         parameters::AbstractDict = Dict{String,Float64}(),
                         const_arrays::AbstractDict = Dict{String,Any}(),
                         param_arrays::AbstractDict = Dict{String,Any}(),
                         initial_conditions::AbstractDict = Dict{String,Float64}(),
                         slice = native_slice(),
                         model_name = nothing, inspect = nothing)
    t0 = Float64(tspan[1])
    overrides = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in parameters)
    # The slice's degree-space parameters are applied HERE rather than left to
    # the caller, because forgetting them is silent: LON0/LAT0 move where the
    # meteorology is read from, lon0_deg/lat0_deg move where the SUN is, and a
    # run with the two disagreeing produces a complete, plausible trajectory of
    # the wrong place. They win over `parameters` for the same reason.
    merge!(overrides, Dict{String,Float64}(k => Float64(v) for (k, v) in slice.parameters))
    check_epoch(overrides)

    # --- forcing wiring (once): const providers -> const_arrays; discrete -> live
    #     buffers in param_arrays that a single refresh callback rewrites in place.
    merged_const = Dict{String,Any}(String(k) => v for (k, v) in const_arrays)
    merged_param = Dict{String,Any}(String(k) => v for (k, v) in param_arrays)
    discrete_providers = Dict{String,Any}()
    if providers !== nothing
        for (rawk, prov) in providers
            k = String(rawk)
            fld = EA._provider_const_field(EA.provider_sample(prov, t0), k)
            if EA.provider_is_const(prov)
                merged_const[k] = fld
            else
                merged_param[k] = fld
                discrete_providers[k] = prov
            end
        end
    end

    bind_unread_data!(overrides, docs, merged_const, merged_param)

    # --- build each part over the shared buffers, each with its own discrete
    #     materializer (state-free derived caches differ per part). Per-part timing +
    #     compile-once tier bench counters so a slow build is diagnosable (not blind).
    funcs = Function[]; dms = EA.DiscreteMaterializer[]
    u0 = nothing; p = nothing; var_map = nothing
    for (i, doc) in enumerate(docs)
        dm = EA.DiscreteMaterializer()
        EA._BENCH_ON[] = true; EA._bench_reset!()
        tb = time()
        f!, u0i, pi, _tspan, vmi = EA.build_evaluator(doc;
            model_name = model_name, parameter_overrides = overrides,
            const_arrays = merged_const, param_arrays = merged_param,
            materialize_out = dm, inspect = (i == 1 ? inspect : nothing))
        bt = time() - tb
        bv = EA._BENCH_BODY_VARIANTS[]; cc = EA._BENCH_COMPILE_CALLS[]
        EA._BENCH_ON[] = false
        println("  part[$i] build: $(round(bt, digits=1)) s  tier body_variants=$bv compile_calls=$cc  (tier $(bv>0 ? "ON" : "OFF/fused"))"); flush(stdout)
        push!(funcs, f!); push!(dms, dm)
        if i == 1
            u0, p, var_map = u0i, pi, vmi
        else
            vmi == var_map || error("split part $i var_map != part 1 (state sets must match)")
        end
    end

    isempty(initial_conditions) || EA._apply_initial_conditions!(u0, var_map, initial_conditions)

    # --- ONE refresh callback for all parts; post_refresh rebuilds every part's
    #     discrete caches at each cadence boundary.
    cb = nothing; tstops = Float64[]
    if !isempty(discrete_providers)
        # New API (EarthSciASTDataRefreshExt): zero-positional keyword method; the
        # callback is a pure function of the provider/buffer registries and never
        # reads the model, so the old positional `model` arg is gone.
        post = () -> (for d in dms; d.materialize!(); end)
        cb, tstops = EA.build_refresh_callback(; providers = discrete_providers,
            buffers = EA.RefreshBuffers(merged_param), post_refresh = post)
    end

    # `build_kwargs` is what every part's build_evaluator got, so a further build
    # over the same split (the band program) binds the same overrides and buffers.
    return (; funcs = Tuple(funcs), u0, p, tspan = (t0, Float64(tspan[2])),
            var_map, cb, tstops, merged_param, dms, slice,
            build_kwargs = (; parameter_overrides = overrides, const_arrays = merged_const,
                              param_arrays = merged_param))
end
