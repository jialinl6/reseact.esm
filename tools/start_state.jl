# Start a run from saved gridded fields instead of the default initial state.
#
#   RESEACT_START_ZARR=<store>   a store written by run_reseact.jl with RESEACT_ZARR (one record per output
#                                time, every state as [time, lon, lat, lev]). The run starts from the record
#                                whose time is EXACTLY the run's start time (model seconds since the epoch).
#
# Every state is replaced, the air mass Transport3D.m included, so the m(0) seeding from surface pressure is
# overridden. The store must come from the same grid (same states, same shape). What is NOT restored is the
# integrator's memory (the step sizes the adaptive solvers had reached), so a restarted run continues the saved
# one to solver tolerance, not bit for bit.
#
# Shared by run_reseact.jl and tools/adjoint_gradient.jl; needs EarthSciAST (as EA) and EarthSciIO in scope.

const START_ZARR = get(ENV, "RESEACT_START_ZARR", "")
# The stores are Blosc-compressed and EarthSciIO decodes them only once Blosc is loaded (a weak dependency).
# run_reseact.jl loads it already; the gradient driver does not, so load it here, and only when it is needed.
isempty(START_ZARR) || Base.eval(Main, :(using Blosc))

"""
    start_record(store, t0) -> Int

The 0-based index of the record of `store` whose time equals `t0`. Errors, naming the store's time range, when
there is none.
"""
function start_record(store::AbstractString, t0::Real)
    isfile(joinpath(store, "output_manifest.json")) ||
        error("RESEACT_START_ZARR: no output_manifest.json under $store")
    man = EarthSciIO.read_output_manifest(joinpath(store, "output_manifest.json"))
    n = man.n_records
    n >= 1 || error("RESEACT_START_ZARR: $store has no committed record")
    tt(i) = Float64(EarthSciIO.read_record(store, man.time_dim, i)[])
    t_first = tt(0)
    i = 0
    if n >= 2 && t0 != t_first
        step = tt(1) - t_first
        i = round(Int, (Float64(t0) - t_first) / step)
    end
    (0 <= i < n && tt(i) == Float64(t0)) ||
        error("RESEACT_START_ZARR: $store has no record at t = $(Float64(t0)) s " *
              "(its $n records run from $t_first to $(tt(n - 1)) s)")
    return i
end

"""
    start_state!(u0, var_map, store, t0; say = println) -> u0

Overwrite the flat state `u0` (in `var_map` order) with the record of `store` at time `t0`.
"""
function start_state!(u0::AbstractVector, var_map::AbstractDict, store::AbstractString, t0::Real;
                      say = println)
    i = start_record(store, t0)
    nset = 0
    for g in EA.derive_output_gridding(var_map)
        isdir(joinpath(store, g.base)) ||
            error("RESEACT_START_ZARR: $store has no variable $(g.base)")
        a = EarthSciIO.read_record(store, g.base, i)
        size(a) == Tuple(g.shape) ||
            error("RESEACT_START_ZARR: $(g.base) is $(size(a)) in $store, but this run's grid is $(Tuple(g.shape))")
        EA.gather_flat!(u0, g, a)
        nset += length(g.flat_indices)
    end
    nset == length(u0) ||
        error("RESEACT_START_ZARR: the store set $nset of $(length(u0)) states")
    all(isfinite, u0) || error("RESEACT_START_ZARR: non-finite value in record $i of $store")
    say("START STATE from $store record $i (t = $(Float64(t0)) s): $nset states replaced")
    return u0
end
