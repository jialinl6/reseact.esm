# Start chosen states from a seed file; everything else starts as usual.
#
#   RESEACT_SEED_NC=<file>   a netCDF file holding one variable per state to be replaced, named as the state
#                            (e.g. "SuperFast.O3"), with the dimensions (lon, lat, lev) of this run's grid and in
#                            the state's own unit (ppb for the species). A state without a variable keeps its
#                            default start value. The air mass Transport3D.m is never taken from a seed: it is
#                            set from the surface pressure at the start time as in every run.
#
# The use: the species of another model's restart (GEOS-Chem) as this model's start, written by a converter that
# has matched the grids by coordinate. Not a restart: RESEACT_START_ZARR (tools/start_state.jl) is the restart.
# Needs EarthSciAST (as EA) and EarthSciIO in scope.

const SEED_NC = get(ENV, "RESEACT_SEED_NC", "")

"""
    seed_state!(u0, var_map, file; say = println) -> u0

Overwrite, in the flat state `u0` (in `var_map` order), every state that `file` holds a variable for.
"""
function seed_state!(u0::AbstractVector, var_map::AbstractDict, file::AbstractString; say = println)
    isfile(file) || error("RESEACT_SEED_NC: no file $file")
    NCD = isdefined(EarthSciIO, :NCDatasets) ? EarthSciIO.NCDatasets :
        Base.require(Base.PkgId(Base.UUID("85f8d34a-cbdd-5861-8df4-14fed0d494ab"), "NCDatasets"))
    names = String[]; nset = 0
    NCD.NCDataset(file) do ds
        for g in EA.derive_output_gridding(var_map)
            haskey(ds, g.base) || continue
            g.base == "Transport3D.m" && error("RESEACT_SEED_NC: $file holds the air mass Transport3D.m; a seed must not")
            a = Float64.(NCD.nomissing(Array(ds[g.base]), NaN))
            size(a) == Tuple(g.shape) ||
                error("RESEACT_SEED_NC: $(g.base) is $(size(a)) in $file, but this run's grid is $(Tuple(g.shape))")
            (all(isfinite, a) && all(>=(0), a)) ||
                error("RESEACT_SEED_NC: $(g.base) in $file has a non-finite or negative value")
            EA.gather_flat!(u0, g, a)
            nset += length(g.flat_indices); push!(names, g.base)
        end
    end
    isempty(names) && error("RESEACT_SEED_NC: $file holds no state of this model")
    say("SEED STATE from $file: $(length(names)) states replaced ($nset values): $(join(names, ", ")); " *
        "every other state keeps its start value")
    return u0
end
