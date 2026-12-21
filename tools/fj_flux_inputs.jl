# The chemistry Jacobian ("band") program takes the 18 layer fluxes of the column photolysis as INPUTS.
#
# The photolysis component (FJColumn) is a column calculation that depends on no model state. The chemistry part's build
# evaluates it once per step-clock write in its discrete cache and holds the 18 results FJColumn.Fc_<band>[lon, lat, lev].
# The Jacobian program is a second build of the chemistry part; left alone it builds and evaluates its own copy of the
# whole column solver (measured, final grid, full box: 1,316 s of build against 58 s without the component, and every
# re-evaluation done twice). Nothing in the Jacobian depends on the solver except through those 18 fields, and their
# derivative with respect to the state is zero. So in the Jacobian program's evaluation document the 18 fields become
# live input arrays and the rest of the component is removed; the runner copies the chemistry part's 18 arrays into them
# before the Jacobian program's discrete caches are re-evaluated.
module FJFluxInputs

const COMPONENT = "FJColumn"
const FC = r"^Fc_\d+$"

_names!(acc, e::AbstractString) = (push!(acc, e); acc)
_names!(acc, e::AbstractDict) = (for (_, v) in e; _names!(acc, v); end; acc)
_names!(acc, e::AbstractVector) = (for v in e; _names!(acc, v); end; acc)
_names!(acc, e) = acc

"""
    cut!(doc; say = println) -> Vector{String}

`doc`: the Jacobian program's evaluation document (a component tree, one model per component). Turns the 18 variables
`Fc_<band>` of the model `FJColumn` into parameters of shape [lon, lat, lev], removes every equation and every other
non-parameter variable of that model, and returns the 18 qualified names ("FJColumn.Fc_<band>", sorted). Returns an empty
list and changes nothing when the document has no such component. Stops with an error when another component reads
anything of the photolysis component other than the 18 fields.
"""
function cut!(doc::AbstractDict; say = println)
    M = doc["models"]
    haskey(M, COMPONENT) || return String[]
    fj = M[COMPONENT]; V = fj["variables"]; E = fj["equations"]
    fc = sort!(String[String(k) for k in keys(V) if occursin(FC, String(k))])
    length(fc) == 18 || error("FJFluxInputs.cut!: expected the 18 fields $COMPONENT.Fc_<band>, found $(length(fc))")
    keep = Set{String}(COMPONENT * "." * k for k in fc)
    for (name, m) in M
        name == COMPONENT && continue
        acc = Set{String}()
        for eq in get(m, "equations", ()); _names!(acc, eq); end
        bad = sort!(String[n for n in acc if startswith(n, COMPONENT * ".") && !(n in keep)])
        isempty(bad) || error("FJFluxInputs.cut!: component $name reads $(bad[1:min(end, 5)]) of the photolysis " *
                              "component; only the 18 fields Fc_<band> may be read from outside")
    end
    nv = length(V); ne = length(E)
    for k in fc
        shp = String.(collect(get(V[k], "shape", String[])))
        shp == ["lon", "lat", "lev"] || error("FJFluxInputs.cut!: $COMPONENT.$k has shape $shp, expected [lon, lat, lev]")
    end
    for k in collect(keys(V))
        ks = String(k)
        if ks in fc
            V[k] = Dict{String,Any}("default" => 0.0, "shape" => Any["lon", "lat", "lev"], "type" => "parameter")
        elseif get(V[k], "type", "") != "parameter"
            delete!(V, k)
        end
    end
    empty!(E)
    say("    photolysis in the Jacobian program: the 18 layer fluxes are inputs; $ne equations and $(nv - length(V)) " *
        "variables of $COMPONENT removed from its evaluation document")
    return String[COMPONENT * "." * k for k in fc]
end

"""
    link!(dmJ, dm_chem, bufs) -> dmJ

`bufs`: name => the input array the Jacobian program was built over. Fills them now from the chemistry part's discrete
caches and wraps `dmJ.materialize!` so that every later re-evaluation copies them first (looked up by name each time).
"""
function link!(dmJ, dm_chem, bufs::AbstractDict)
    sync! = function ()
        for (nm, dst) in bufs
            src = dm_chem.caches[nm]
            size(src) == size(dst) || error("FJFluxInputs: $nm is $(size(src)) in the chemistry part, $(size(dst)) in the Jacobian program")
            copyto!(dst, src)
        end
        return nothing
    end
    mat0 = dmJ.materialize!
    dmJ.materialize! = () -> (sync!(); mat0())
    sync!()
    return dmJ
end

end # module
