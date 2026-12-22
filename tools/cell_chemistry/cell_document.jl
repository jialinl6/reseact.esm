# The pointwise composition identifies the ODE that is lifted onto Transport3D.
# Retain the original scalar compositions (including translate and operand
# order). External grid producers are supplied as parameters after the split.
function cell_components(model)
    links = filter(c -> c["type"] == "operator_compose", model["coupling"])
    lifts = filter(c -> "Transport3D" in c["systems"], links)
    length(lifts) == 1 || error("Expected one chemistry lift onto Transport3D")
    lift = only(lifts)
    get(lift, "lifting", nothing) == "pointwise" && length(lift["systems"]) == 2 ||
        error("Independent chemistry requires a pointwise two-system lift")
    root = only(filter(!=("Transport3D"), lift["systems"]))
    names = Set{String}([root])
    # Follow scalar compositions in either direction, including chained sources.
    scalar = filter(c -> !("Transport3D" in c["systems"]), links)
    while true
        before = length(names)
        for c in scalar
            any(in(names), c["systems"]) && union!(names, c["systems"])
        end
        length(names) == before && break
    end
    comp = filter(c -> any(in(names), c["systems"]), scalar)
    any(c -> haskey(c, "lifting"), comp) && error("Nested cell lifts are unsupported")
    for name in names
        count(s -> haskey(model, s) && haskey(model[s], name), ("models", "reaction_systems")) == 1 ||
            error("Expected one model or reaction system named $name")
    end
    return (;root, names, comp)
end

function cell_document(model, modelpath, docfile)
    (;root, names, comp) = cell_components(model)
    doc = Dict{String,Any}(
        "esm" => model["esm"],
        "metadata" => Dict("name" => "ReSEACTCellChem",
            "description" => "Pointwise chemistry and scalar operators for $root"),
        "coupling" => comp)
    for section in ("models", "reaction_systems")
        haskey(model, section) || continue
        entries = Dict{String,Any}()
        for (name, source) in model[section]
            name in names || continue
            entry = copy(source)
            if haskey(entry, "ref")
                path = joinpath(dirname(abspath(modelpath)), entry["ref"])
                entry["ref"] = relpath(path, dirname(abspath(docfile)))
            end
            entries[name] = entry
        end
        doc[section] = entries
    end
    return doc
end

# Each grid derivative is indexed by the three coordinates of one lifted state.
function tracer_name(lhs)
    deriv = lhs["expr"]
    deriv["op"] == "D" && deriv["wrt"] == "t" || error("Expected a time derivative")
    state = only(deriv["args"])
    state["op"] == "index" && state["args"][2:end] == lhs["output_idx"] ||
        error("Expected a pointwise tracer derivative")
    return first(state["args"])
end

function diagnostic_range(perm, species)
    names = filter(k -> endswith(k, "." * species), perm.bases)
    length(names) == 1 || error("Expected one diagnostic state for $species, found $names")
    return perm.base_pos[only(names)]:perm.NS:perm.N
end
