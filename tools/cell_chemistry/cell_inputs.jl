# Build exactly the local operators selected by the coupled model.
function cell_model(docfile, model, modelpath)
    doc = cell_document(model, modelpath, docfile)
    write(docfile, JSON3.write(doc))

    tb = time()
    file = EA.load_path(docfile)
    flat = EA.flatten(file)
    pre = EA.algebraic_states_to_observeds(flat)
    flat2 = EA.promote_downstream_shapes(pre)
    edoc = EA.flattened_to_esm(flat2)
    f!, u0, p, _tspan, vm = EA.build_evaluator(edoc)
    tbuild = time() - tb
    band = band_program(flat2; source_layout=(;u0,p,var_map=vm), form=:inplace)
    isempty(band.pmissing) || error("unbound band parameters")
    say("CELL build $(round(tbuild,digits=2)) s, $(length(vm)) species, $(length(p)) parameters")
    return (;f!,u0,p,vm,band)
end

# Parameters without an incoming field must resolve to scalars on the grid.
function input_map(model, p)
    edges = Dict{String,String}()
    for c in model["coupling"]
        c["type"] == "variable_map" || continue
        dest = c["to"]
        haskey(p,Symbol(dest)) || continue
        get(c,"transform",nothing) == "param_to_var" || error("Unhandled transform for $dest")
        haskey(edges,dest) && error("Multiple producers for $dest")
        edges[dest] = c["from"]
    end
    names = String.(collect(keys(p)))
    fields = filter(k -> haskey(edges,k), names)
    return fields, [edges[x] for x in fields], setdiff(names,fields)
end

# A producer that is a plain number on the grid (e.g. a photolysis rate that is not fed, set to 0) is a constant of
# the cell, not a field. Returns the remaining field inputs and the constants.
function split_constants(m,targets,sources)
    literal = Dict{String,Float64}()
    for (target,source) in zip(targets,sources)
        info = get(m["variables"],source,nothing)
        info === nothing && continue
        shape = get(info,"shape",nothing)
        shape === nothing || isempty(shape) || continue
        eqs = filter(e->e["lhs"]==source,m["equations"])
        length(eqs) == 1 && only(eqs)["rhs"] isa Real || continue
        value = Float64(only(eqs)["rhs"])
        isfinite(value) || error("Expected a finite constant for $source")
        literal[target] = value
        say("CONSTANT $target = $value (from $source)")
    end
    keep = [!haskey(literal,k) for k in targets]
    return targets[keep], sources[keep], literal
end

function cell_parameters(p, grid_p, targets, fixed, literal=Dict{String,Float64}())
    names = String.(collect(keys(p)))
    slots = Dict(k => i for (i,k) in enumerate(names))
    constants = zeros(length(names))
    for k in fixed
        key = Symbol(k)
        haskey(grid_p,key) || error("No input field or grid scalar for $k")
        value = getproperty(grid_p,key)
        value isa Real && isfinite(value) || error("Expected a finite grid scalar for $k")
        constants[slots[k]] = value
        say("SCALAR $k = $value")
    end
    for (k,value) in literal
        constants[slots[k]] = value
    end
    return [slots[k] for k in targets], constants
end

# Replace the chemistry ODEs in a separate evaluation document. The outputs
# are derivatives only for code generation. This system is never integrated.
# Leave state declarations in place for unrelated observeds that reference them.
function input_document(source,model,cell)
    targets, sources, fixed = input_map(model,cell.p)
    doc = deepcopy(source)
    m = doc["models"]["Flattened"]
    v = m["variables"]; eqs = m["equations"]
    targets, sources, literal = split_constants(m,targets,sources)
    pending = Set(String.(keys(cell.vm)))
    mass = false
    for eq in eqs
        l = eq["lhs"]
        l isa AbstractDict || continue
        if l["op"] == "faq"
            q = tracer_name(l)
            q in pending || error("Unexpected or repeated grid chemistry derivative for $q")
            delete!(pending,q)
            eq["rhs"] = Dict{String,Any}("op"=>"faq","ranges"=>l["ranges"],
                "output_idx"=>l["output_idx"],"args"=>Any[],"expr"=>0.0)
        elseif l["op"] == "D"
            !mass && l["args"] == ["Transport3D.m"] && eq["rhs"] == 0 ||
                error("Expected only the zero air-mass derivative outside the lifted states")
            mass = true
        else
            @assert l["op"] == "ic"
        end
    end
    mass || error("Missing air-mass derivative in chemistry split")
    isempty(pending) || error("Missing grid derivatives for $pending")
    for (i,field) in enumerate(sources)
        haskey(v,field) && get(v[field],"shape",nothing) == ["lon","lat","lev"] ||
            error("Expected a lon × lat × lev field for $field")
        count(e->e["lhs"]==field,eqs) == 1 || error("Expected one equation for $field")
        name = "CellInputs.F$i"
        @assert !haskey(v,name)
        v[name] = Dict{String,Any}("type"=>"unknown", "default"=>0.0,
                        "shape"=>v[field]["shape"],"units"=>"1")
        idx(x) = Dict{String,Any}("op"=>"index","args"=>Any[x,"i","j","k"])
        faq(x) = Dict{String,Any}("op"=>"faq","args"=>Any[], "output_idx"=>Any["i","j","k"],
           "ranges"=>Dict(k=>Dict("from"=>d) for (k,d) in zip(["i","j","k"],v[field]["shape"])),"expr"=>x)
        lhs = faq(Dict{String,Any}("op"=>"D","wrt"=>"t","args"=>Any[idx(name)]))
        push!(eqs,Dict{String,Any}("lhs"=>lhs,"rhs"=>faq(idx(field))))
        say("MAP $name $field => $(targets[i])")
    end
    return doc, targets, fixed, literal
end

function species_positions(cell,perm)
    names = sort(collect(keys(cell.vm));by=k->cell.vm[k])
    !isempty(names) && length(names) == length(cell.u0) &&
        [cell.vm[k] for k in names] == 1:length(names) || error("Invalid one-cell state layout")
    pos = [perm.base_pos[String(k)] for k in names]
    sort([pos;perm.base_pos["Transport3D.m"]]) == 1:perm.NS ||
        error("Transport must carry the cell states plus air mass exactly once")
    return pos
end

function input_program(doc,targets,fixed,literal,cell,grid,perm)
    dm = EA.DiscreteMaterializer()
    tm = time()
    f!, u, p, _, vm = EA.build_evaluator(doc; grid.build_kwargs...,materialize_out=dm)
    dm.materialize!()
    push!(grid.dms, dm)  # the runner refreshes every materializer in this vector
    say("INPUT build $(round(time()-tm,digits=2)) s, $(length(u)) slots")
    # Resolve each field's contiguous range from the actual layout, verify it
    # against every (lon,lat,lev) before using the fast packing loop.
    if isdefined(@__MODULE__, :CellGrid) && grid.var_map isa CellGrid
        offsets,order = input_blocks(vm,grid.var_map,perm,length(targets))
    else
        offsets = Int[]
        # Solver cells have level varying fastest, whereas StateLayout has
        # longitude varying fastest. Reuse one verified permutation across fields.
        order = zeros(Int,perm.NC)
        for i in eachindex(targets)
            name = "CellInputs.F$i"
            offset = vm["$name[1,1,1]"] - 1
            for (c,(x,y,z)) in enumerate(perm.cells)
                slot = vm["$name[$x,$y,$z]"] - offset
                i == 1 && (order[c] = slot)
                slot == order[c] || error("different field ordering for $name at $c")
            end
            push!(offsets,offset)
        end
    end
    isempty(targets) || sort(order) == 1:perm.NC || error("Invalid grid input ordering")
    @assert length(unique(offsets)) == length(targets)
    slots, constants = cell_parameters(cell.p,grid.p,targets,fixed,literal)
    # No reaction state may be needed to compute the inputs.
    fill!(u, NaN)
    buffer = Matrix{Float64}(undef,length(targets),perm.NC)
    return (;f!,u,p,du=similar(u),offsets,order,buffer,slots,constants,targets)
end
function extract!(s,t)
    s.f!(s.du,s.u,s.p,t)
    dest,offsets,du,order = s.buffer,s.offsets,s.du,s.order
    foreach_block(size(dest,2),MapPolyester()) do c
        @inbounds for i in eachindex(offsets)
            dest[i,c] = du[offsets[i]+order[c]]
        end
        nothing
    end
    nothing
end
@inline function load_params!(p,s,c)
    @inbounds for i in eachindex(s.slots)
        p[s.slots[i]] = s.buffer[i,c]
    end
    nothing
end
