# Reuse exactly the components and couplings selected by the base document.
function cell_model(docfile)
    model = JSON3.read(read(MODEL,String), Dict{String,Any})
    source_path(ref) = normpath(joinpath(dirname(MODEL),ref))
    comp = [c for c in model["coupling"] if c["type"] == "operator_compose" &&
            any(s -> s in ("SuperFastDepositionSink", "SuperFastEmissionSource"), c["systems"])]
    length(comp) == 2 || error("expected the two operator_compose couplings of the sink and the source, found $(length(comp))")
    rel(p) = relpath(p, dirname(docfile))
    doc = Dict{String, Any}(
        "esm" => model["esm"],
        "metadata" => Dict("name" => "ReSEACTCellChem",
            "description" => "One cell of ReSEACT's chemistry: SuperFast + deposition sink + emission source, composed as in reseact.esm; the cell's inputs are parameters."),
        "reaction_systems" => Dict("SuperFast" => Dict("ref" => rel(source_path(model["reaction_systems"]["SuperFast"]["ref"])))),
        "models" => Dict(
            "SuperFastDepositionSink" => Dict("ref" => rel(source_path(model["models"]["SuperFastDepositionSink"]["ref"]))),
            "SuperFastEmissionSource" => model["models"]["SuperFastEmissionSource"]),
        "coupling" => comp)
    write(docfile, JSON3.write(doc))

    # ---- the build (as prepare_split_docs + build_split_run, without the split) -----------------------------------------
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
# Take the exact producer specified by each coupling. Require an explicit decision
# for all parameters without a variable_map. These are scalar parameters in this run.
function input_map(model, p)
    edges = Dict{String,String}()
    for c in model["coupling"]
        c["type"] == "variable_map" || continue
        dest = c["to"]
        haskey(p,Symbol(dest)) || continue
        c["transform"] == "param_to_var" || error("unhandled transform for $dest")
        haskey(edges,dest) && error("multiple producers for $dest")
        edges[dest] = c["from"]
    end
    fields = [String(k) for k in keys(p) if haskey(edges,String(k))]
    fixed = setdiff(String.(collect(keys(p))),fields)
    @assert Set(fixed) == Set(["SuperFast.CH4","SuperFast.O2","SuperFastDepositionSink.f_O3"]) fixed
    @assert length(fields) == 20
    return fields, [edges[x] for x in fields], fixed
end

# Replace the chemistry ODEs in a separate evaluation document. The outputs
# are derivatives only for code generation. This system is never integrated.
# Leave state declarations in place for unrelated observeds that reference them.
function input_document(source,p)
    targets, sources, fixed = input_map(JSON3.read(read(MODEL,String),Dict{String,Any}),p)
    doc = deepcopy(source)
    m = doc["models"]["Flattened"]
    v = m["variables"]; eqs = m["equations"]
    nd = 0
    for eq in eqs
        l = eq["lhs"]
        l isa AbstractDict || continue
        if l["op"] == "faq" && l["expr"]["op"] == "D"
            eq["rhs"] = Dict{String,Any}("op"=>"faq","ranges"=>l["ranges"],
                "output_idx"=>l["output_idx"],"args"=>Any[],"expr"=>0.0)
            nd += 1
        elseif l["op"] == "D"
            @assert l["args"] == ["Transport3D.m"] && eq["rhs"] == 0
        else
            @assert l["op"] == "ic"
        end
    end
    @assert nd == 12
    for (i,field) in enumerate(sources)
        @assert v[field]["shape"] == ["lon","lat","lev"]
        @assert count(e->e["lhs"]==field,eqs) == 1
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
    return doc, targets, fixed
end

function species_positions(cell,perm)
    names = sort(collect(keys(cell.vm));by=k->cell.vm[k])
    pos = [perm.base_pos[String(k)] for k in names]
    @assert sort([pos;perm.base_pos["Transport3D.m"]]) == collect(1:perm.NS)
    return pos
end

function input_program(doc,targets,fixed,cell,grid,perm)
    dm = EA.DiscreteMaterializer()
    tm = time()
    f!, u, p, _, vm = EA.build_evaluator(doc; grid.build_kwargs...,materialize_out=dm)
    dm.materialize!()
    push!(grid.dms, dm)  # the runner refreshes every materializer in this vector
    say("INPUT build $(round(time()-tm,digits=2)) s, $(length(u)) slots")
    # Resolve each field's contiguous range from the actual layout, verify it
    # against every (lon,lat,lev) before using the fast packing loop.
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
    @assert sort(order) == collect(1:perm.NC)
    @assert length(unique(offsets)) == length(targets)
    names = String.(collect(keys(cell.p)))
    slots = [only(findall(==(k),names)) for k in targets]
    constants = Float64[values(cell.p)...]
    for k in fixed
        i = only(findall(==(k),names))
        constants[i] = getfield(grid.p,Symbol(k))
        say("SCALAR $k = $(constants[i])")
    end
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
