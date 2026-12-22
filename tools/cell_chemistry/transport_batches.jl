# Share the compiled PPM document across *independent* tracers. The
# expression trees (including the four wall values and both PBL terms)
# must be equal after consistently renaming the tracer and its fields.
# Run the same symbolic code on contiguous blocks of the full state.
const AIR_FIELD = "Transport3D.m"

function transport_names(q)
    slug = last(split(q,"."))
    ["Transport3D.$(stem)_$slug" for stem in
        ("qbc_w","qbc_e","qbc_s","qbc_n","pbl_sum","pbl_mean")]
end

function check_reads(tree,owners,allowed)
    if tree isa AbstractString
        haskey(owners,tree) && owners[tree] != allowed &&
            error("Transport of $allowed depends on another tracer through $tree")
    elseif tree isa AbstractDict
        for child in values(tree)
            check_reads(child,owners,allowed)
        end
    elseif tree isa AbstractVector
        for child in tree
            check_reads(child,owners,allowed)
        end
    end
end

function transport_batches(source, width)
    width > 0 || error("Expected positive transport batch width")
    doc = deepcopy(source)
    # The chemical observeds that cohabit this split document are only
    # needed in the separate inputs program.
    prune_unread_observeds!(doc,"")
    m = doc["models"]["Flattened"]
    eqs = m["equations"]
    obs = Dict{String,Any}()
    tracers = Dict{String,Any}()
    for e in eqs
        l = e["lhs"]
        if l isa AbstractString
            haskey(obs,l) && error("Duplicate transport definition $l")
            obs[l] = e["rhs"]
        elseif l["op"] == "faq"
            q = tracer_name(l)
            haskey(tracers,q) && error("Duplicate transported field $q")
            tracers[q] = e
        elseif !(l["op"] in ("D","ic") && l["args"] == [AIR_FIELD])
            error("Expected only the air mass equation and initial condition")
        end
    end
    names = sort(collect(keys(tracers)))
    isempty(names) && error("Missing transported states")
    owners = Dict{String,String}()
    for q in names
        for field in [q; transport_names(q)]
            haskey(owners,field) && error("Repeated tracer field $field")
            owners[field] = q
        end
    end
    # Reject even indirect cross-tracer reads. A common field must be
    # state-independent with respect to *all* tracer concentrations.
    for e in eqs
        l = e["lhs"]
        owner = l isa AbstractString ? get(owners,l,"") :
                l["op"] == "faq" ? tracer_name(l) : ""
        check_reads(e["rhs"],owners,owner)
    end
    check_reads(get(m,"expression_templates",nothing),owners,"")
    groups = Dict{Any,Vector{String}}()
    for q in names
        local_names = transport_names(q)
        env = Dict(k=>"__slot_$i" for (i,k) in enumerate([q;local_names]))
        # Retain every variable property that can affect evaluation or
        # initialization. Documentation and display labels are irrelevant.
        meta = [Dict(k=>v for (k,v) in m["variables"][f] if !(k in ("description","name")))
                for f in [q;local_names]]
        key = bind_tree(Any[tracers[q], [obs[f] for f in local_names], meta],env)
        push!(get!(groups,key,String[]),q)
    end
    # Split each equivalence class into columns, one compiled slot per
    # column. Read-only padding in the final calls is never scattered.
    calls = cld(maximum(length,values(groups)),width)
    columns = Vector{Vector{String}}()
    for g in sort(collect(values(groups));by=first)
        for i in 1:calls:length(g)
            push!(columns,g[i:min(i+calls-1,end)])
        end
    end
    kept = Set(first.(columns))
    drop = Set(k for (k,q) in owners if !(q in kept))
    filter!(eqs) do e
        l = e["lhs"]
        l isa AbstractString ? !(l in drop) : l["op"] != "faq" || tracer_name(l) in kept
    end
    for k in drop
        delete!(m["variables"],k)
    end
    say("BATCH tracers=$(length(names)) classes=$(sort(length.(collect(values(groups))))) slots=$(length(columns)) calls=$calls")
    return (;doc,columns)
end

function batched_rhs(f!,moves,air,nc,example)
    work = similar(example)
    deriv = similar(example)
    return function (du,u,p,t)
        # Ordinary runs reuse buffers. Other scalar types, including
        # ForwardDiff duals, propagate through these copies unchanged.
        x = eltype(u) == eltype(work) ? work : similar(u,length(work))
        y = eltype(du) == eltype(deriv) ? deriv : similar(du,length(deriv))
        copyto!(x,air.small,u,air.full,nc)
        for (j,batch) in enumerate(moves)
            for (small,full,_) in batch
                copyto!(x,small,u,full,nc)
            end
            f!(y,x,p,t)
            if j==1
                copyto!(du,air.full,y,air.small,nc)
            end
            for (small,full,valid) in batch
                valid && copyto!(du,full,y,small,nc)
            end
        end
        nothing
    end
end

function expand_transport(run,columns)
    small = CellGrid(run.var_map)
    names = sort([reduce(vcat,columns);AIR_FIELD])
    length(unique(names))==length(names) || error("Duplicate transport slot")
    shape = collect(small.shape)
    vm = EA.StateLayout(String[],[q=>(ones(Int,3),shape) for q in names])
    nc = prod(shape)
    src(q) = EA._layout_block(run.var_map,q).base
    dst(q) = EA._layout_block(vm,q).base
    length(run.u0) == (length(columns)+1)*nc || error("Unexpected transport layout")
    air = (small=src(AIR_FIELD),full=dst(AIR_FIELD))
    moves = [[(src(first(c)),dst(c[min(j,end)]),j<=length(c)) for c in columns]
             for j in 1:maximum(length,columns)]
    u0 = similar(run.u0,length(vm))
    copyto!(u0,air.full,run.u0,air.small,nc)
    for batch in moves, (s,d,valid) in batch
        valid && copyto!(u0,d,run.u0,s,nc)
    end
    f! = batched_rhs(only(run.funcs),moves,air,nc,run.u0)
    return merge(run,(;funcs=(f!,),u0,var_map=vm))
end
