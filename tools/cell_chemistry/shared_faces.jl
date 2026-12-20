# Share fluxes between adjacent control volumes, in the symbolic split document
# before EarthSciAST lowering. No replacement floating-point formula or new state.
const AXES_PPM = ("lon","lat","lev")
const PPM_INDEX = ["i","j","k"]
# Expand one level of template bindings. Only fold integer index offsets in
# structural comparisons, never the generated floating point expressions.
function bind_tree(x,env; fold=false)
    x isa AbstractString && return get(env,x,x)
    x isa AbstractVector && return Any[bind_tree(v,env;fold) for v in x]
    x isa AbstractDict || return x
    y=Dict{String,Any}(k=>bind_tree(v,env;fold) for (k,v) in x)
    if fold && get(y,"op","") in ("+","-") && length(y["args"])==2 && all(a->a isa Real,y["args"])
        l,r=y["args"]
        return y["op"]=="+" ? l+r : l-r
    end
    y
end
at_cell(x,dim,i)=bind_tree(x,Dict(PPM_INDEX[dim]=>i);fold=true)
function bind_faces(x,name,found)
    x isa AbstractDict || return x
    if get(x,"name",nothing)=="ppmflux_lev_face_flux"
        push!(found,x)
        wind=x["bindings"]["w"]
        @assert wind["op"]=="index" && length(wind["args"])==4
        return Dict{String,Any}("op"=>"index","args"=>Any[name;wind["args"][2:end]])
    end
    y=copy(x)
    y["args"]=Any[bind_faces(a,name,found) for a in x["args"]]
    return y
end

function factor_stencil!(doc,m,gather,q,d)
    @assert gather["op"]=="index" && gather["args"][2:end]==PPM_INDEX
    grid=first(gather["args"])
    @assert grid["op"]=="makearray" && length(grid["regions"])==length(grid["values"])==7
    axis=AXES_PPM[d]; n=Int(doc["index_sets"][axis]["size"])
    name="Transport3D.ppmface_"*axis*"_"*last(split(q,"."))
    shape=collect(AXES_PPM); shape[d]*="_nodes"
    @assert doc["index_sets"][shape[d]]["size"]==n+1 && !haskey(m["variables"],name)
    # The lower face of each cell defines one field. The exterior high
    # face comes from the final cell. Both end faces are zero vertically.
    defs=Dict{Int,Any}()
    regions=Any[]; values=Any[]
    function emit(bounds,expr)
        push!(regions,bounds)
        ranges=Dict{String,Any}(PPM_INDEX[i]=>bounds[i] for i in 1:3)
        push!(values,Dict{String,Any}("op"=>"faq","ranges"=>ranges,
            "output_idx"=>copy(PPM_INDEX),"args"=>Any[],"expr"=>expr))
    end
    geometries=Dict{Int,Any}()
    interior=nothing
    for (bounds,call) in zip(grid["regions"],grid["values"])
        @assert startswith(call["name"],"ppmflux_D_"*axis*"_") && call["bindings"]["q"]==q
        tpl=m["expression_templates"][call["name"]]["body"]
        @assert tpl["op"]=="faq" && tpl["output_idx"]==PPM_INDEX
        lo,hi=Int.(bounds[d])
        @assert tpl["ranges"][PPM_INDEX[d]]==bounds[d]
        found=Any[]
        geom=bind_faces(bind_tree(tpl["expr"],call["bindings"]),name,found)
        lo<hi && (interior=geom)
        for i in lo:hi
            @assert !haskey(geometries,i)
            geometries[i]=at_cell(geom,d,i)
        end
        low=high=nothing
        for fc in found
            ind=fc["bindings"]["w"]["args"][d+1]
            offset=Int(at_cell(ind,d,lo))-lo
            @assert offset in (0,1)
            if offset==0
                @assert low===nothing
                low=fc
            else
                @assert high===nothing
                high=fc
            end
            for i in lo:hi
                j=Int(at_cell(ind,d,i))
                @assert j==i+offset
                # Check every shared face, including all halo transitions.
                here=at_cell(fc,d,i)
                get!(defs,j,here)==here || error("inconsistent $name at shared face $j")
            end
        end
        @assert (low===nothing)==(d==3 && lo==hi==1)
        @assert (high===nothing)==(d==3 && lo==hi==n)
        emit(bounds,low===nothing ? 0.0 : low)
        if hi==n
            lastbox=deepcopy(bounds)
            lastbox[d]=[n+1,n+1]
            emit(lastbox,high===nothing ? 0.0 : bind_tree(high,Dict(PPM_INDEX[d]=>n)))
        end
    end
    @assert length(defs)==(d==3 ? n-1 : n+1) && length(geometries)==n
    interior === nothing && error("No interior PPM region for $axis")
    # Prove the same divergence expression applies on every region, with
    # explicit zero fluxes at the top and bottom. Preserve operand order.
    for i in 1:n
        actual=geometries[i]
        unif=at_cell(interior,d,i)
        if d==3 && i==1
            @assert unif["op"]=="-" && unif["args"][2]["args"]==[name,"i","j",1]
            unif=first(unif["args"])
        elseif d==3 && i==n
            @assert unif["op"]=="-" && unif["args"][1]["args"]==[name,"i","j",n+1]
            unif["args"][1]=0
        end
        actual==unif || error("different divergence metric at $name $i")
    end
    m["variables"][name]=Dict{String,Any}("type"=>"unknown","shape"=>shape,"units"=>"Pa*ppb/s")
    push!(m["equations"],Dict{String,Any}("lhs"=>name,"rhs"=>Dict{String,Any}(
        "op"=>"makearray","args"=>Any[],"regions"=>regions,"values"=>values)))
    return interior
end

function shared_faces(src)
    doc=deepcopy(src)
    m=doc["models"]["Flattened"]
    states=[eq for eq in m["equations"] if eq["lhs"] isa AbstractDict && eq["lhs"]["op"]=="faq"]
    isempty(states) && error("No lifted PPM tracers")
    tracers = Set{String}()
    for eq in states
        q=tracer_name(eq["lhs"])
        q in tracers && error("Repeated PPM tracer $q")
        push!(tracers,q)
        m["variables"][q]["shape"] == collect(AXES_PPM) || error("Invalid PPM grid for $q")
        # Dq = (-(Dx+Dy+Dz) + q div M)/m + mixing. Only factor Dx,Dy,Dz.
        sum3=eq["rhs"]["expr"]["args"][1]["args"][1]["args"][1]["args"][1]
        @assert sum3["op"]=="+" && length(sum3["args"])==3
        sum3["args"]=Any[factor_stencil!(doc,m,a,q,i) for (i,a) in enumerate(sum3["args"])]
    end
    say("FACES $(length(tracers)*length(AXES_PPM)) symbolic arrays, all shared face and boundary checks passed")
    doc
end
