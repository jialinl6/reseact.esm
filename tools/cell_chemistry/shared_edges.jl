# A PPM interpolated edge is used by the two parabolas that touch it and by
# adjacent face fluxes. Share those values too, before the original limiters.
function expand_ppm(m,call,expected)
    @assert call["op"]=="apply_expression_template" && call["name"]==expected
    template=m["expression_templates"][expected]
    @assert Set(template["params"])==Set(keys(call["bindings"]))
    bind_tree(template["body"],call["bindings"])
end

function edge_read(name,d,delta)
    idx=Any[PPM_INDEX...]
    if delta!=0
        idx[d]=Dict{String,Any}("op"=>delta==1 ? "+" : "-","args"=>Any[idx[d],1])
    end
    Dict{String,Any}("op"=>"index","args"=>Any[name;idx])
end

function factor_edges!(m,eq,d,n)
    name=replace(eq["lhs"],".ppmface_"=>".ppmedge_")
    @assert !haskey(m["variables"],name)
    grid=eq["rhs"]
    edges=deepcopy(grid)
    defs=Dict{Int,Any}()
    for (box,v,edge) in zip(grid["regions"],grid["values"],edges["values"])
        lo,hi=Int.(box[d])
        fc=v["expr"]
        if fc==0
            @assert d==3 && lo==hi && lo in (1,n+1)
            continue
        end
        flux=expand_ppm(m,fc,"ppmflux_lev_face_flux")
        @assert flux["op"]=="+" && length(flux["args"])==2
        for (side,part) in enumerate(flux["args"])
            @assert part["op"]=="*" && length(part["args"])==2
            cell=expand_ppm(m,part["args"][2],side==1 ? "ppmflux_lev_cell_aR" : "ppmflux_lev_cell_aL")
            @assert cell["name"]==(side==1 ? "ppm_limit_right" : "ppmflux_limit_left")
            b=cell["bindings"]
            for (key,offset) in (("ql",side-2),("qr",side-1))
                formula=b[key]
                @assert formula["name"]=="ppm_lev_edge_mono"
                # The two horizontal halo edges outside the face grid are
                # only needed once. Keep those original calls inline.
                if lo+offset<1 || hi+offset>n+1
                    @assert lo==hi && d!=3
                    continue
                end
                for i in lo:hi
                    f=i+offset
                    here=at_cell(formula,d,i)
                    get!(defs,f,here)==here || error("inconsistent $name at edge $f")
                end
                if side==1 && offset==0
                    edge["expr"]=formula
                end
                b[key]=edge_read(name,d,offset)
            end
            part["args"][2]=cell
        end
        v["expr"]=flux
    end
    @assert length(defs)==n+1
    # Vertical end fluxes are zero. Their interpolated edges are still
    # used to limit the parabolas in the first and last cells.
    for (box,v) in zip(edges["regions"],edges["values"])
        lo,hi=Int.(box[d])
        if v["expr"]==0
            @assert d==3 && lo==hi && lo in (1,n+1)
            v["expr"]=defs[lo]
        end
        for i in lo:hi
            @assert at_cell(v["expr"],d,i)==defs[i]
        end
    end
    meta=deepcopy(m["variables"][eq["lhs"]])
    meta["units"]="ppb"
    m["variables"][name]=meta
    push!(m["equations"],Dict{String,Any}("lhs"=>name,"rhs"=>edges))
end

function shared_edges!(doc)
    m=doc["models"]["Flattened"]
    fluxes=filter(x->x["lhs"] isa String && startswith(x["lhs"],"Transport3D.ppmface_"),m["equations"])
    tracers = [tracer_name(eq["lhs"]) for eq in m["equations"]
               if eq["lhs"] isa AbstractDict && eq["lhs"]["op"]=="faq"]
    expected = Set("Transport3D.ppmface_"*axis*"_"*last(split(q,"."))
                   for q in tracers for axis in AXES_PPM)
    length(fluxes) == length(expected) && Set(eq["lhs"] for eq in fluxes) == expected ||
        error("Expected one PPM face field per tracer and axis")
    for eq in fluxes
        d=only(i for i in 1:3 if endswith(m["variables"][eq["lhs"]]["shape"][i],"_nodes"))
        factor_edges!(m,eq,d,Int(doc["index_sets"][AXES_PPM[d]]["size"]))
    end
    say("EDGES $(length(fluxes)) symbolic arrays, all interpolation and boundary checks passed")
    doc
end
