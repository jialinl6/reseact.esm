# Independent SuperFast cells, using shared symbolic transport faces and edges.
# Input and state order are derived from the compiled documents.
include("shared_faces.jl")
include("shared_edges.jl")
include("cell_inputs.jl")
include("ros23.jl")

function validate_cell_mode()
    POLYESTER_OK || error("Independent chemistry requires Polyester")
    realpath(MODEL) == realpath(joinpath(REPO,"reseact.esm")) ||
        error("Only the bundled SuperFast document supports independent cells")
    RES == "0.5x0.625_NA" && GRID_MP["NLON"] == 94 && GRID_MP["NLAT"] == 51 && NLEV_EFF == 30 ||
        error("The independent-cell option is tested on the 94 × 51 × 30 North America grid")
    MACRO_DT == 300. && SOLVE_SECS > 0 && iszero(rem(SOLVE_SECS, MACRO_DT)) ||
        error("Independent chemistry needs complete 300 s split steps")
    JACMODE == "sym" && !JAC_CHECK || error("Independent chemistry needs the symbolic Jacobian without the grid-only JAC_CHECK")
    RTOL_CHEM == 1e-2 && ATOL_CHEM == 1e-6 || error("The tested cell tolerances are 1e-2 and 1e-6 ppb")
    isempty(get(ENV,"RESEACT_STEP_TRACE","")) || error("STEP_TRACE records shared steps only")
    for (key, expected) in (
            "TRANS_ALG"=>"ssprk22", "FORCING_TIME"=>"midstep", "TRANSPORT_FORCING_TIME"=>"midstep",
            "CHEM_ALG"=>"rosenbrock23", "KEEP_SOLVER"=>"2", "FIRST_DT"=>"macro,first",
            "CHEM_CONTROL"=>"standard", "CHEM_NORM"=>"cell", "CHEM_STEP"=>"library",
            "W_BUILD"=>"generic", "CHEM_LOOP"=>"library")
        actual = lowercase(get(ENV, "RESEACT_" * key, expected))
        actual == expected || error("RESEACT_CELL_CHEM=$CELL_CHEM is incompatible with RESEACT_$key=$actual")
    end
    parse(Float64,get(ENV,"RESEACT_CHEM_JAC_GTOL","0.03")) == 0.03 ||
        error("CHEM_JAC_GTOL only applies to the shared solver")
end

function build_cell_split(grid,source,perm,state,transport)
    cell = mktempdir() do dir
        cell_model(joinpath(dir, "cell_chem.esm"))
    end
    doc,targets,fixed = input_document(source,cell.p)
    fields = input_program(doc,targets,fixed,cell,grid,perm)
    chem = cell_solver(cell,fields,perm,ATOL_CHEM,RTOL_CHEM,MACRO_DT)
    stops = Set(round.(grid.tstops; digits=6))
    TFORCE[] = T0+MACRO_DT/2
    it = OpSplit._direct_build(SciMLBase.ODEFunction(transport),state,T0,MACRO_DT,
                               grid.p,TRANS_FIXED,:default;adaptive=false)
    return (;it,chem,stops)
end

# A failed attempt is retried within that cell. Abort on a stalled cell or
# failed transport step. A retry of the full grid would require rolling back
# every cell's controller state and the forcing buffers.
function advance_cells!(solver,state,t,tf,mid,refresh!)
    (;it,chem,stops) = solver
    dt = tf-t
    @assert dt == MACRO_DT && mid == t+dt/2
    OpSplit._direct_restart!(it,t,tf,(),())
    n0,r0 = it.stats.naccept,it.stats.nreject
    passed,_ = OpSplit._direct_half!(it,state,t,dt,0.,nothing,'T',t)
    passed && it.t==tf && it.stats.naccept==n0+1 && it.stats.nreject==r0 ||
        error("SSPRK22 transport failed at t=$t")
    extract!(chem.src,mid)
    chemistry!(state,it.u,chem,mid,dt)
    round(tf;digits=6) in stops && refresh!(tf)
    return (;u=state,naT=1,nrT=0,naC=sum(chem.na),nrC=sum(chem.nr),
            retcode=SciMLBase.ReturnCode.Success)
end
