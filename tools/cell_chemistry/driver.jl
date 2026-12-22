using Printf: @sprintf
# Independent cells. Input and state order come from the compiled documents.
include("cell_inputs.jl")
include("ros23.jl")

# Numerical coverage is narrower than the layouts supported by the solver.
# Keep this check separate from the structural and algorithm requirements.
function warn_cell_coverage(; model, bundled, res, origin, dims, rtol, atol)
    outside = String[]
    realpath(model) == realpath(bundled) || push!(outside, "model=$model")
    if res != "0.5x0.625_NA" || origin != (8,29) || dims != (94,51,30)
        push!(outside, "grid=$res origin=$origin dimensions=$dims")
    end
    if rtol != 1e-2 || atol != 1e-6
        push!(outside, "chemistry rtol=$rtol atol=$atol")
    end
    if !isempty(outside)
        details = join(outside, ", ")
        @warn string("Independent chemistry outside the validated configuration ($details). ",
                     "The $(CELL_H_MAX) s cap and decay limit were checked over multiple days ",
                     "with the bundled reseact.esm on the standard 94 × 51 × 30 North America ",
                     "grid at rtol=1e-2 and atol=1e-6 ppb. Continuing this run. ",
                     "Check against a tighter reference before using the results.")
    end
    return nothing
end

function validate_cell_mode()
    POLYESTER_OK || error("Independent chemistry requires Polyester")
    MACRO_DT == 300. && SOLVE_SECS > 0 && iszero(rem(SOLVE_SECS, MACRO_DT)) ||
        error("Independent chemistry needs complete 300 s split steps")
    JACMODE == "sym" && !JAC_CHECK || error("Independent chemistry needs the symbolic Jacobian without the grid-only JAC_CHECK")
    all(x -> isfinite(x) && x > 0, (RTOL_CHEM,ATOL_CHEM)) ||
        error("Independent chemistry requires positive finite tolerances")
    isempty(get(ENV,"RESEACT_STEP_TRACE","")) || error("STEP_TRACE records shared steps only")
    for (key, expected) in (
            "TRANS_ALG"=>"ssprk22", "FORCING_TIME"=>"midstep", "TRANSPORT_FORCING_TIME"=>"midstep",
            "CHEM_ALG"=>"rosenbrock23", "KEEP_SOLVER"=>"2", "FIRST_DT"=>"macro,first",
            "CHEM_CONTROL"=>"standard", "CHEM_NORM"=>"cell", "CHEM_STEP"=>"library",
            "W_BUILD"=>"generic", "CHEM_LOOP"=>"library", "BAND"=>"csr")
        actual = lowercase(get(ENV, "RESEACT_" * key, expected))
        actual == expected || error("RESEACT_CELL_CHEM=$CELL_CHEM is incompatible with RESEACT_$key=$actual")
    end
    parse(Float64,get(ENV,"RESEACT_CHEM_JAC_GTOL","0.03")) == 0.03 ||
        error("CHEM_JAC_GTOL only applies to the shared solver")
    warn_cell_coverage(;model=MODEL, bundled=joinpath(REPO,"reseact.esm"), res=RES,
        origin=(SLICE.lon0,SLICE.lat0), dims=(GRID_MP["NLON"],GRID_MP["NLAT"],NLEV_EFF),
        rtol=RTOL_CHEM, atol=ATOL_CHEM)
end

function build_cell_split(grid,source,perm,state,transport,model)
    cell = mktempdir() do dir
        cell_model(joinpath(dir, "cell_chem.esm"), model, MODEL)
    end
    build_measure("cell_jacobian")
    doc,targets,fixed,literal = input_document(source,model,cell)
    if grid.var_map isa CellGrid
        prune_unread_observeds!(doc,"")
    end
    fields = input_program(doc,targets,fixed,literal,cell,grid,perm)
    build_measure("inputs"; collect_heap=true)
    chem = cell_solver(cell,fields,perm,ATOL_CHEM,RTOL_CHEM,MACRO_DT; lu=Symbol(CHEM_LU))
    build_measure("workers")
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
    start = CELL_PROFILE ? time_ns() : 0x0000000000000000
    OpSplit._direct_restart!(it,t,tf,(),())
    n0,r0 = it.stats.naccept,it.stats.nreject
    passed,_ = OpSplit._direct_half!(it,state,t,dt,0.,nothing,'T',t)
    passed && it.t==tf && it.stats.naccept==n0+1 && it.stats.nreject==r0 ||
        error("SSPRK22 transport failed at t=$t")
    trans = CELL_PROFILE ? time_ns() : start
    extract!(chem.src,mid)
    inputs = CELL_PROFILE ? time_ns() : start
    chemistry!(state,it.u,chem,mid,dt)
    reacted = CELL_PROFILE ? time_ns() : start
    round(tf;digits=6) in stops && refresh!(tf)
    if CELL_PROFILE
        finish = time_ns()
        say(@sprintf("PHASE t=%.0f transport=%.6f inputs=%.6f chemistry=%.6f refresh=%.6f", tf, (trans-start)*1e-9, (inputs-trans)*1e-9, (reacted-inputs)*1e-9, (finish-reacted)*1e-9))
    end
    return (;u=state,naT=1,nrT=0,naC=sum(chem.na),nrC=sum(chem.nr),
            retcode=SciMLBase.ReturnCode.Success)
end
