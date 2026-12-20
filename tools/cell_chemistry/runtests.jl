# julia --project=run-model-jl -t 4 tools/cell_chemistry/runtests.jl
using Test, SparseArrays, LinearAlgebra, Polyester, JSON3
import EarthSciAST as EA
include(joinpath(@__DIR__,"..","rx_band_program.jl"))
include(joinpath(@__DIR__,"..","..","prototypes","reseact_3d_chem","blockdiag_local.jl"))
using .BlockDiag
const CELL_CHEM = "absolute"
say(s) = nothing
include("cell_document.jl")
include("driver.jl")

@testset "Independent chemistry validation warning" begin
    baseline = (;model=(@__FILE__), bundled=(@__FILE__), res="0.5x0.625_NA",
                origin=(8,29), dims=(94,51,30), rtol=1e-2, atol=1e-6)
    @test_logs warn_cell_coverage(;baseline...)
    for (change, pattern) in (
            ((;model=joinpath(@__DIR__, "driver.jl")), r"model=.*driver\.jl"),
            ((;res="4x5"), r"grid=4x5"),
            ((;origin=(9,29)), r"origin="),
            ((;dims=(94,51,29)), r"dimensions="),
            ((;rtol=1e-4), r"rtol=0.0001"),
            ((;atol=1e-9), r"atol=1.0e-9"))
        config = merge(baseline,change)
        @test_logs (:warn,pattern) warn_cell_coverage(;config...)
    end
    config = merge(baseline,(;res="4x5",rtol=1e-4))
    @test_logs (:warn,r"grid=4x5.*rtol=0.0001.*75.0 s cap") warn_cell_coverage(;config...)
end

@testset "Pointwise chemistry selection" begin
    lift = Dict{String,Any}("type"=>"operator_compose","systems"=>["Gas","Transport3D"],
                           "lifting"=>"pointwise")
    sink = Dict{String,Any}("type"=>"operator_compose","systems"=>["Gas","Loss"],
                           "translate"=>Dict("Gas.X"=>"Loss.X"))
    source = Dict("type"=>"operator_compose","systems"=>["Source","Gas"])
    other = Dict("type"=>"operator_compose","systems"=>["A","B"])
    spec = Dict("ref"=>"../gas.esm")
    models = Dict{String,Any}("Gas"=>spec,"Loss"=>Dict("ref"=>"sink.esm"),
                              "Source"=>Dict("variables"=>Dict()),"Transport3D"=>Dict())
    model = Dict{String,Any}("esm"=>"2.0.0","models"=>models,
                             "coupling"=>Any[sink,source,lift,other])
    for section in ("models","reaction_systems")
        if section == "reaction_systems"
            model[section] = Dict("Gas"=>pop!(models,"Gas"))
        end
        doc = cell_document(model,"input/run.esm","tmp/cell.esm")
        @test cell_components(model).root == "Gas"
        @test doc["coupling"] == [sink,source]
        @test doc[section]["Gas"]["ref"] == "../gas.esm"
        @test doc["models"]["Loss"]["ref"] == "../input/sink.esm"
        @test models["Loss"]["ref"] == "sink.esm"
        @test doc["models"]["Source"] == models["Source"]
        @test !haskey(doc["models"],"Transport3D")
    end
    push!(model["coupling"],lift)
    @test_throws ErrorException cell_components(model)
    pop!(model["coupling"])
    lift["lifting"] = "other"
    @test_throws ErrorException cell_components(model)
    lift["lifting"] = "pointwise"
    delete!(models,"Loss")
    @test_throws ErrorException cell_components(model)
end

@testset "Field and scalar parameter layout" begin
    edge(to) = Dict("type"=>"variable_map","to"=>to,"from"=>"Met.T","transform"=>"param_to_var")
    model = Dict("coupling"=>[edge("Gas.Y"),edge("Gas.X"),edge("Other.X")])
    p = NamedTuple{Symbol.(("Gas.X","Gas.K","Gas.Y"))}((0.,0.,0.))
    fields,sources,fixed = input_map(model,p)
    @test fields == ["Gas.X","Gas.Y"]
    @test sources == ["Met.T","Met.T"]
    @test fixed == ["Gas.K"]
    grid(k) = NamedTuple{(Symbol("Gas.K"),)}((k,))
    slots,constants = cell_parameters(p,grid(4.),fields,fixed)
    load_params!(constants,(;slots,buffer=[1. 3.;2. 5.]),2)
    @test constants == [3.,4.,5.]
    @test_throws ErrorException cell_parameters(p,(;),fields,fixed)
    @test_throws ErrorException cell_parameters(p,grid([4.]),fields,fixed)
    @test_throws ErrorException cell_parameters(p,grid(NaN),fields,fixed)
    push!(model["coupling"],edge("Gas.X"))
    @test_throws ErrorException input_map(model,p)
    pop!(model["coupling"])
    model["coupling"][1]["transform"] = "other"
    @test_throws ErrorException input_map(model,p)
end

# Linear growth gives an analytic check for every species and lets us test
# the RMS separately from the decay guard. Use a different rate in each cell.
growth!(du,u,p,t) = (du .= p[1] .* u)
diagonal!(du,u,p,t) = fill!(du,p[1])
function fixture(n,nc)
    names = ["Gas.Q$i" for i in 1:n]
    bases = insert!(reverse(names),2,"Transport3D.m")
    perm = (;bases,NS=n+1,NC=nc,N=(n+1)*nc,base_pos=Dict(b=>i for (i,b) in enumerate(bases)))
    p = (;rate=0.)
    band = (;prototype=spdiagm(0=>ones(n)),scatter=[(i,i) for i in 1:n],
            pJ=p,umap=collect(1:n),uj=zeros(n),fJ=diagonal!)
    cell = (;u0=zeros(n),vm=Dict(q=>i for (i,q) in enumerate(names)),f! = growth!,p,band)
    src = (;slots=[1],constants=[0.],buffer=reshape(collect(1:nc).*1e-6,1,nc))
    return cell,src,perm
end

@testset "Independent cells, $n species" for n in (2,30)
    nc = 73 # crosses the worker batch boundary twice
    cell,src,perm = fixture(n,nc)
    a = cell_solver(cell,src,perm,1e-6,1e-2,300.)
    @test diagnostic_range(perm,"Q$n") == 1:perm.NS:perm.N
    @test_throws ErrorException diagnostic_range(perm,"missing")
    @test a.plan.pos == [perm.base_pos["Gas.Q$i"] for i in 1:n]
    @test_throws ErrorException species_positions(cell,merge(perm,(;NS=n)))
    initial = collect(1.0:perm.N)
    out = similar(initial)
    chemistry!(out,initial,a,150.,300.)
    @test all(==(4),a.na) && all(iszero,a.nr)
    for c in 1:nc
        off = (c-1)*perm.NS
        @test out[off+2] == initial[off+2]
        ids = off .+ a.plan.pos
        @test out[ids] ≈ initial[ids] .* exp(300 * src.buffer[1,c]) rtol=1e-7
    end
    w = first(a.workers)
    bind_cell!(w,a.plan,src,nc)
    w.f!(w.f0,w.x,w.p,0.)
    h = 75.
    e = attempt!(w,a.plan,0.,h,a.atol,a.rtol,Val(:absolute))
    shift = -inv(h*CELL_TAB.d)
    err = (h/6) .* (w.k1 .- 2 .* w.k2 .+ shift .* w.k3)
    scale = a.atol .+ a.rtol .* max.(abs.(w.x),abs.(w.y))
    @test e ≈ sqrt(sum(abs2,err ./ scale)/(n+1)) rtol=1e-8
end

@testset "Symbolic two-species model" begin
    # X -> Y with a field-driven loss rate. No reaction_systems section.
    model = JSON3.read(raw"""
    {
      "esm":"2.0.0",
      "models":{
        "Gas":{
          "variables":{
            "X":{"type":"unknown","units":"ppb","default":2.0},
            "Y":{"type":"unknown","units":"ppb","default":1.0},
            "k":{"type":"parameter","units":"1/s","default":0.25}
          },
          "equations":[
            {"lhs":{"op":"D","wrt":"t","args":["X"]},
             "rhs":{"op":"*","args":[{"op":"-","args":["k"]},"X"]}},
            {"lhs":{"op":"D","wrt":"t","args":["Y"]},
             "rhs":{"op":"*","args":["k","X"]}}
          ]
        },
        "Transport3D":{}
      },
      "coupling":[
        {"type":"variable_map","from":"Met.rate","to":"Gas.k","transform":"param_to_var"},
        {"type":"operator_compose","systems":["Gas","Transport3D"],"lifting":"pointwise"}
      ]
    }
    """,Dict{String,Any})
    cell = mktempdir() do dir
        cell_model(joinpath(dir,"cell.esm"),model,"inline.esm")
    end
    perm = (;NS=3,base_pos=Dict("Gas.Y"=>1,"Transport3D.m"=>2,"Gas.X"=>3))
    plan = reaction_plan(cell,perm)
    fields,sources,fixed = input_map(model,cell.p)
    @test sources == ["Met.rate"] && isempty(fixed)
    slots,constants = cell_parameters(cell.p,(;),fields,fixed)
    w = cell_worker(cell,constants)
    bind_cell!(w,plan,(;slots,buffer=fill(0.5,1,1)),1)
    order = [cell.vm["Gas.X"],cell.vm["Gas.Y"]]
    w.x[order] = [2.,1.]
    w.f!(w.f0,w.x,w.p,0.)
    cell_jac!(w.W,w.x,w,plan,0.)
    @test w.f0[order] == [-1.,1.]
    @test w.W[order,order] == [-0.5 0.;0.5 0.]
end
