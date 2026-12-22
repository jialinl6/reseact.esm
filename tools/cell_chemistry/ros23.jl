# Autonomous Rosenbrock23. Based on OrdinaryDiffEqRosenbrock 1.31.1
# rosenbrock_perform_step.jl and the runner's fused step for identity mass matrix.
# The error norm includes the unchanged air mass (zero error), as on the grid.
using SparseArrays: nzrange
import OrdinaryDiffEqRosenbrock, LinearSolve
@assert pkgversion(OrdinaryDiffEqRosenbrock) == v"1.31.1"
const CELL_TAB = OrdinaryDiffEqRosenbrock.Rosenbrock23Tableau(Float64)
const CELL_H_MAX = 75.0
const CELL_RULE = Val(Symbol(CELL_CHEM))
const CELL_PIVOT = LinearSolve.GenericLUFactorization().pivot
include("cell_matrix.jl")

# Each worker owns its generated functions (they cache parameter-dependent terms)
# and all mutable scratch. Only immutable indexing data and forcing are shared.
function reaction_plan(cell,perm)
    pos = species_positions(cell,perm)
    band = cell.band
    idx = Dict(k=>i for (i,k) in enumerate(keys(cell.p)))
    jp = [idx[k] for k in keys(band.pJ)]
    proto = band.prototype
    size(proto) == (length(pos),length(pos)) || error("Inconsistent cell Jacobian dimensions")
    columns = [j for j in 1:size(proto,2) for _ in nzrange(proto,j)]
    scatter = [(s,proto.rowval[q],columns[q]) for (s,q) in band.scatter]
    return (;pos,jp,scatter,umap=band.umap,stride=perm.NS)
end

function cell_worker(cell,constants; mat=dense_cell(length(cell.u0)))
    n = length(cell.u0)
    vec() = zeros(n)
    return (;f! = deepcopy(cell.f!), fj! = deepcopy(cell.band.fJ),
            x=vec(), y=vec(), f0=vec(), f1=vec(), f2=vec(),
            k1=vec(), k2=vec(), k3=vec(), b=vec(),
            uj=copy(cell.band.uj), dj=similar(cell.band.uj),
            p=copy(constants), pj=zeros(length(cell.band.pJ)),
            mat)
end

@inline function bind_cell!(w,plan,src,c)
    load_params!(w.p,src,c)
    @inbounds for i in eachindex(plan.jp)
        w.pj[i] = w.p[plan.jp[i]]
    end
end

# Keep x and f0 intact until this attempt has passed the error test.
OrdinaryDiffEqRosenbrock.@muladd function attempt!(w,plan,t,h,atol,rtol,::Val{rule}) where {rule}
    (;x,y,f0,f1,f2,k1,k2,k3,b,mat,p) = w
    shift = -inv(h*CELL_TAB.d)
    factor_cell!(mat,x,w,plan,t,shift) || return Inf
    solve_cell!(k1,mat,f0)
    @inbounds for i in eachindex(x)
        k1[i] *= shift
        y[i] = x[i] + (h/2)*k1[i]
    end
    w.f!(f1,y,p,t)
    @inbounds for i in eachindex(x)
        b[i] = f1[i]-k1[i]
    end
    solve_cell!(k2,mat,b)
    @inbounds for i in eachindex(x)
        k2[i] = k2[i]*shift + k1[i]
        y[i] = x[i] + h*k2[i]
    end
    w.f!(f2,y,p,t)
    @inbounds for i in eachindex(x)
        b[i] = f2[i] - CELL_TAB.c₃₂*(k2[i]-f1[i]) - 2*(k1[i]-f0[i])
    end
    solve_cell!(k3,mat,b)
    total = 0.
    peak = 0.
    @inbounds for i in eachindex(x)
        err = (h/6)*(k1[i]-2*k2[i]+k3[i]*shift)
        if rule === :combined
            scale = atol + rtol*abs(y[i])
            peak = max(peak,abs(err/scale))
        else
            scale = atol + rtol*max(abs(x[i]),abs(y[i]))
            total += abs2(err/scale)
        end
        # Accept consumption of at most (abs(x) + atol)/2 per step.
        # Cubing the ratio makes the controller's cube root linear in it.
        drop = 2*(x[i]-y[i])/(abs(x[i])+atol)
        peak = max(peak,drop*drop*drop)
    end
    return max(peak,sqrt(total/plan.stride))
end

# Installed PIController with beta1=1/3, beta2=0. The implicit solver
# leaves dt unchanged for q in [1,1.2]. Only the very first acceptance
# of the retained solver uses qmax=10000. A zero guess marks that start.
@inline function proposal(h,e,initial)
    qmin = initial ? 1e-4 : 0.1
    q = iszero(e) ? qmin : isfinite(e) ?
        clamp(OrdinaryDiffEqRosenbrock.OrdinaryDiffEqCore.fastpower(e,1/3)/0.9,qmin,5.) : 5.
    return e<=1 && 1.0<=q<=1.2 ? h : h/q
end
function integrate_cell!(w,plan,t,dt,guess,atol,rtol,rule=CELL_RULE)
    w.f!(w.f0,w.x,w.p,t)
    elapsed = 0.; accepted = rejected = 0; largest = 0.; first = 0.
    h = iszero(guess) ? dt : min(dt,guess)
    while elapsed < dt
        h = min(h,dt-elapsed,CELL_H_MAX)
        h > 0 && elapsed+h > elapsed && accepted+rejected < 10000 ||
            error("Rosenbrock23 stalled at tforce=$t offset=$elapsed h=$h")
        e = attempt!(w,plan,t,h,atol,rtol,rule)
        if e <= 1.0
            accepted += 1
            elapsed = h == dt-elapsed ? dt : elapsed+h
            largest = max(largest,e)
            copyto!(w.x,w.y)
            copyto!(w.f0,w.f2)
            h = proposal(h,e,iszero(guess) && accepted==1)
            accepted == 1 && (first = min(dt,h,CELL_H_MAX))
        else
            rejected += 1
            h = proposal(h,e,false)
        end
    end
    return (;accepted,rejected,first,largest)
end

function cell_solver(cell,src,perm,atol,rtol,dt; nt=Threads.nthreads(), lu=:dense)
    lu in (:dense,:sparse) || error("The cell matrix must be dense or sparse, got $lu")
    plan = reaction_plan(cell,perm)
    ns = length(plan.pos)
    shared = lu === :sparse ? sparse_cell_pattern(plan.scatter,ns) : nothing
    workers = [cell_worker(cell,src.constants; mat=lu === :sparse ? sparse_cell(shared) : dense_cell(ns)) for _ in 1:nt]
    say("CELL linear solver $lu LU, n=$ns, stored entries=$(length(cell.band.prototype.nzval)), workers=$nt")
    lu === :sparse && say("CELL sparse pattern: $(shared.pat.nnz) entries with fill, $(length(shared.pat.lpos)) eliminations, " *
        "$(length(shared.pat.uij)) updates per factorization, self-check $(round(shared.check,sigdigits=2))")
    n = perm.NC
    # RuntimeGeneratedFunctions looks up the original bodies through weak
    # references during compilation. Retain those originals alongside copies.
    return (;owners=(cell.f!,cell.band.fJ),workers,plan,src,atol,rtol,n,guesses=zeros(n),na=zeros(Int,n),nr=zeros(Int,n),
            errors=zeros(n),cursor=Threads.Atomic{Int}(1))
end

function cell_batch!(out,u,a,t,dt,worker)
    w = a.workers[worker]
    pos = a.plan.pos
    while true
        lo = Threads.atomic_add!(a.cursor,32)
        lo > a.n && break
        for c in lo:min(lo+31,a.n)
            off = (c-1)*a.plan.stride
            @inbounds for i in eachindex(pos)
                w.x[i] = u[off+pos[i]]
            end
            bind_cell!(w,a.plan,a.src,c)
            stats = integrate_cell!(w,a.plan,t,dt,a.guesses[c],a.atol,a.rtol)
            a.guesses[c] = stats.first
            a.na[c] = stats.accepted
            a.nr[c] = stats.rejected
            a.errors[c] = stats.largest
            @inbounds for i in eachindex(pos)
                out[off+pos[i]] = max(0.,w.x[i])
            end
        end
    end
    nothing
end

function chemistry!(out,u,a,t,dt)
    # Preserve air mass and the runner's end-of-macro-step clamp.
    copyto!(out,u)
    a.cursor[] = 1
    Polyester.@batch for worker in 1:length(a.workers)
        cell_batch!(out,u,a,t,dt,worker)
    end
    @assert maximum(a.errors) <= 1 && minimum(a.na)>0 && all(isfinite,out)
    nothing
end
