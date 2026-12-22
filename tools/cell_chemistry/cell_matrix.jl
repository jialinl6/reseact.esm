# One cell's matrix W = J - I/(h d): assembly, factorization and solve, for the independent cells of ros23.jl.
#   dense   a full n x n matrix with a pivoted LU (LinearSolve's generic LU, BlockDiag's solve)
#   sparse  the values of one pattern shared by every cell (prototypes/reseact_3d_chem/sparse_block.jl): the symbolic
#           Jacobian's entries, the diagonal and the fill of an LU without pivoting, in a Markowitz species order, with
#           a precomputed elimination program, as KPP does for GEOS-Chem. For large mechanisms (RESEACT_CHEM_LU=sparse).
# Both take the same Jacobian values. They agree to round-off per solve, not bit for bit (other pivots and order).
struct DenseCell
    W::Matrix{Float64}
    piv::Vector{Int}
end
struct SparseCell
    v::Matrix{Float64}                   # one column: the shared kernels index [slot, block]
    pat::BlockSparsePattern
    slots::Vector{Tuple{Int,Int}}        # (Jacobian value, slot of the pattern)
end

function sparse_cell_pattern(scatter,n)
    pat = BlockSparsePattern(n,[(i,j) for (_,i,j) in scatter]; order=:markowitz)
    check = bs_selfcheck(pat)
    check < 1e-8 || error("The self-check of the sparse elimination program failed ($check)")
    return (;pat,slots=[(s,pat.lookup[i,j]) for (s,i,j) in scatter],check)
end
dense_cell(n) = DenseCell(zeros(n,n),zeros(Int,n))
sparse_cell(p) = SparseCell(zeros(p.pat.nnz,1),p.pat,p.slots)

# Values of the symbolic Jacobian at x, in w.dj.
@inline function jac_values!(x,w,plan,t)
    @inbounds for i in eachindex(x)
        w.uj[plan.umap[i]] = x[i]
    end
    w.fj!(w.dj,w.uj,w.pj,t)
    nothing
end
function cell_jac!(J::Matrix,x,w,plan,t)
    jac_values!(x,w,plan,t)
    fill!(J,0.)
    @inbounds for (s,i,j) in plan.scatter
        J[i,j] += w.dj[s]
    end
    nothing
end

# Assemble W and factorize it in place. False if a pivot is zero (or, sparse, not finite).
@inline function factor_cell!(m::DenseCell,x,w,plan,t,shift)
    W = m.W
    cell_jac!(W,x,w,plan,t)
    @inbounds for i in eachindex(x)
        W[i,i] += shift
    end
    lu = LinearSolve.generic_lufact!(W,CELL_PIVOT,m.piv;check=false)
    return iszero(lu.info)
end
@inline solve_cell!(k,m::DenseCell,b) = BlockDiag.ldiv_factors!(k,m.W,m.piv,b)

@inline function factor_cell!(m::SparseCell,x,w,plan,t,shift)
    jac_values!(x,w,plan,t)
    v = m.v
    fill!(v,0.)
    @inbounds for (s,q) in m.slots
        v[q,1] += w.dj[s]
    end
    @inbounds for q in m.pat.diag
        v[q,1] += shift
    end
    return iszero(_bs_factor!(v,1,m.pat))
end
@inline function solve_cell!(k,m::SparseCell,b)
    copyto!(k,b)
    _bs_solve!(k,0,m.v,1,m.pat)
end
