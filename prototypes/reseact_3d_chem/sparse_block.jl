# SPARSE PER-CELL CHEMISTRY MATRICES (RESEACT_CHEM_LU=sparse).
#
# The chemistry Jacobian is block-diagonal: one NS x NS block per cell, every block with the same sparsity pattern
# (the band program's). BlockDiagonal stores every block DENSE and factorises it with a dense pivoted LU. For a large
# mechanism that is most of the memory and the time: GEOS-Chem's fullchem block is 272 x 272 with 3,057 structural
# nonzeros (4 %), so a dense copy of all blocks at 0.5 x 0.625 is about 85 GB and one factorisation about 7 million
# operations per cell.
#
# BlockSparse stores each block as the values of ONE shared pattern: the Jacobian's nonzeros, the diagonal, and the
# fill-in of the LU factorisation without pivoting, in a fill-reducing order of the species. The factorisation is a
# precomputed elimination program (index arrays computed once from the pattern), run per cell in place; the solves
# are the matching forward and back substitutions. This is what KPP generates for GEOS-Chem's own chemistry (a
# sparse LU of W in a reordered species list, no pivoting), written as data instead of generated statements.
#
# No pivoting: W = J - I/(g dt). Its diagonal carries -1/(g dt) on top of each species' own (non-positive) loss
# term, the setting KPP and GEOS-Chem factor without pivoting. A zero or non-finite pivot is reported through
# `info` (the factorisation's issuccess is false), and the solver library then rejects the attempt and shrinks the
# step, as it does for a failed dense factorisation.
#
# Generic in the element type (the elimination program is index arithmetic and +, -, *, /), so it differentiates
# as the dense LU does. The arithmetic differs from the dense pivoted LU in order and pivots, so the numbers agree
# to round-off per solve, not bit for bit.
#
# Requires, in scope: BlockDiag (blockdiag_local.jl: MapPolyester, map_closure_to_range, and the ArrayInterface it
# loads), LinearSolve, LinearAlgebra, and OrdinaryDiffEqRosenbrock (for jacobian2W!).

"""
    BlockSparsePattern

The shared pattern of every cell's block, in a fill-reducing species order, with the elimination program.
`perm[k]` is the original species index at position k of that order; `lookup[i, j]` is the value slot of the
original entry (i, j) (0 if it is outside the pattern).
"""
struct BlockSparsePattern
    n::Int
    perm::Vector{Int}
    iperm::Vector{Int}
    nnz::Int
    rowptr::Vector{Int}          # CSR over the permuted rows, columns ascending
    colval::Vector{Int}          # permuted column of each slot
    colorig::Vector{Int}         # original column of each slot (perm[colval])
    diag::Vector{Int}            # slot of (k, k), permuted k
    lookup::Matrix{Int}          # original (i, j) -> slot
    # elimination program: for e in eachindex(lpos): l = v[lpos[e]] / v[lpiv[e]]; v[lpos[e]] = l;
    #                      for u in uptr[e]:uptr[e+1]-1: v[uij[u]] -= l * v[ukj[u]]
    lpos::Vector{Int}
    lpiv::Vector{Int}
    uptr::Vector{Int}
    uij::Vector{Int}
    ukj::Vector{Int}
    nnz_struct::Int              # nonzeros of the Jacobian's own pattern (with the diagonal), before fill
end

# Minimum degree on the symmetric structure of the pattern: the species with the fewest remaining neighbours is
# eliminated next, its neighbours become neighbours of each other (the fill it creates). Ties: smallest index.
function _bs_min_degree(n::Int, entries)
    adj = [Set{Int}() for _ in 1:n]
    for (i, j) in entries
        i == j && continue
        push!(adj[i], j); push!(adj[j], i)
    end
    alive = trues(n); order = Int[]
    for _ in 1:n
        best = 0; bd = typemax(Int)
        for v in 1:n
            alive[v] || continue
            d = length(adj[v])
            if d < bd; bd = d; best = v; end
        end
        push!(order, best); alive[best] = false
        nb = collect(adj[best])
        for a in nb; delete!(adj[a], best); end
        for a in nb, b in nb
            a != b && push!(adj[a], b)
        end
        empty!(adj[best])
    end
    return order
end

# Markowitz order with the pivots on the diagonal (as KPP): eliminate next the species whose row and column have the
# smallest product of remaining off-diagonal entries, the bound on the fill it creates. Uses the pattern as it is, not
# its symmetric closure. Ties: smallest index.
function _bs_markowitz(n::Int, entries)
    row = [Set{Int}() for _ in 1:n]; col = [Set{Int}() for _ in 1:n]
    for (i, j) in entries
        i == j && continue
        push!(row[i], j); push!(col[j], i)
    end
    alive = trues(n); order = Int[]
    for _ in 1:n
        best = 0; bc = typemax(Int)
        for v in 1:n
            alive[v] || continue
            c = length(row[v]) * length(col[v])
            if c < bc; bc = c; best = v; end
        end
        push!(order, best); alive[best] = false
        R = row[best]; C = col[best]
        for i in C, j in R
            i != j && (push!(row[i], j); push!(col[j], i))
        end
        for i in C; delete!(row[i], best); end
        for j in R; delete!(col[j], best); end
    end
    return order
end

"""
    BlockSparsePattern(n, entries; order = :mindegree, perm = nothing)

`entries`: the (row, column) pairs, original species indices, of the Jacobian's structural nonzeros. The diagonal is
added. Builds the order, the LU pattern with fill (no pivoting) and the elimination program. `perm`, when given, is
the species order itself (perm[k] = the original index eliminated k-th; e.g. the Markowitz order of EarthSciASTDiff's
LaneSparseBlocks plan) and overrides `order`.
"""
function BlockSparsePattern(n::Int, entries; order::Symbol = :mindegree, perm = nothing)
    ent = Set{Tuple{Int, Int}}((Int(i), Int(j)) for (i, j) in entries)
    for i in 1:n; push!(ent, (i, i)); end
    nstruct = length(ent)
    if perm === nothing
        perm = order === :mindegree ? _bs_min_degree(n, ent) : order === :markowitz ? _bs_markowitz(n, ent) :
               order === :natural ? collect(1:n) :
               error("BlockSparsePattern: order must be :mindegree, :markowitz or :natural")
    else
        perm = collect(Int, perm)
        (length(perm) == n && sort(perm) == 1:n) || error("BlockSparsePattern: perm is not a permutation of 1:$n")
    end
    iperm = invperm(perm)
    rows = [BitSet() for _ in 1:n]
    for (i, j) in ent; push!(rows[iperm[i]], iperm[j]); end
    # symbolic factorisation, row by row (IKJ): row i takes the upper part of every earlier row k it reaches
    for i in 1:n
        k = 1
        while k < i
            if k in rows[i]
                for j in rows[k]
                    j > k && push!(rows[i], j)
                end
            end
            k += 1
        end
    end
    rowptr = Vector{Int}(undef, n + 1); rowptr[1] = 1
    for i in 1:n; rowptr[i + 1] = rowptr[i] + length(rows[i]); end
    nnz = rowptr[n + 1] - 1
    colval = Vector{Int}(undef, nnz); diag = zeros(Int, n)
    slot = Dict{Tuple{Int, Int}, Int}()
    for i in 1:n
        p = rowptr[i]
        for j in rows[i]                       # BitSet iterates ascending
            colval[p] = j; slot[(i, j)] = p
            j == i && (diag[i] = p)
            p += 1
        end
        diag[i] > 0 || error("BlockSparsePattern: no diagonal slot in row $i")
    end
    lpos = Int[]; lpiv = Int[]; uptr = Int[1]; uij = Int[]; ukj = Int[]
    for i in 1:n
        for p in rowptr[i]:(diag[i] - 1)       # the L part of row i, columns ascending
            k = colval[p]
            push!(lpos, p); push!(lpiv, diag[k])
            for q in (diag[k] + 1):(rowptr[k + 1] - 1)    # the U part of row k
                push!(uij, slot[(i, colval[q])]); push!(ukj, q)
            end
            push!(uptr, length(uij) + 1)
        end
    end
    lookup = zeros(Int, n, n)
    for (i, j) in ent; lookup[i, j] = slot[(iperm[i], iperm[j])]; end
    colorig = perm[colval]
    return BlockSparsePattern(n, perm, iperm, nnz, rowptr, colval, colorig, diag, lookup,
                              lpos, lpiv, uptr, uij, ukj, nstruct)
end

"""
    BlockSparse(vals, pat, alg)

NC blocks, values `vals[slot, cell]` on the shared pattern `pat`. As a matrix it is the N x N block-diagonal matrix
(N = n NC), cells in order, a cell's species contiguous (the runner's cell-major order).
"""
struct BlockSparse{T, MA} <: AbstractMatrix{T}
    vals::Matrix{T}
    pat::BlockSparsePattern
    alg::MA
end
BlockSparse(pat::BlockSparsePattern, NC::Int, alg; T = Float64) = BlockSparse(zeros(T, pat.nnz, NC), pat, alg)

bs_nblocks(B::BlockSparse) = size(B.vals, 2)
Base.size(B::BlockSparse) = (B.pat.n * bs_nblocks(B), B.pat.n * bs_nblocks(B))
function Base.getindex(B::BlockSparse{T}, i::Integer, j::Integer) where {T}
    n = B.pat.n
    bi, ri = divrem(i - 1, n); bj, rj = divrem(j - 1, n)
    bi == bj || return zero(T)
    s = B.pat.lookup[ri + 1, rj + 1]
    return s == 0 ? zero(T) : B.vals[s, bi + 1]
end
function Base.setindex!(B::BlockSparse, v, i::Integer, j::Integer)
    n = B.pat.n
    bi, ri = divrem(i - 1, n); bj, rj = divrem(j - 1, n)
    s = bi == bj ? B.pat.lookup[ri + 1, rj + 1] : 0
    if s == 0
        iszero(v) && return v
        throw(ArgumentError("BlockSparse: entry ($i, $j) is outside the pattern"))
    end
    B.vals[s, bi + 1] = v
end
BlockDiag.ArrayInterface.fast_scalar_indexing(::BlockSparse) = false
Base.similar(B::BlockSparse) = BlockSparse(similar(B.vals), B.pat, B.alg)
Base.similar(B::BlockSparse, ::Type{S}) where {S} = BlockSparse(similar(B.vals, S), B.pat, B.alg)
Base.copy(B::BlockSparse) = BlockSparse(copy(B.vals), B.pat, B.alg)
Base.deepcopy_internal(B::BlockSparse, d::IdDict) = BlockSparse(copy(B.vals), B.pat, B.alg)
function Base.copyto!(A::BlockSparse, B::BlockSparse)
    A.pat === B.pat || throw(ArgumentError("BlockSparse copyto!: different patterns"))
    copyto!(A.vals, B.vals); return A
end
Base.fill!(B::BlockSparse, x) = (fill!(B.vals, x); B)

function _bs_foreach(f, NC::Int, alg)
    if isdefined(BlockDiag, :MapPolyester) && alg isa BlockDiag.MapPolyester
        BlockDiag.map_closure_to_range(f, 1:NC, alg)
    else
        for c in 1:NC; f(c); end
    end
    return nothing
end

# W = J - I/(g dt) with the identity mass matrix (the library's own rule: W[i, i] = muladd(λ, 1/(g dt), J[i, i])
# with λ = -mass_matrix.λ), the values copied slot by slot.
function OrdinaryDiffEqRosenbrock.OrdinaryDiffEqDifferentiation.jacobian2W!(
        W::BlockSparse{T}, mass_matrix::UniformScaling, dtgamma::Number, J::BlockSparse{T})::Nothing where {T}
    W.pat === J.pat && size(W.vals) == size(J.vals) || throw(DimensionMismatch("jacobian2W!: W and J differ"))
    λ = -mass_matrix.λ; invdtgamma = inv(dtgamma)
    Wv = W.vals; Jv = J.vals; d = W.pat.diag; m = size(Wv, 1)
    _bs_foreach(bs_nblocks(W), W.alg) do c
        @inbounds @simd for s in 1:m
            Wv[s, c] = Jv[s, c]
        end
        @inbounds for k in eachindex(d)
            Wv[d[k], c] = muladd(λ, invdtgamma, Jv[d[k], c])
        end
        return nothing
    end
    return nothing
end

"""The LU factors of every block, in place in the matrix's own values (`vals`); `info` = 0 when every pivot is
nonzero and finite, else the first failing (permuted) row of the first failing cell."""
struct BlockSparseLU{T, MA}
    vals::Matrix{T}
    pat::BlockSparsePattern
    alg::MA
    info::Int
end
LinearAlgebra.issuccess(F::BlockSparseLU; kwargs...) = F.info == 0
Base.size(F::BlockSparseLU) = (F.pat.n * size(F.vals, 2), F.pat.n * size(F.vals, 2))
Base.size(F::BlockSparseLU, i::Int) = F.pat.n * size(F.vals, 2)
BlockDiag.ArrayInterface.lu_instance(B::BlockSparse) = BlockSparseLU(B.vals, B.pat, B.alg, 0)

# factorise block c in place; returns 0 or the first bad pivot's permuted row
@inline function _bs_factor!(v::AbstractMatrix, c::Int, pat::BlockSparsePattern)
    lpos = pat.lpos; lpiv = pat.lpiv; uptr = pat.uptr; uij = pat.uij; ukj = pat.ukj
    @inbounds for e in eachindex(lpos)
        piv = v[lpiv[e], c]
        l = v[lpos[e], c] / piv
        v[lpos[e], c] = l
        for u in uptr[e]:(uptr[e + 1] - 1)
            v[uij[u], c] = muladd(-l, v[ukj[u], c], v[uij[u], c])
        end
    end
    @inbounds for k in eachindex(pat.diag)
        piv = v[pat.diag[k], c]
        (iszero(piv) || !isfinite(piv)) && return k
    end
    return 0
end

# LinearSolve 3.87's solve! for GenericLUFactorization stores (generic_lufact!(A, pivot, ipiv), ipiv) in the
# cache; the first element's type must be the one init_cacheval returned, and an ipiv of length N is kept.
function LinearSolve.init_cacheval(
        alg::LinearSolve.GenericLUFactorization, A::BlockSparse, b, u, Pl, Pr,
        maxiters::Int, abstol, reltol, verbose::Union{LinearSolve.LinearVerbosity, Bool},
        assumptions::LinearSolve.OperatorAssumptions)
    return BlockDiag.ArrayInterface.lu_instance(A), Vector{LinearAlgebra.BlasInt}(undef, min(size(A)...))
end

# The pivot argument is typed as LinearSolve's own method types it (Union{RowMaximum, NoPivot, RowNonZero}): with an
# untyped pivot the solver's call generic_lufact!(W, RowMaximum(), ipiv; check = false) is ambiguous between the two
# methods. The pivot is ignored (no pivoting, see the header); `nothing` is accepted for direct calls.
const _BS_PIVOTS = Union{LinearAlgebra.RowMaximum, LinearAlgebra.NoPivot, LinearAlgebra.RowNonZero}
LinearSolve.generic_lufact!(A::BlockSparse, pivot::_BS_PIVOTS, ipiv; check = false) = _bs_lufact!(A, check)
LinearSolve.generic_lufact!(A::BlockSparse, pivot::Nothing, ipiv; check = false) = _bs_lufact!(A, check)
function _bs_lufact!(A::BlockSparse{T}, check::Bool) where {T}
    NC = bs_nblocks(A); infos = zeros(Int, NC); v = A.vals; pat = A.pat
    _bs_foreach(NC, A.alg) do c
        infos[c] = _bs_factor!(v, c, pat)
        return nothing
    end
    first_bad = findfirst(!iszero, infos)
    info = first_bad === nothing ? 0 : infos[first_bad]
    check && info != 0 && throw(LinearAlgebra.SingularException(info))
    return BlockSparseLU(A.vals, A.pat, A.alg, info)
end
LinearAlgebra.generic_lufact!(A::BlockSparse, pivot = LinearAlgebra.NoPivot(); check = false) =
    LinearSolve.generic_lufact!(A, pivot, nothing; check = check)
LinearAlgebra.lu!(A::BlockSparse, args...; check = false, kwargs...) = LinearSolve.generic_lufact!(A, nothing, nothing; check = check)

# One block's solve, in place in x[base+1 : base+n] (original species order).
@inline function _bs_solve!(x, base::Int, v::AbstractMatrix, c::Int, pat::BlockSparsePattern)
    n = pat.n; rowptr = pat.rowptr; colorig = pat.colorig; diag = pat.diag; perm = pat.perm
    @inbounds for k in 1:n
        s = x[base + perm[k]]
        for p in rowptr[k]:(diag[k] - 1)
            s = muladd(-v[p, c], x[base + colorig[p]], s)
        end
        x[base + perm[k]] = s
    end
    @inbounds for k in n:-1:1
        s = x[base + perm[k]]
        for p in (diag[k] + 1):(rowptr[k + 1] - 1)
            s = muladd(-v[p, c], x[base + colorig[p]], s)
        end
        x[base + perm[k]] = s / v[diag[k], c]
    end
    return nothing
end

# x = A \ b, cell by cell: forward substitution with the unit lower factor, back substitution with the upper,
# done in x itself at the ORIGINAL positions (the permuted value of row k lives at x[base + perm[k]]).
function LinearAlgebra.ldiv!(x::AbstractVector, F::BlockSparseLU, b::AbstractVector)
    length(x) == length(b) == size(F, 1) || throw(DimensionMismatch("ldiv!: sizes differ"))
    x === b || copyto!(x, b)
    pat = F.pat; v = F.vals; n = pat.n
    _bs_foreach(size(v, 2), F.alg) do c
        _bs_solve!(x, (c - 1) * n, v, c, pat)
        return nothing
    end
    return x
end
LinearAlgebra.ldiv!(F::BlockSparseLU, b::AbstractVector) = LinearAlgebra.ldiv!(b, F, b)
Base.:\(F::BlockSparseLU, b::AbstractVector) = LinearAlgebra.ldiv!(similar(b), F, b)

function LinearAlgebra.mul!(y::AbstractVector, A::BlockSparse, x::AbstractVector)
    n = A.pat.n; v = A.vals; rowptr = A.pat.rowptr; colorig = A.pat.colorig; perm = A.pat.perm
    _bs_foreach(bs_nblocks(A), A.alg) do c
        base = (c - 1) * n
        @inbounds for k in 1:n
            s = zero(eltype(y))
            for p in rowptr[k]:(rowptr[k + 1] - 1)
                s = muladd(v[p, c], x[base + colorig[p]], s)
            end
            y[base + perm[k]] = s
        end
        return nothing
    end
    return y
end

"""
    bs_selfcheck(pat; ntrials = 3) -> largest relative difference

The elimination program against LinearAlgebra's dense pivoted LU on random blocks of the pattern with a dominant
diagonal (as W = J - I/(g dt) has): the solution of A x = b both ways. A check of the program, run at start-up.
"""
function bs_selfcheck(pat::BlockSparsePattern; ntrials::Int = 3)
    n = pat.n; worst = 0.0
    for t in 1:ntrials
        A = BlockSparse(pat, 1, nothing)
        for i in 1:n, j in 1:n
            s = pat.lookup[i, j]
            s == 0 && continue
            A.vals[s, 1] = i == j ? -(10.0 + n * rand()) : randn()
        end
        D = Matrix(A)                               # dense copy, pattern zeros included (fill slots are 0 here)
        b = randn(n)
        xd = LinearAlgebra.lu(D) \ b
        F = LinearSolve.generic_lufact!(A, nothing, nothing)
        F.info == 0 || error("bs_selfcheck: zero pivot at row $(F.info)")
        xs = LinearAlgebra.ldiv!(similar(b), F, b)
        worst = max(worst, maximum(abs.(xs .- xd)) / maximum(abs.(xd)))
    end
    return worst
end
