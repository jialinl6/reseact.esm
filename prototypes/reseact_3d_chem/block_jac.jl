# Cell-major permutation + 13-color block-diagonal FD Jacobian for the chem part.
#
# EarthSciAST lays the state out SPECIES-MAJOR ([CH2O×NC, CH3O2×NC, …, m×NC]), so
# the chemistry Jacobian (each cell's species couple only among themselves) is
# block-diagonal only after permuting to CELL-MAJOR ([cell1: NS states, cell2: …]).
# We run the whole split problem in cell-major order so EarthSciMLBase's
# `BlockDiagonal` (contiguous NS×NS blocks) applies directly.
#
# The block FD Jacobian exploits cell independence: perturbing species s in EVERY
# cell at once (cells don't couple in chemistry) fills column s of every block in a
# single RHS eval — NS colors => NS+1 chem RHS evals per Jacobian, not N.
using .BlockDiag
using LinearAlgebra
using ForwardDiff

# Build the species-major <-> cell-major permutation purely from the state names.
# Returns sm_of_cm[cm] = species-major index at cell-major position cm (and inverse).
function cellmajor_perm(var_map)
    function parse_name(nm)
        m = match(r"^(.*)\[(\d+),(\d+),(\d+)\]$", nm)
        m === nothing && error("cellmajor_perm: unparseable state name '$nm'")
        (String(m.captures[1]),
         (parse(Int, m.captures[2]), parse(Int, m.captures[3]), parse(Int, m.captures[4])))
    end
    N = length(var_map)
    parsed = Dict(nm => parse_name(nm) for nm in keys(var_map))
    bases = sort(unique(v[1] for v in values(parsed)))
    cells = sort(unique(v[2] for v in values(parsed)))
    NS = length(bases); NC = length(cells)
    NS * NC == N || error("cellmajor_perm: NS*NC=$(NS*NC) != N=$N (non-rectangular lift?)")
    base_pos = Dict(b => k for (k, b) in enumerate(bases))
    cell_pos = Dict(c => k for (k, c) in enumerate(cells))
    sm_of_cm = Vector{Int}(undef, N)
    for (nm, sm) in var_map
        b, c = parsed[nm]
        sm_of_cm[(cell_pos[c]-1)*NS + base_pos[b]] = sm
    end
    sort(sm_of_cm) == collect(1:N) || error("cellmajor_perm: permutation is not a bijection")
    return (; sm_of_cm, cm_of_sm = invperm(sm_of_cm), NS, NC, N, bases, base_pos, cells, cell_pos)
end

# Wrap a species-major in-place RHS `f_sm!` as a cell-major in-place RHS (private
# scratch buffers; serial-solve only).
function cellmajor_rhs(f_sm!, sm_of_cm)
    N = length(sm_of_cm)
    usm = Vector{Float64}(undef, N); dusm = Vector{Float64}(undef, N)
    return function (du_cm, u_cm, p, t)
        @inbounds for i in 1:N; usm[sm_of_cm[i]] = u_cm[i]; end
        f_sm!(dusm, usm, p, t)
        @inbounds for i in 1:N; du_cm[i] = dusm[sm_of_cm[i]]; end
        return nothing
    end
end

# `cellmajor_rhs` with its two reorder passes mapped over the cells on `alg` (`foreach_block`, below): one task
# copies a cell's NS values, to the same places as the serial loops (the permutation is a bijection, so no two
# cells write the same place). Pure copies of the same values: the same numbers. With `alg = MapPolyester()` the
# passes run on Polyester's worker pool, the pool the model's own kernels use.
function cellmajor_rhs_blocks(f_sm!, sm_of_cm, NS, NC; alg = MapBroadcast())
    N = NS * NC
    N == length(sm_of_cm) || error("cellmajor_rhs_blocks: NS*NC=$N != length(sm_of_cm)=$(length(sm_of_cm))")
    usm = Vector{Float64}(undef, N); dusm = Vector{Float64}(undef, N)
    return function (du_cm, u_cm, p, t)
        foreach_block(NC, alg) do c
            base = (c - 1) * NS
            @inbounds for i in (base + 1):(base + NS); usm[sm_of_cm[i]] = u_cm[i]; end
            return nothing
        end
        f_sm!(dusm, usm, p, t)
        foreach_block(NC, alg) do c
            base = (c - 1) * NS
            @inbounds for i in (base + 1):(base + NS); du_cm[i] = dusm[sm_of_cm[i]]; end
            return nothing
        end
        return nothing
    end
end

# NS-color block-diagonal FD Jacobian for a cell-major pointwise RHS `f_cm!`.
# Returns (jac_cm!(J,u,p,t) filling a BlockDiagonal, mkjp() building the prototype).
function block_fd_jac(f_cm!, NS, NC; alg = MapBroadcast())
    N = NS * NC
    du0 = Vector{Float64}(undef, N); up = Vector{Float64}(undef, N); dup = Vector{Float64}(undef, N)
    hbuf = Vector{Float64}(undef, NC)
    function jac_cm!(J, u_cm, p, t)
        data = J.data
        f_cm!(du0, u_cm, p, t)
        @inbounds for s in 1:NS
            copyto!(up, u_cm)
            for c in 1:NC
                idx = (c-1)*NS + s
                h = sqrt(eps()) * max(abs(u_cm[idx]), 1e-9)
                up[idx] += h; hbuf[c] = h
            end
            f_cm!(dup, up, p, t)
            for c in 1:NC
                base = (c-1)*NS; h = hbuf[c]
                for r in 1:NS
                    data[r, s, c] = (dup[base+r] - du0[base+r]) / h
                end
            end
        end
        return nothing
    end
    mkjp() = BlockDiagonal(zeros(NS, NS, NC), alg)   # alg: what its LU and solve map over the cells with
    return jac_cm!, mkjp
end

# EXACT block-diagonal Jacobian by forward-mode AD. Same signature as
# `block_fd_jac`, so it is a drop-in replacement.
#
# WHY THIS EXISTS. The FD version above has no defensible step size for this
# model. `h = sqrt(eps)*max(|u|, 1e-9)` carries an ABSOLUTE floor equal to the
# solver's ATOL, and species here span thirty orders: NO legitimately sits at
# 1e-26 at night (titrated by NO + O3 -> NO2 with no photolysis to return it),
# OH lives at 1e-13. At NO = 1e-26 that floor makes h ~ 1e-17, a perturbation
# 1e9 times the value itself -- a secant across nine decades, not a tangent.
# Shrinking it does not help either: a purely relative step makes dup - du0
# underflow to exactly zero against an RHS of O(1), which is how the earlier
# A/B measured the FD Jacobian SILENTLY LOSING 22% of its nonzeros. There is no
# good h, which is the argument for not needing one.
#
# WHY IT IS CHEAP. Chemistry couples species only WITHIN a cell, so seeding each
# cell's NS species with the NS unit partials makes every cell's block appear in
# ONE evaluation: NS partials per Dual, 1 RHS eval, versus NS+1 for the coloring
# above. The block structure is what makes AD affordable -- a dense AD Jacobian
# of the whole state would need N partials, not NS.
#
# The permutation is redone here over Dual buffers rather than reusing
# `cellmajor_rhs`, whose scratch is concretely Vector{Float64}; keeping that path
# monomorphic leaves the hot Float64 RHS untouched.
function block_ad_jac(f_sm!, sm_of_cm, NS, NC; alg = MapBroadcast())
    N = NS * NC
    N == length(sm_of_cm) || error("block_ad_jac: NS*NC=$N != length(sm_of_cm)=$(length(sm_of_cm))")
    D = ForwardDiff.Dual{typeof(f_sm!),Float64,NS}
    seeds = ntuple(s -> ForwardDiff.Partials(ntuple(k -> k == s ? 1.0 : 0.0, NS)), NS)
    usm = Vector{D}(undef, N); dusm = Vector{D}(undef, N)
    function jac_cm!(J, u_cm, p, t)
        data = J.data
        @inbounds for c in 1:NC
            base = (c - 1) * NS
            for s in 1:NS
                usm[sm_of_cm[base+s]] = D(u_cm[base+s], seeds[s])
            end
        end
        f_sm!(dusm, usm, p, t)
        @inbounds for c in 1:NC
            base = (c - 1) * NS
            for r in 1:NS
                pr = ForwardDiff.partials(dusm[sm_of_cm[base+r]])
                for s in 1:NS
                    data[r, s, c] = pr[s]
                end
            end
        end
        return nothing
    end
    mkjp() = BlockDiagonal(zeros(NS, NS, NC), alg)   # alg: what its LU and solve map over the cells with
    return jac_cm!, mkjp
end

# EXACT block-diagonal Jacobian from EarthSciASTDiff's evaluation document. Same
# contract as `block_ad_jac`, so it is a drop-in replacement.
#
# `band` is a `band_program(...; form = :inplace)` (tools/rx_band_program.jl) of
# the chemistry split part: ONE in-place RHS call of its band model at (u, t)
# leaves every Jacobian band value in `duj`, and `band.scatter` places each one in
# `band.prototype`, over the runner's species-major layout. A cluster probe of the
# same computation on the CONUS grid agreed with `block_ad_jac` on every entry, and
# it costs no ForwardDiff Dual compile.
#
# The scatter is resolved to cell-major block positions once, here: each band
# entry (slot, nzval position) becomes (slot, its cell, linear index into that
# cell's NS x NS block). An entry coupling two cells would mean the chemistry is
# not block-diagonal, and is an error. `p` is unused at call time: the band build
# reads its own `band.pJ`, bound to the same live forcing buffers as the RHS. Its
# DiscreteMaterializer (`band.dmJ`) has to be re-materialized at every forcing
# refresh, with the RHS halves'.
#
# The entries are then grouped by cell with a STABLE sort, so block c's entries
# are ptr[c]:ptr[c+1]-1 in their original order, and each call zeroes and fills
# the blocks one cell at a time on `alg`'s map (`foreach_block`). The blocks are
# disjoint and every position receives the same additions in the same order as
# in one serial pass over all entries, so the result is bit-identical to it.
# Measured on the cluster (CONUS 4x5, 1 day): -11 % of the time loop at 32
# threads, neutral at 8.
# lu = :sparse (RESEACT_CHEM_LU=sparse, sparse_block.jl): the blocks are BlockSparse instead of dense: the pattern
# is the band program's entries (identical in every cell, checked) plus the diagonal and the fill of the LU without
# pivoting, in a fill-reducing species order; a cell's values are zeroed and filled by slot, the same additions in
# the same order as the dense fill, so J itself is the same numbers.
function block_sym_jac(band, sm_of_cm, NS, NC; alg = MapBroadcast(), gather_on_alg::Bool = false, lu::Symbol = :dense)
    N = NS * NC
    N == length(sm_of_cm) || error("block_sym_jac: NS*NC=$N != length(sm_of_cm)=$(length(sm_of_cm))")
    length(band.umap) == N || error("block_sym_jac: the band program lifts $(length(band.umap)) states, the runner has $N")
    proto = band.prototype
    size(proto) == (N, N) || error("block_sym_jac: band prototype is $(size(proto)), expected ($N, $N)")
    cm_of_sm = invperm(sm_of_cm)
    colof = Vector{Int}(undef, length(proto.nzval))
    for c in 1:N, q in proto.colptr[c]:(proto.colptr[c+1] - 1)
        colof[q] = c
    end
    K = length(band.scatter)
    slot0 = Vector{Int}(undef, K); cell = Vector{Int}(undef, K); off0 = Vector{Int}(undef, K)
    for (k, (s, pos)) in enumerate(band.scatter)
        rs, cs = proto.rowval[pos], colof[pos]
        cr, ir = divrem(cm_of_sm[rs] - 1, NS)
        cc, ic = divrem(cm_of_sm[cs] - 1, NS)
        cr == cc || error("block_sym_jac: band entry ($(band.rownames[rs]), $(band.rownames[cs])) " *
                          "couples cell $(cr + 1) to cell $(cc + 1); the chemistry Jacobian is not block-diagonal")
        slot0[k] = s
        cell[k] = cr + 1
        off0[k] = 1 + ir + ic * NS
    end
    ord = sortperm(cell)                      # stable: a cell's entries keep their order
    slot = slot0[ord]; off = off0[ord]
    lu in (:dense, :sparse) || error("block_sym_jac: lu must be :dense or :sparse, got $lu")
    if lu === :sparse
        # the pattern: cell 1's (row, column) pairs, read back from the dense offset 1 + ir + ic NS; every entry of
        # every other cell must land on a slot of it (one pattern for all cells), else stop
        rcof(o) = ((o - 1) % NS + 1, (o - 1) ÷ NS + 1)
        pat = BlockSparsePattern(NS, unique(rcof(off0[k]) for k in 1:K if cell[k] == 1))
        lk = pat.lookup
        for q in eachindex(off)
            i, j = rcof(off[q])
            sq = lk[i, j]
            sq > 0 || error("block_sym_jac: entry ($i, $j) of cell $(cell[ord[q]]) is outside cell 1's pattern; " *
                            "RESEACT_CHEM_LU=sparse needs one pattern for all cells")
            off[q] = sq                       # now the value slot, the same position in every cell's column
        end
    end
    cnt = zeros(Int, NC)
    for c in cell; cnt[c] += 1; end
    ptr = [1; 1 .+ cumsum(cnt)]               # block c's entries: ptr[c]:ptr[c+1]-1
    # u_cm -> species-major -> band-model slot, fused into one gather. uj's other
    # slots (the band fields' own states) stay at the zeros the band program left.
    jmap = band.umap[sm_of_cm]
    fJ, pJ = band.fJ, band.pJ
    uj = copy(band.uj); duj = similar(uj)
    NB = NS * NS
    function jac_cm!(J, u_cm, p, t)
        if gather_on_alg                      # the same copies, a cell's NS values per task (jmap is one-to-one)
            foreach_block(NC, alg) do c
                base = (c - 1) * NS
                @inbounds for i in (base + 1):(base + NS); uj[jmap[i]] = u_cm[i]; end
                return nothing
            end
        else
            @inbounds for i in 1:N; uj[jmap[i]] = u_cm[i]; end
        end
        fJ(duj, uj, pJ, t)
        if lu === :sparse
            vals = J.vals; m = size(vals, 1)
            foreach_block(NC, alg) do c
                @inbounds for i in 1:m; vals[i, c] = 0.0; end
                @inbounds for q in ptr[c]:(ptr[c + 1] - 1); vals[off[q], c] += duj[slot[q]]; end
                return nothing
            end
            return nothing
        end
        data = J.data
        foreach_block(NC, alg) do c
            base = (c - 1) * NB
            @inbounds for i in (base + 1):(base + NB); data[i] = 0.0; end
            @inbounds for q in ptr[c]:(ptr[c + 1] - 1); data[base + off[q]] += duj[slot[q]]; end
            return nothing
        end
        return nothing
    end
    if lu === :sparse
        mkjp_s() = BlockSparse(pat, NC, alg)
        return jac_cm!, mkjp_s
    end
    mkjp() = BlockDiagonal(zeros(NS, NS, NC), alg)   # alg: what its LU and solve map over the cells with
    return jac_cm!, mkjp
end

# block_sym_jac_lanes (RESEACT_BAND=lanes): block_sym_jac's sparse form, placed from the per-cell template of
# band_program_lanes (tools/rx_band_program.jl) instead of per-entry tables. The runner's cell-major order is
# decoded from sm_of_cm through the per-state blocks: state s of runner cell c must be state var_of_s[s] in lane
# lane_of_c[c] for every s and c (one species order in every cell, one lane per cell), else stop. The pattern is the
# template's (row, column) pairs plus the diagonal and the fill, in the order `order` asks for: :mindegree (as
# block_sym_jac) or :markowitz (the plan's own block order). Band k's value in a cell goes to its slot with +=, bands
# in ascending order per slot, after the cell's column is zeroed: the same values as block_sym_jac's sparse form,
# summed in band order (block_sym_jac sums in its scatter's order; for a slot with three or more bands the last bit
# may differ). Returns (jac_cm!, mkjp, pattern).
function block_sym_jac_lanes(bl, sm_of_cm, NS, NC; alg = MapBroadcast(), gather_on_alg::Bool = false,
                             order::Symbol = :mindegree)
    N = NS * NC
    N == length(sm_of_cm) || error("block_sym_jac_lanes: NS*NC=$N != length(sm_of_cm)=$(length(sm_of_cm))")
    length(bl.states) == NS || error("block_sym_jac_lanes: the template has $(length(bl.states)) states, a runner cell $NS")
    nl = prod(bl.cells)
    nl == NC || error("block_sym_jac_lanes: the template has $nl lanes, the runner $NC cells")
    pb = sortperm(bl.sbase_run); bsort = bl.sbase_run[pb]
    var_of_s = zeros(Int, NS); lane_of_c = zeros(Int, NC)
    for c in 1:NC, s in 1:NS
        sm = sm_of_cm[(c - 1) * NS + s]
        i = searchsortedlast(bsort, sm)
        i >= 1 || error("block_sym_jac_lanes: runner slot $sm lies before every state block")
        v = pb[i]; l = sm - bl.sbase_run[v] + 1
        1 <= l <= nl || error("block_sym_jac_lanes: runner slot $sm lies outside state $(bl.states[v])'s block")
        if c == 1
            var_of_s[s] = v
        else
            var_of_s[s] == v || error("block_sym_jac_lanes: runner cell $c holds $(bl.states[v]) at position $s, " *
                                      "cell 1 holds $(bl.states[var_of_s[s]]): the species order differs between cells")
        end
        if s == 1
            lane_of_c[c] = l
        else
            lane_of_c[c] == l || error("block_sym_jac_lanes: runner cell $c spans lanes $(lane_of_c[c]) and $l")
        end
    end
    sort(var_of_s) == 1:NS || error("block_sym_jac_lanes: a runner cell does not hold every state once")
    sort(lane_of_c) == 1:NC || error("block_sym_jac_lanes: the runner's cells are not the lanes one to one")
    s_of_var = invperm(var_of_s)
    idx = Dict(u => i for (i, u) in enumerate(bl.states))
    ent = [(s_of_var[idx[u]], s_of_var[idx[v]]) for (u, v) in bl.bands]
    order in (:mindegree, :markowitz) || error("block_sym_jac_lanes: order must be :mindegree or :markowitz")
    pat = order === :markowitz ?
        BlockSparsePattern(NS, unique(ent); perm = [s_of_var[idx[u]] for u in bl.block_vars]) :
        BlockSparsePattern(NS, unique(ent))
    slot0 = [pat.lookup[i, j] for (i, j) in ent]
    all(>(0), slot0) || error("block_sym_jac_lanes: a band falls outside the pattern")
    ordk = sortperm(collect(zip(slot0, eachindex(slot0))))      # by slot, then band: a slot's bands in band order
    sl = slot0[ordk]; fb0 = bl.fbase[ordk] .- 1                  # value of band k in lane l: duj[fbase[k] - 1 + l]
    jmap = Vector{Int}(undef, N)
    for c in 1:NC, s in 1:NS
        jmap[(c - 1) * NS + s] = bl.sbase_band[var_of_s[s]] + lane_of_c[c] - 1
    end
    allunique(jmap) || error("block_sym_jac_lanes: two runner states lift to one band-model slot")
    fJ, pJ = bl.fJ, bl.pJ
    uj = copy(bl.uj); duj = similar(uj)
    function jac_cm!(J, u_cm, p, t)
        if gather_on_alg
            foreach_block(NC, alg) do c
                base = (c - 1) * NS
                @inbounds for i in (base + 1):(base + NS); uj[jmap[i]] = u_cm[i]; end
                return nothing
            end
        else
            @inbounds for i in 1:N; uj[jmap[i]] = u_cm[i]; end
        end
        fJ(duj, uj, pJ, t)
        vals = J.vals; m = size(vals, 1)
        foreach_block(NC, alg) do c
            l = lane_of_c[c]
            @inbounds for i in 1:m; vals[i, c] = 0.0; end
            @inbounds for q in eachindex(sl); vals[sl[q], c] += duj[fb0[q] + l]; end
            return nothing
        end
        return nothing
    end
    mkjp_l() = BlockSparse(pat, NC, alg)
    return jac_cm!, mkjp_l, pat
end

# `f(c)` for every cell block c in 1:NC. On MapPolyester it runs on Polyester's
# worker pool through the same map the block LU and solve use; with any other
# `alg` (MapBroadcast, the default), or when this EarthSciMLBase checkout has no
# MapPolyester methods for blockdiag_local.jl to load, it is one serial loop.
foreach_block(f, NC, alg) = (for c in 1:NC; f(c); end; nothing)
if isdefined(BlockDiag, :MapPolyester) && isfile(BlockDiag._MB_POLYESTER)
    foreach_block(f, NC, alg::BlockDiag.MapPolyester) =
        (BlockDiag.map_closure_to_range(f, 1:NC, alg); nothing)
end
