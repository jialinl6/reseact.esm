# The pinned EarthSciAST StateLayout already records the slot of every
# element as base plus a column-major offset. Avoid 39 million key strings
# and regex matches per pass on a 272-field domain.
struct CellGrid <: AbstractDict{String,Int}
    layout::EA.StateLayout
    shape::NTuple{3,Int}
    function CellGrid(vm::EA.StateLayout)
        b = EA._layout_blocks(vm)
        isempty(vm.scalar_names) && !isempty(b) || error("Expected gridded states only")
        dims = Tuple(first(b).hi)
        length(dims) == 3 && all(>(0),dims) || error("Expected three positive grid extents")
        for (i,block) in enumerate(b)
            check_grid_block(block,dims)
            block.base == (i-1)*prod(dims)+1 || error("Noncontiguous grid blocks")
        end
        length(vm) == length(b)*prod(dims) || error("Invalid layout length")
        new(vm,dims)
    end
end

function check_grid_block(b, dims)
    b !== nothing && Tuple(b.lo)==(1,1,1) && Tuple(b.hi)==dims &&
        Tuple(b.strides)==(1,dims[1],dims[1]*dims[2]) && b.len==prod(dims) ||
        error("Expected a complete column-major block on $dims")
end

Base.length(g::CellGrid) = length(g.layout)
Base.iterate(g::CellGrid, args...) = iterate(g.layout, args...)
Base.getindex(g::CellGrid, key) = g.layout[key]
Base.get(g::CellGrid, key, fallback) = get(g.layout,key,fallback)

function EA.derive_output_gridding(g::CellGrid)
    # Output and seed routines read these indices. All fields have the
    # same spatial grid, so they can share one vector of Cartesian indices.
    cart = CartesianIndex[I for I in vec(CartesianIndices(g.shape))]
    blocks = sort(EA._layout_blocks(g.layout);by=b->b.name)
    return [EA.VarGridding(b.name,collect(g.shape),["$(b.name)_d$(d-1)" for d in 1:3],
                           collect(b.base:b.base+b.len-1),cart) for b in blocks]
end

function cellmajor_perm(g::CellGrid)
    blocks = sort(EA._layout_blocks(g.layout);by=b->b.name)
    bases = [b.name for b in blocks]
    NS = length(blocks)
    NC = prod(g.shape)
    N = length(g)
    # Cell-major traversal sorts (lon, lat, lev) tuples lexicographically.
    nx,ny,nz = g.shape
    cells = [(x,y,z) for x in 1:nx for y in 1:ny for z in 1:nz]
    base_pos = Dict(b=>i for (i,b) in enumerate(bases))
    cell_pos = Dict(c=>i for (i,c) in enumerate(cells))
    sm_of_cm = Vector{Int}(undef,N)
    cm_of_sm = similar(sm_of_cm)
    linear = LinearIndices(g.shape)
    for (i,c) in enumerate(cells)
        offset = linear[c...] - 1
        for (s,b) in enumerate(blocks)
            cm = (i-1)*NS+s
            sm = b.base+offset
            sm_of_cm[cm] = sm
            cm_of_sm[sm] = cm
        end
    end
    return (;sm_of_cm,cm_of_sm,NS,NC,N,bases,base_pos,cells,cell_pos)
end

function input_blocks(vm,grid,perm,n)
    blocks = [EA._layout_block(vm,"CellInputs.F$i") for i in 1:n]
    foreach(b->check_grid_block(b,grid.shape),blocks)
    linear = LinearIndices(grid.shape)
    return [b.base-1 for b in blocks], [linear[c...] for c in perm.cells]
end
