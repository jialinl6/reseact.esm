# A saved concentration field does not carry the first-step proposal
# used by each independent cell on the following macro step. Keep this
# small vector next to the Zarr store at the final committed output.
function cell_checkpoint_header(t, perm)
    dims = ntuple(d -> maximum(c[d] for c in perm.cells), 3)
    return JSON3.write((; version=1, time=Float64(t), epoch=string(EPOCH_DATE),
        resolution=RES, origin=(SLICE.lon0,SLICE.lat0), dims, names=perm.bases,
        dt=MACRO_DT, limit=CELL_H_MAX, rule=CELL_CHEM, lu=CHEM_LU,
        atol=ATOL_CHEM, rtol=RTOL_CHEM))
end

function cell_checkpoint!(mode, store, header, guesses::Vector{Float64})
    path = normpath(store)*".cell_steps"
    if mode == :read
        open(path,"r") do io
            readline(io) == header || error("Incompatible cell checkpoint at $path")
            read!(io, guesses)
            eof(io) || error("Unexpected data after cell checkpoint at $path")
        end
    end
    all(h->0<h<=CELL_H_MAX,guesses) || error("Invalid cell step in $path")
    if mode == :write
        mktemp(dirname(path)) do tmp,io
            println(io,header)
            write(io,guesses)
            close(io)
            mv(tmp,path)
        end
    elseif mode != :read
        error("Unknown checkpoint mode $mode")
    end
    say("CELL checkpoint $mode $(length(guesses)) proposals at $path")
end
