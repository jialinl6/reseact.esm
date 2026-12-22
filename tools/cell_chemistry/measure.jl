using Printf: @sprintf
# Optional instrumentation. Live bytes after a full collection estimate the
# retained Julia heap. Linux RSS also includes native allocations and code.
const CELL_PROFILE = get(ENV, "RESEACT_CELL_PROFILE", "0") == "1"
const BUILD_GC = get(ENV, "RESEACT_BUILD_GC", "0") == "1"
function build_measure(stage; collect_heap=false)
    (CELL_PROFILE || BUILD_GC) || return
    function sample(tag)
        status = read("/proc/self/status", String)
        kb(field) = parse(Int, match(Regex(field * ":\\s+(\\d+)"), status)[1])
        say(@sprintf("MEM stage=%s tag=%s unix=%.3f rss_kib=%d peak_kib=%d heap_bytes=%d gc_s=%.3f",
                     stage, tag, time(), kb("VmRSS"), kb("VmHWM"), Base.gc_live_bytes(), Base.gc_time_ns()*1e-9))
    end
    CELL_PROFILE && sample("sample")
    if collect_heap && BUILD_GC
        GC.gc(true)
        CELL_PROFILE && sample("full_gc")
    end
end
