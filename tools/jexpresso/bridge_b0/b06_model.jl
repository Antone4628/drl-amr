# The Julia side of bridge roadmap B0.6 (the throughput model): the collector's
# counters read around bare collections over a ballast, and around each
# `run_case` of a sequence with the collector on and held off, called by a
# Python process through juliacall and run by a plain Julia process as the
# comparison.
#
# Included into Main by b06_model.py, and by a plain Julia process alike:
#
#     julia --project=. -e 'Base.include(Main, ARGS[1]); B06.main(ARGS[2:end])' b06_model.jl sequence AdvDiff advection2d_dg_insolve_native
#
# It is a probe: no package and no project of its own. Every function that
# reports returns one string of tab-separated lines, so that Python prints the
# text Julia would have printed. Jexpresso is loaded by the caller (`using
# Jexpresso` in Main) before `episode_text` is called. The timers the model is
# built from are Jexpresso's own printed lines; b06_table.py reads them.

module B06

import LinearAlgebra

const MIB = 1024 * 1024
const MODES = ("on", "off")
# The sequence of the explanation file's B0.6; b06_model.py holds the same list.
const SEQUENCE = (("E1", "on"), ("E2", "on"), ("E3", "off"), ("E4", "on"), ("E5", "off"))
# An episode's output directory is named to the second: episodes are kept
# more than a second apart, or a short one would share its successor's name.
const GAP_SECONDS = 1.1
const GC_CALLS = 10
# The ballast of large arrays is this many arrays; the ballast of small ones
# is arrays of SMALL_WORDS Float64 each, counted at SMALL_BYTES apiece (an
# estimate: the rise it gives is measured and printed).
const LARGE_PIECES = 64
const SMALL_WORDS = 8
const SMALL_BYTES = 96

# A package loaded after this module was defined is called through
# invokelatest.
late(f, args...) = Base.invokelatest(f, args...)

# ------------------------------------------------------------ the counters

struct Reading
    pause::Int          # collections so far (Base.gc_num().pause)
    gc_ns::Int          # time in collection so far (total_time), the figure @time reports
    full_sweep::Int     # full collections so far
    live::Int           # Base.gc_live_bytes()
    ns::Int             # time_ns()
end

function reading()
    g = Base.gc_num()
    return Reading(Int(g.pause), Int(g.total_time), Int(g.full_sweep), Int(Base.gc_live_bytes()), Int(time_ns()))
end

ms(ns) = string(round(ns / 1.0e6; digits = 3))
mibs(bytes) = string(round(bytes / MIB; digits = 1))

function delta_fields(a::Reading, b::Reading)
    return String[
        "wall_ms=" * ms(b.ns - a.ns),
        "pauses=" * string(b.pause - a.pause),
        "full_sweeps=" * string(b.full_sweep - a.full_sweep),
        "gc_ms=" * ms(b.gc_ns - a.gc_ns),
        "live_before_mib=" * mibs(a.live),
        "live_after_mib=" * mibs(b.live),
    ]
end

function median(values::Vector{Float64})
    s = sort(values)
    k = length(s)
    k == 0 && return NaN
    return isodd(k) ? s[div(k + 1, 2)] : (s[div(k, 2)] + s[div(k, 2) + 1]) / 2
end

line(parts...) = join(parts, '\t')
verdict(ok::Bool) = ok ? "OK" : "FAIL"

# ------------------------------------------------------- bare collections
#
# `n` explicit full collections, each timed with the counters read around it.

function gc_text(tag, n)
    tag, n = String(tag), Int(n)
    lines = String[]
    full_ms = Float64[]
    sweeps = 0
    pauses = 0
    last = reading()
    for i in 1:n
        a = reading()
        GC.gc()
        b = reading()
        push!(full_ms, (b.ns - a.ns) / 1.0e6)
        sweeps += b.full_sweep - a.full_sweep
        pauses += b.pause - a.pause
        last = b
        push!(lines, line("gc", tag, "full", i, delta_fields(a, b)...))
    end
    push!(lines, line("value", tag, "full_calls", n))
    push!(lines, line("value", tag, "full_pauses", pauses))
    push!(lines, line("value", tag, "full_sweeps", sweeps))
    push!(lines, line("value", tag, "full_median_ms", round(median(full_ms); digits = 3)))
    push!(lines, line("value", tag, "full_min_ms", round(minimum(full_ms); digits = 3)))
    push!(lines, line("value", tag, "full_max_ms", round(maximum(full_ms); digits = 3)))
    push!(lines, line("value", tag, "live_mib", mibs(last.live)))
    return join(lines, "\n")
end

# ------------------------------------------------------ the ballast control
#
# Bare collections with nothing added, then over `size_mib` MiB held as a few
# large numeric arrays, then over about the same held as many small arrays,
# then with nothing again. The `check` line is signal Z6 of the explanation
# file's B0.6: the large ballast raises the live heap by its size within 5 %.

function live_after_collection()
    GC.gc()
    return Int(Base.gc_live_bytes())
end

function large_ballast(size_mib::Int)
    words = div(size_mib * MIB, 8 * LARGE_PIECES)
    return [fill(1.0, words) for _ in 1:LARGE_PIECES]
end

function small_ballast(size_mib::Int)
    count = div(size_mib * MIB, SMALL_BYTES)
    held = Vector{Vector{Float64}}(undef, count)
    for i in 1:count
        held[i] = fill(1.0, SMALL_WORDS)
    end
    return held
end

function ballast_text(size_mib)
    size_mib = Int(size_mib)
    lines = String[]
    base = live_after_collection()
    push!(lines, gc_text("base", GC_CALLS))

    large = large_ballast(size_mib)
    rise = live_after_collection() - base
    push!(lines, line("value", "large", "live_rise_mib", mibs(rise)))
    push!(lines, gc_text("large", GC_CALLS))
    push!(lines, line("value", "large", "objects", length(large)))
    ok = abs(rise - size_mib * MIB) <= 0.05 * size_mib * MIB
    push!(lines, line("check", "Z6", "large_ballast_rise_within_5_percent", verdict(ok), "rise_mib=" * mibs(rise) * " asked_mib=" * string(size_mib)))
    large = nothing

    released = live_after_collection()
    push!(lines, line("value", "released", "live_above_base_mib", mibs(released - base)))

    small = small_ballast(size_mib)
    rise = live_after_collection() - base
    push!(lines, line("value", "small", "live_rise_mib", mibs(rise)))
    push!(lines, gc_text("small", GC_CALLS))
    push!(lines, line("value", "small", "objects", length(small)))
    push!(lines, line("value", "small", "bytes_per_object", round(rise / length(small); digits = 1)))
    small = nothing

    after = live_after_collection()
    push!(lines, line("value", "after", "live_above_base_mib", mibs(after - base)))
    push!(lines, gc_text("after", GC_CALLS))
    return join(lines, "\n")
end

# ------------------------------------------------------------- one episode
#
# One `Jexpresso.run_case` with the counters read before and after it. "off"
# holds the collector off for the whole call.

function episode_text(benchmark, case, label, mode)
    benchmark, case, label, mode = String(benchmark), String(case), String(label), String(mode)
    mode in MODES || error("b06: no such mode: $mode")
    jexpresso = getfield(Main, :Jexpresso)
    mode == "off" && GC.enable(false)
    a = reading()
    b = a
    try
        late(jexpresso.run_case, benchmark, case)
    finally
        b = reading()
        mode == "off" && GC.enable(true)
        flush(stdout)
    end
    return line("episode", label, "mode=" * mode, delta_fields(a, b)...)
end

function runtime_text()
    lines = String[
        string("runtime\tjulia_version\t", VERSION),
        string("runtime\tnthreads\t", Threads.nthreads()),
        string("runtime\tngcthreads\t", Threads.ngcthreads()),
        string("runtime\thandle_signals\t", Base.JLOptions().handle_signals),
        string("runtime\tblas_threads\t", LinearAlgebra.BLAS.get_num_threads()),
        string("runtime\topenblas_num_threads_env\t", get(ENV, "OPENBLAS_NUM_THREADS", "<unset>")),
        string("runtime\tinsolve_tend_env\t", get(ENV, "INSOLVE_TEND", "<unset>")),
        string("runtime\tinsolve_dt_out_env\t", get(ENV, "INSOLVE_DT_OUT", "<unset>")),
        string("runtime\tpid\t", getpid()),
        string("runtime\tcwd\t", pwd()),
    ]
    return join(lines, "\n")
end

# ---------------------------------------------- the plain-Julia comparison

function say(io::IO, parts...)
    println(io, join(parts, '\t'))
    flush(io)
    return nothing
end

function main(args)
    io = stdout
    (length(args) == 3 && String(args[1]) == "sequence") || error("b06: usage: sequence <benchmark> <case>")
    benchmark, case = String(args[2]), String(args[3])
    say(io, "control", "julia", join(args, ' '))
    say(io, runtime_text())
    t0 = time()
    Core.eval(Main, :(using Jexpresso))
    say(io, "loaded", "jexpresso", round(time() - t0; digits = 2))
    say(io, gc_text("start", GC_CALLS))
    for (label, mode) in SEQUENCE
        sleep(GAP_SECONDS)
        say(io, "episode_begin", label, mode)
        say(io, episode_text(benchmark, case, label, mode))
        say(io, "episode_end", label)
    end
    say(io, gc_text("end", GC_CALLS))
    say(io, "control_done", "sequence")
    return nothing
end

end # module B06
