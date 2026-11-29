# The Julia side of bridge roadmap B0.5 (the garbage-collection read): the
# collector's counters read around an explicit collection and around one
# `run_case`, called by a Python process through juliacall and run by a plain
# Julia process as the comparison.
#
# Included into Main by b05_gc.py, and by a plain Julia process alike:
#
#     julia --project=. -e 'Base.include(Main, ARGS[1]); B05.main(ARGS[2:end])' b05_gc.jl sequence AdvDiff advection2d_dg_insolve_native
#
# It is a probe: no package and no project of its own. Every function that
# reports returns one string of tab-separated lines, so that Python prints the
# text Julia would have printed. Jexpresso is loaded by the caller (`using
# Jexpresso` in Main) before `episode_text` is called.

module B05

import LinearAlgebra

const MIB = 1024 * 1024
const MODES = ("on", "logging", "disabled")
# The sequence of the explanation file's B0.5; b05_gc.py holds the same list.
const SEQUENCE = (("E1", "on"), ("E2", "on"), ("E3", "on"), ("E4", "logging"), ("E5", "disabled"), ("E6", "on"))
# An episode's output directory is named to the second: episodes are kept
# more than a second apart, or a short one would share its successor's name.
const GAP_SECONDS = 1.1

# A package loaded after this module was defined is called through
# invokelatest.
late(f, args...) = Base.invokelatest(f, args...)

# ------------------------------------------------------------ the counters

struct Reading
    pause::Int          # collections so far (Base.gc_num().pause)
    gc_ns::Int          # time in collection so far (total_time), the figure @time reports
    full_sweep::Int     # full collections so far
    max_pause_ns::Int   # the longest pause so far, or -1 if this Julia has no such counter
    live::Int           # Base.gc_live_bytes()
    ns::Int             # time_ns()
end

counter(g, name::Symbol) = hasproperty(g, name) ? Int(getproperty(g, name)) : -1

function reading()
    g = Base.gc_num()
    return Reading(
        Int(g.pause),
        Int(g.total_time),
        Int(g.full_sweep),
        counter(g, :max_pause),
        Int(Base.gc_live_bytes()),
        Int(time_ns()),
    )
end

ms(ns) = string(round(ns / 1.0e6; digits = 3))
mib(bytes) = string(round(bytes / MIB; digits = 1))

function delta_fields(a::Reading, b::Reading)
    return String[
        "wall_ms=" * ms(b.ns - a.ns),
        "pauses=" * string(b.pause - a.pause),
        "full_sweeps=" * string(b.full_sweep - a.full_sweep),
        "gc_ms=" * ms(b.gc_ns - a.gc_ns),
        "live_before_mib=" * mib(a.live),
        "live_after_mib=" * mib(b.live),
        "max_pause_so_far_ms=" * (b.max_pause_ns < 0 ? "-" : ms(b.max_pause_ns)),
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

# ------------------------------------------------- the instrument control
#
# `n` explicit full collections, `n` explicit incremental ones, one explicit
# collection with the collector disabled, and one after it is enabled again.
# The `check` lines are signal X3 of the explanation file's B0.5.

function control_text(tag, n)
    tag, n = String(tag), Int(n)
    lines = String[]
    full_ms = Float64[]
    full_sweeps = 0
    full_pauses = 0
    for i in 1:n
        a = reading()
        GC.gc()
        b = reading()
        push!(full_ms, (b.ns - a.ns) / 1.0e6)
        full_sweeps += b.full_sweep - a.full_sweep
        full_pauses += b.pause - a.pause
        push!(lines, line("gc", tag, "full", i, delta_fields(a, b)...))
    end
    incr_ms = Float64[]
    incr_sweeps = 0
    for i in 1:n
        a = reading()
        GC.gc(false)
        b = reading()
        push!(incr_ms, (b.ns - a.ns) / 1.0e6)
        incr_sweeps += b.full_sweep - a.full_sweep
        push!(lines, line("gc", tag, "incremental", i, delta_fields(a, b)...))
    end
    was = GC.enable(false)
    a = reading()
    GC.gc()
    b = reading()
    GC.enable(was)
    push!(lines, line("gc", tag, "disabled", 1, delta_fields(a, b)...))
    c = reading()
    GC.gc()
    d = reading()
    push!(lines, line("gc", tag, "enabled_again", 1, delta_fields(c, d)...))

    push!(lines, line("check", "X3", "$tag:full_sweeps_equal_calls", verdict(full_sweeps == n), "$full_sweeps of $n"))
    quiet = (b.pause - a.pause == 0) && (b.full_sweep - a.full_sweep == 0)
    push!(lines, line("check", "X3", "$tag:disabled_gc_does_nothing", verdict(quiet), "pauses=$(b.pause - a.pause) full_sweeps=$(b.full_sweep - a.full_sweep)"))
    push!(lines, line("value", tag, "collector_was_enabled", was))
    push!(lines, line("value", tag, "full_calls", n))
    push!(lines, line("value", tag, "full_pauses", full_pauses))
    push!(lines, line("value", tag, "full_median_ms", round(median(full_ms); digits = 3)))
    push!(lines, line("value", tag, "full_min_ms", round(minimum(full_ms); digits = 3)))
    push!(lines, line("value", tag, "full_max_ms", round(maximum(full_ms); digits = 3)))
    push!(lines, line("value", tag, "incremental_median_ms", round(median(incr_ms); digits = 3)))
    push!(lines, line("value", tag, "incremental_full_sweeps", incr_sweeps))
    push!(lines, line("value", tag, "disabled_call_ms", ms(b.ns - a.ns)))
    push!(lines, line("value", tag, "live_mib", mib(d.live)))
    return join(lines, "\n")
end

# ------------------------------------------------------------- one episode
#
# One `Jexpresso.run_case` with the counters read before and after it.
# "logging" prints one line per collection to stderr (GC.enable_logging);
# "disabled" holds the collector off for the whole call.

function episode_text(benchmark, case, label, mode)
    benchmark, case, label, mode = String(benchmark), String(case), String(label), String(mode)
    mode in MODES || error("b05: no such mode: $mode")
    jexpresso = getfield(Main, :Jexpresso)
    mode == "logging" && GC.enable_logging(true)
    mode == "disabled" && GC.enable(false)
    a = reading()
    b = a
    try
        late(jexpresso.run_case, benchmark, case)
    finally
        b = reading()
        mode == "disabled" && GC.enable(true)
        mode == "logging" && GC.enable_logging(false)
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
    (length(args) == 3 && String(args[1]) == "sequence") || error("b05: usage: sequence <benchmark> <case>")
    benchmark, case = String(args[2]), String(args[3])
    say(io, "control", "julia", join(args, ' '))
    say(io, runtime_text())
    t0 = time()
    Core.eval(Main, :(using Jexpresso))
    say(io, "loaded", "jexpresso", round(time() - t0; digits = 2))
    say(io, control_text("start", 10))
    for (label, mode) in SEQUENCE
        sleep(GAP_SECONDS)
        say(io, "episode_begin", label, mode)
        say(io, episode_text(benchmark, case, label, mode))
        say(io, "episode_end", label)
    end
    say(io, control_text("end", 10))
    say(io, "control_done", "sequence")
    return nothing
end

end # module B05
