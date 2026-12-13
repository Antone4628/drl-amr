# Bridge B1.1: the sequence both hosts run against the glue package.
#
# Plain Julia runs this file as its script; `b11_glue.py` includes it into Main
# through juliacall. Jexpresso's project is the active project and
# `backends/jexpresso` is a package directory on the load path. It judges the
# signals of beat 1 that live on the Julia side (L1, V1 to V4, T1, M1 and the
# cache half of C1), one `check` line each, and prints what is only recorded
# as `record` and `module` lines. The clone is never altered: the refusals are
# provoked on scratch copies in a temporary directory.
using LinearAlgebra
using Logging

const B11_EXPECTED = [
    "src" => "3173f034e6bbbf7aa619f9840ce99ac3e4d15f77",
    "problems/drivers.jl" => "3cd9c3d2616ddae07bee25b34138c9804192f4e3",
    "problems/AbstractEquations.jl" => "c52ddfc9ea1bce163f291abc7a2f8a988fbb7fd2",
    "GridapP4est version" => "0.3.11",
    "GridapP4est slug" => "qMapF",
    "P4est_wrapper version" => "0.2.5",
    "P4est_wrapper slug" => "J31xc",
]
const B11_VARIABLE = "JEXPRESSO_GLUE_UNVERIFIED"
const B11_FAILED = Ref(0)

function b11_check(signal, ok::Bool, detail...)
    ok || (B11_FAILED[] += 1)
    println(join(("check", signal, ok ? "OK" : "FAIL", detail...), '\t'))
    flush(stdout)
    return ok
end
b11_record(k, v...) = (println(join(("record", k, v...), '\t')); flush(stdout))
b11_oneline(text) = replace(String(text), '\n' => " | ")

function b11_finish()
    println(join(("result", "glue", B11_FAILED[] == 0 ? "OK" : "FAIL", B11_FAILED[]), '\t'))
    println("sequence_done")
    flush(stdout)
end

# Run `f` with warnings captured; return what it returned or threw, and the log.
function b11_capture(f)
    io = IOBuffer()
    outcome = try
        with_logger(f, SimpleLogger(io, Logging.Warn))
    catch err
        err
    end
    return outcome, String(take!(io))
end

function b11_copy(root, dst)
    mkpath(joinpath(dst, "problems"))
    cp(joinpath(root, "src"), joinpath(dst, "src"))
    for name in ("drivers.jl", "AbstractEquations.jl")
        cp(joinpath(root, "problems", name), joinpath(dst, "problems", name))
    end
    return dst
end

b11_record("julia", VERSION)
b11_record("active_project", Base.active_project())
for p in Base.load_path()
    b11_record("load_path", p)
end
b11_record("openblas_env", get(ENV, "OPENBLAS_NUM_THREADS", "unset"))
b11_record("unverified_env", get(ENV, B11_VARIABLE, "unset"))
b11_blas_start = LinearAlgebra.BLAS.get_num_threads()
b11_record("blas_at_start", b11_blas_start)

b11_t = time()
using Jexpresso
b11_record("using_jexpresso_s", round(time() - b11_t; digits=2))
b11_mpi_before = Jexpresso.MPI.Initialized()

# The load, with its warnings captured: at the pin it must raise and say nothing.
b11_t = time()
b11_load, b11_load_log = b11_capture(() -> @eval Main using JexpressoGlue)
b11_record("using_glue_s", round(time() - b11_t; digits=2))
if b11_load isa Exception
    b11_check("L1", false, "load_failed", b11_oneline(sprint(showerror, b11_load)))
    b11_finish()
    error("B1.1: the glue did not load; nothing further runs")
end

b11_dir = pkgdir(JexpressoGlue)
b11_record("glue_dir", b11_dir)
b11_check("L1", endswith(b11_dir, joinpath("drl-amr", "backends", "jexpresso", "JexpressoGlue")), "glue_dir")
b11_check("L1", JexpressoGlue.Jexpresso === Jexpresso, "one_jexpresso_module")

b11_blas_after = LinearAlgebra.BLAS.get_num_threads()
b11_record("blas_after_load", b11_blas_after)
if haskey(ENV, "OPENBLAS_NUM_THREADS")
    b11_record("T1", "not judged: OPENBLAS_NUM_THREADS is set")
else
    b11_check("T1", b11_blas_start == 12, "blas_before", b11_blas_start)
    b11_check("T1", b11_blas_after == 1, "blas_after", b11_blas_after)
end

b11_check("M1", !b11_mpi_before, "mpi_initialized_before", b11_mpi_before)
b11_check("M1", !Jexpresso.MPI.Initialized(), "mpi_initialized_after", Jexpresso.MPI.Initialized())

# V1: the fingerprint at the pin, against values written here and not read
# from the glue, then against the glue's own constants.
b11_root = JexpressoGlue.jexpresso_root()
b11_record("jexpresso_root", b11_root)
b11_record("verified_commit", JexpressoGlue.VERIFIED_COMMIT)
b11_fp = JexpressoGlue.fingerprint(b11_root)
for rep in 1:2
    b11_record("fingerprint_ms", rep, round(1000 * @elapsed(JexpressoGlue.fingerprint(b11_root)); digits=2))
end
b11_check("V1", length(b11_fp) == length(B11_EXPECTED), "field_count", length(b11_fp))
for (i, (name, value)) in enumerate(B11_EXPECTED)
    got = i <= length(b11_fp) ? b11_fp[i] : ("(absent)" => "(absent)")
    b11_check("V1", got == (name => value), name, last(got))
end
b11_check("V1", isempty(JexpressoGlue.mismatches(b11_fp, JexpressoGlue.VERIFIED)), "no_mismatch_with_constants")
b11_check("V1", isempty(b11_load_log), "load_printed_no_warning", b11_oneline(b11_load_log))

# V2: one field of the expected value altered, each in turn.
for i in eachindex(JexpressoGlue.VERIFIED)
    altered = copy(JexpressoGlue.VERIFIED)
    name = first(altered[i])
    altered[i] = name => "altered"
    lines = JexpressoGlue.mismatches(b11_fp, altered)
    b11_check("V2", length(lines) == 1 && startswith(lines[1], name * ":"), name, length(lines))
end

# V3 and V4: scratch copies of the fingerprinted files, outside the clone and
# outside the working directory. The override is unset for V3 whatever the
# process's environment holds.
b11_tmp = mktempdir()
b11_clean = b11_copy(b11_root, joinpath(b11_tmp, "clean"))
b11_byte = b11_copy(b11_root, joinpath(b11_tmp, "byte"))
b11_store = b11_copy(b11_root, joinpath(b11_tmp, "store"))
open(io -> write(io, "\n"), joinpath(b11_byte, "src", "Jexpresso.jl"), "a")
write(joinpath(b11_store, "src", ".DS_Store"), "not tracked")

b11_names_src(text) = occursin("  src: verified", text) && !occursin("problems/drivers.jl:", text)

withenv(B11_VARIABLE => nothing) do
    out, log = b11_capture(() -> JexpressoGlue.verify_source(b11_clean))
    b11_check("V3", out === nothing && isempty(log), "unaltered_copy_passes", b11_oneline(out isa Exception ? sprint(showerror, out) : log))
    for (label, dir) in (("appended_byte", b11_byte), ("ds_store", b11_store))
        out, log = b11_capture(() -> JexpressoGlue.verify_source(dir))
        text = out isa Exception ? sprint(showerror, out) : ""
        b11_check("V3", out isa ErrorException && b11_names_src(text), label * "_throws_naming_src")
        b11_record("V3_message", label, b11_oneline(text))
    end
end

withenv(B11_VARIABLE => "1") do
    out, log = b11_capture(() -> JexpressoGlue.verify_source(b11_byte))
    b11_check("V4", out === nothing && b11_names_src(log), "override_warns_naming_src_and_returns")
    b11_record("V4_warning", b11_oneline(log))
end

# The cache half of C1, as this process sees it. The glue has exactly one
# cache file. The solver has one for each of its worktrees that has been
# loaded, so its count is at least one, and whether it was rebuilt is the
# checkpoint's to judge, by the compiled libraries' sums.
for name in ("Jexpresso", "JexpressoGlue")
    id = Base.identify_package(name)
    files = id === nothing ? String[] : Base.find_all_in_cache_path(id)
    b11_check("C1", name == "Jexpresso" ? length(files) >= 1 : length(files) == 1, "cache_files_" * name,
              length(files))
    for f in sort(files)
        b11_record("cache_file", name, f)
    end
end

# Recorded: every loaded module, for a comparison between the two hosts.
for line in sort([string(id.name, '\t', something(pkgversion(m), "none")) for (id, m) in Base.loaded_modules])
    println("module\t", line)
end

b11_finish()
