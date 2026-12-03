# Bridge B1.2: the sequence both hosts run against the glue's loader and build.
#
# Plain Julia runs this file as its script; `b12_case.py` includes it into Main
# through juliacall. Jexpresso's project is the active project and
# `backends/jexpresso` is a package directory on the load path. The process
# runs in a directory of its own, outside the clone, with `meshes` linked in.
#
# It loads the case in B12_CASE_DIR with `JexpressoGlue.load_case`, builds its
# mesh twice with `build_mesh`, and judges the signals of beat 1 that live on
# the Julia side (K1 to K3, M1, N1, I1's count, I2, O1, B1, the in-process half
# of H1), one `check` line each. What is compared outside the process is
# printed for the block that runs it: the inputs as `input` lines in the native
# control's format (I1), the mesh as `summary` lines (H1 across processes).
# B2 is read from this process's log by search.
#
# B12_MODE says how the load and the build are composed:
#   statements   two top-level statements of this file
#   function     one function body that does both (signal W1)
#   given        done by the host before this file runs (`b12_case.py --mode
#                calls`), which leaves them in Main.B12_GIVEN_CASE and
#                Main.B12_GIVEN_BUILT
#
# Nothing here writes `Jexpresso.rank`, `isdefined(Jexpresso, :rank)` or
# `getglobal(Jexpresso, :rank)`: each binds the name to LinearAlgebra's
# function and breaks the loader. Names in the solver's module are asked about
# through `JexpressoGlue.solver_owns` and read through `solver_value`.
#
# The expected values are written here and not read from the glue: the hashes
# are git's (`git rev-parse HEAD:tools/jexpresso/cases/<case>` in drl-amr,
# `git hash-object <mesh>`), and the mesh's counts are the native control's.
using Jexpresso
using JexpressoGlue

const B12_TREE = "4d878ee8d4880433418f6ca7766aec9f7b77d04a"
const B12_BLOB = "79072abf9e7a58d37833bc038737ba9ddb9bf53e"
const B12_EQUATIONS = "AdvDiff"
const B12_NAME = "advection2d_dg_insolve_native"
const B12_INPUT_COUNT = 251
const B12_PATH_KEYS = (:_case_dir, :_user_input_file, :output_dir, :restart_output_file_path)
const B12_OWNED = (
    :comm, :rank, :nparts, :parsed_equations, :parsed_equations_case_name,
    :case_name_dir, :user_input_file, :inputs, :OUTPUT_DIR, :ENERGY_EQUATION_THETA,
    :user_inputs, :initialize, :user_get_preadapt_flags!,
)
const B12_NOT_OWNED = (:driver,)
const B12_MESH = [
    "nelem" => "22",
    "npoin" => "550",
    "ngl" => "5",
    "nsd" => "2",
    "levels" => "22",
    "elements at level 0" => "14",
    "elements at level 1" => "8",
    "conforming faces" => "35",
    "mortar child halves" => "12",
    "mortar parent faces" => "6",
]

const B12_MODE = get(ENV, "B12_MODE", "")
const B12_DIR = get(ENV, "B12_CASE_DIR", "")
const B12_MESH_LOG = get(ENV, "B12_CONTROL_MESH_LOG", "")
const B12_FAILED = Ref(0)

function b12_check(signal, ok::Bool, detail...)
    ok || (B12_FAILED[] += 1)
    println(join(("check", signal, ok ? "OK" : "FAIL", detail...), '\t'))
    flush(stdout)
    return ok
end
b12_record(k, v...) = (println(join(("record", k, v...), '\t')); flush(stdout))
b12_oneline(text) = replace(String(text), '\n' => " | ", '\t' => " ")

function b12_finish()
    println(join(("result", "case", B12_FAILED[] == 0 ? "OK" : "FAIL", B12_FAILED[]), '\t'))
    println("sequence_done")
    flush(stdout)
end

"A value as one line of text, as the native control prints it."
function b12_text(value)
    shown = try
        repr(value)
    catch err
        string("(repr failed: ", typeof(err), ")")
    end
    return replace(shown, "\n" => "\\n", "\t" => "\\t")
end

"The inputs as the native control's `input` lines, sorted by key."
function b12_input_lines(inputs)
    return [
        join(("input", b12_text(key), string(typeof(inputs[key])), b12_text(inputs[key])), '\t')
        for key in sort!(collect(keys(inputs)); by=string)
    ]
end

"What `f` threw, as text, or the empty string if it returned."
function b12_thrown(f)
    try
        f()
        return ""
    catch err
        return sprint(showerror, err)
    end
end

# Before any load: MPI's state and the names the solver's module owns.
function b12_before()
    state = Dict(JexpressoGlue.mpi_state())
    b12_check("M1", state["initialized"] == "false", "mpi_initialized_before_load", state["initialized"])
    for name in (B12_OWNED..., B12_NOT_OWNED...)
        b12_record("owned_before", name, JexpressoGlue.solver_owns(name))
    end
    b12_record("loaded_case_dir_before", b12_text(Jexpresso._LOADED_CASE_DIR[]))
    return nothing
end

# K1's hash, K2 and K3: pure, on the case directory and on scratch copies.
function b12_pure()
    b12_check("K1", JexpressoGlue.case_tree(B12_DIR) == B12_TREE, "case_tree", JexpressoGlue.case_tree(B12_DIR))

    tmp = mktempdir()
    clean = cp(B12_DIR, joinpath(tmp, "clean"))
    byte = cp(B12_DIR, joinpath(tmp, "byte"))
    store = cp(B12_DIR, joinpath(tmp, "store"))
    open(io -> write(io, "\n"), joinpath(byte, "user_flux.jl"), "a")
    write(joinpath(store, ".DS_Store"), "not tracked")

    text = b12_thrown(() -> JexpressoGlue.check_case(clean; expected_tree=B12_TREE))
    b12_check("K2", isempty(text), "unaltered_copy_passes", b12_oneline(text))
    b12_check("K2", JexpressoGlue.case_tree(clean) == B12_TREE, "unaltered_copy_hash", JexpressoGlue.case_tree(clean))
    for (label, dir) in (("appended_byte", byte), ("ds_store", store))
        text = b12_thrown(() -> JexpressoGlue.check_case(dir; expected_tree=B12_TREE))
        found = match(r"found tree\s+([0-9a-f]{40})", text)
        ok = occursin(dir, text) && occursin(B12_TREE, text) && found !== nothing && found[1] != B12_TREE
        b12_check("K2", ok, label * "_throws_naming_directory_and_both_hashes")
        b12_record("K2_message", label, b12_oneline(text))
    end

    text = b12_thrown(() -> JexpressoGlue.assert_one_rank(1))
    b12_check("K3", isempty(text), "one_rank_returns", b12_oneline(text))
    text = b12_thrown(() -> JexpressoGlue.assert_one_rank(2))
    b12_check("K3", occursin("one of 2", text), "two_ranks_throws_naming_2")
    b12_record("K3_message", b12_oneline(text))
    return nothing
end

# The load and the build inside one function body (signal W1).
function b12_both()
    t = time()
    case = JexpressoGlue.load_case(B12_DIR; equations=B12_EQUATIONS, expected_tree=B12_TREE, expected_mesh_blob=B12_BLOB)
    load_s = time() - t
    listing = readdir(case.output_dir)
    lines = b12_input_lines(case.inputs)
    t = time()
    built = JexpressoGlue.build_mesh(case)
    build_s = time() - t
    return case, built, load_s, build_s, listing, lines
end

# After the load. `listing` is what the output directory held before any
# build, or `nothing` when the host judged that itself.
function b12_report_load(case, listing, lines)
    b12_check("K1", case.tree == B12_TREE, "loaded_tree", case.tree)
    b12_check("K1", case.mesh_blob == B12_BLOB, "loaded_mesh_blob", case.mesh_blob)
    b12_record("mesh_file", case.mesh_file)
    b12_record("case_directory", case.directory)
    b12_record("output_dir", case.output_dir)

    state = Dict(JexpressoGlue.mpi_state())
    b12_check("M1", state["initialized"] == "true", "mpi_initialized", state["initialized"])
    b12_check("M1", state["finalized"] == "false", "mpi_finalized", state["finalized"])
    b12_check("M1", state["size"] == "1", "mpi_size", state["size"])
    b12_check("M1", state["rank"] == "0", "mpi_rank", state["rank"])
    b12_check("M1", endswith(state["thread level"], "ThreadLevel(2)"), "mpi_thread_level", state["thread level"])

    for name in B12_OWNED
        b12_check("N1", JexpressoGlue.solver_owns(name), "owned", name)
    end
    for name in B12_NOT_OWNED
        b12_check("N1", !JexpressoGlue.solver_owns(name), "not_owned", name)
    end
    value = JexpressoGlue.solver_value
    b12_check("N1", value(:rank) == 0, "rank", value(:rank))
    b12_check("N1", value(:nparts) == 1, "nparts", value(:nparts))
    b12_check("N1", value(:parsed_equations) == B12_EQUATIONS, "parsed_equations", value(:parsed_equations))
    b12_check("N1", value(:parsed_equations_case_name) == B12_NAME, "parsed_equations_case_name", value(:parsed_equations_case_name))
    b12_check("N1", value(:case_name_dir) == case.directory, "case_name_dir")
    b12_check("N1", value(:user_input_file) == joinpath(case.directory, "user_inputs.jl"), "user_input_file")
    b12_check("N1", value(:inputs) === case.inputs, "inputs_is_the_same_object")
    b12_check("N1", value(:OUTPUT_DIR) == case.output_dir, "OUTPUT_DIR", value(:OUTPUT_DIR))
    b12_check("N1", value(:ENERGY_EQUATION_THETA)[] == true, "energy_flag", value(:ENERGY_EQUATION_THETA)[])
    b12_check("N1", Jexpresso._LOADED_CASE_DIR[] == "", "loaded_case_dir_empty", b12_text(Jexpresso._LOADED_CASE_DIR[]))

    inputs = case.inputs
    b12_check("I1", typeof(inputs) == Dict{Symbol,Any}, "inputs_type", typeof(inputs))
    b12_check("I1", length(inputs) == B12_INPUT_COUNT, "inputs_count", length(inputs))
    b12_check("I2", inputs[:_case_dir] == case.directory, "_case_dir", inputs[:_case_dir])
    b12_check("I2", case.directory == String(rstrip(abspath(B12_DIR), '/')), "case_directory_is_the_argument")
    b12_check("I2", inputs[:_user_input_file] == joinpath(case.directory, "user_inputs.jl"), "_user_input_file", inputs[:_user_input_file])
    stamped = Regex(string("^\\./output/", B12_EQUATIONS, "/", B12_NAME, "/output-\\d{2}[A-Za-z]{3}\\d{4}-\\d{6}\$"))
    b12_check("I2", occursin(stamped, inputs[:output_dir]), "output_dir", inputs[:output_dir])
    b12_check("I2", inputs[:output_dir] == case.output_dir, "output_dir_is_the_case's")
    b12_check("I2", inputs[:restart_output_file_path] == joinpath(case.output_dir, "restart"), "restart_output_file_path", inputs[:restart_output_file_path])

    if listing === nothing
        b12_record("O1", "the output directory before any build was judged by the host")
    else
        b12_check("O1", listing == ["user_inputs.jl"], "output_dir_holds_the_deck_alone", join(listing, ","))
    end
    deck = joinpath(case.directory, "user_inputs.jl")
    copy = joinpath(case.output_dir, "user_inputs.jl")
    b12_check("O1", isfile(copy) && read(copy) == read(deck), "deck_copy_identical")

    for text in lines
        println(text)
    end
    flush(stdout)
    return nothing
end

# After a build: the mesh as `summary` lines, and what the build changed.
function b12_report_build(built, label, lines)
    summary = JexpressoGlue.build_summary(built)
    for (name, value) in summary
        println(join(("summary", label, name, value), '\t'))
    end
    now = b12_input_lines(built.case.inputs)
    changed = setdiff(now, lines)
    b12_record("inputs_changed_since_printed", label, length(changed), length(now))
    for text in changed
        b12_record("inputs_changed_line", label, text)
    end
    b12_record("output_dir_holds", label, join(readdir(built.case.output_dir), ","))
    b12_record("cwd_holds", label, join(readdir("."), ","))
    b12_record("sem_fields", label, join(keys(built.sem), ","))
    flush(stdout)
    return summary
end

b12_record("julia", VERSION)
b12_record("cwd", pwd())
b12_record("active_project", Base.active_project())
b12_record("mode", B12_MODE)
b12_record("case_dir", B12_DIR)
b12_record("control_mesh_log", B12_MESH_LOG)
b12_record("INSOLVE_TEND", get(ENV, "INSOLVE_TEND", "(unset)"))
b12_record("openblas_env", get(ENV, "OPENBLAS_NUM_THREADS", "unset"))
b12_record("glue_dir", pkgdir(JexpressoGlue))
B12_MODE in ("statements", "function", "given") || error("B12_MODE must be statements, function or given; it is \"$B12_MODE\"")
isdir(B12_DIR) || error("B12_CASE_DIR is not a directory: \"$B12_DIR\"")

B12_MODE == "given" || b12_before()
b12_pure()

# Mode `statements`: the load is one top-level statement and the build is
# another. In the other modes these lines do nothing.
b12_t = time()
b12_case = B12_MODE == "statements" ? JexpressoGlue.load_case(B12_DIR; equations=B12_EQUATIONS, expected_tree=B12_TREE, expected_mesh_blob=B12_BLOB) : nothing
b12_load_s = time() - b12_t
b12_listing = B12_MODE == "statements" ? readdir(b12_case.output_dir) : nothing
b12_lines = B12_MODE == "statements" ? b12_input_lines(b12_case.inputs) : nothing
b12_t = time()
b12_built = B12_MODE == "statements" ? JexpressoGlue.build_mesh(b12_case) : nothing
b12_build_s = time() - b12_t

if B12_MODE == "function"
    b12_case, b12_built, b12_load_s, b12_build_s, b12_listing, b12_lines = b12_both()
elseif B12_MODE == "given"
    b12_case = Main.B12_GIVEN_CASE
    b12_built = Main.B12_GIVEN_BUILT
    b12_load_s = NaN
    b12_build_s = NaN
    b12_listing = nothing
    b12_lines = b12_input_lines(b12_case.inputs)
    b12_record("inputs_printed", "after the first build: the host loaded and built before this file ran")
end
b12_check("W1", b12_case isa JexpressoGlue.LoadedCase && b12_built isa JexpressoGlue.BuiltCase, "load_and_build_returned", B12_MODE)
b12_record("load_case_s", round(b12_load_s; digits=2))
b12_record("first_build_s", round(b12_build_s; digits=2))

b12_report_load(b12_case, b12_listing, b12_lines)
b12_first = b12_report_build(b12_built, "first", b12_lines)

b12_got = Dict(b12_first)
for (name, value) in B12_MESH
    b12_check("B1", get(b12_got, name, "(absent)") == value, name, get(b12_got, name, "(absent)"))
end
if isfile(B12_MESH_LOG)
    b12_check("O1", isfile("mesh.log") && read("mesh.log") == read(B12_MESH_LOG), "mesh_log_identical_to_the_control's")
else
    b12_check("O1", false, "no_control_mesh_log", B12_MESH_LOG)
end

b12_t = time()
b12_again = JexpressoGlue.build_mesh(b12_case)
b12_record("second_build_s", round(time() - b12_t; digits=2))
b12_second = b12_report_build(b12_again, "second", b12_lines)
b12_check("H1", b12_second == b12_first, "second_build_equals_first")
b12_check("H1", b12_again !== b12_built && b12_again.sem.mesh !== b12_built.sem.mesh, "second_build_is_a_new_mesh")

b12_state = Dict(JexpressoGlue.mpi_state())
b12_record("mpi_at_end", b12_state["initialized"], b12_state["finalized"], b12_state["size"])

b12_finish()
