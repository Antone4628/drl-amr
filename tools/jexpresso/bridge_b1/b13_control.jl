# Bridge B1.3, the native control: one `run_case` of an in-solve adaptive case,
# and what it leaves behind. No glue is loaded.
#
# Run in plain Julia with Jexpresso's project active, from a working directory
# of its own that holds `meshes`:
#
#     julia --startup-file=no --project=<Jexpresso> b13_control.jl AdvDiff advection2d_dg_insolve_native
#
# It prints tab-separated lines among the solver's own output:
#
#     record  <name> <value>     observed, not declared
#     gained  <name>             a name Jexpresso's module holds after the run and not before
#     lost    <name>             the reverse (none is expected)
#     input   <key> <type> <value>   the inputs as the run left them
#     file    <name> <kind>      one entry of the output directory
#
# The glue's process (b13_loop.jl) prints the same lines, so the two files are
# compared by `diff` of their `gained` and `input` lines.
#
# No name is ever looked up against Jexpresso's module before the run: the
# module's names are read through `names`, which binds nothing. A look-up of
# `rank` there (`Jexpresso.rank`, `isdefined(Jexpresso, :rank)`) binds it to
# LinearAlgebra's function and stops `run_case` at `src/run.jl` line 86.

import Jexpresso

emit(kind, fields...) = (println(join((kind, fields...), '\t')); flush(stdout))

"The names Jexpresso's module holds, less the compiler's generated ones."
visible_names() = Set(n for n in names(Jexpresso; all=true) if !startswith(string(n), "#"))

function main(args)
    length(args) == 2 || error("usage: b13_control.jl <equations> <case>")
    equations, case = args
    emit("control", "b13_native", equations, case)
    emit("record", "julia", string(VERSION))
    emit("record", "cwd", pwd())
    emit("record", "active_project", string(Base.active_project()))
    emit("record", "jexpresso_root", string(pkgdir(Jexpresso)))
    for variable in ("INSOLVE_TEND", "INSOLVE_DT_OUT", "OPENBLAS_NUM_THREADS",
                     "JEXPRESSO_COUPLED", "JEXPRESSO_PRECOMPILE_WARMUP")
        emit("record", variable, get(ENV, variable, "(unset)"))
    end

    before = visible_names()
    emit("record", "names_before", string(length(before)))

    started = time()
    Jexpresso.run_case(equations, case)
    emit("record", "run_case_seconds", string(round(time() - started; digits=2)))

    after = visible_names()
    emit("record", "names_after", string(length(after)))
    for name in sort!([string(n) for n in setdiff(after, before)])
        emit("gained", name)
    end
    for name in sort!([string(n) for n in setdiff(before, after)])
        emit("lost", name)
    end

    # After the run the module owns `inputs` and `OUTPUT_DIR`: `src/run.jl`
    # assigned them. Read in the newest world, by evaluation in the module.
    inputs = Core.eval(Jexpresso, :inputs)
    emit("record", "inputs_type", string(typeof(inputs)))
    emit("record", "inputs_count", string(length(inputs)))
    for key in sort!(collect(keys(inputs)); by=string)
        emit("input", repr(key), string(typeof(inputs[key])), repr(inputs[key]))
    end

    output_dir = Core.eval(Jexpresso, :OUTPUT_DIR)
    emit("record", "output_dir", string(output_dir))
    for name in sort!(readdir(output_dir))
        path = joinpath(output_dir, name)
        emit("file", name, isdir(path) ? "directory" : string(filesize(path)))
    end
    emit("record", "frames", string(count(n -> startswith(n, "iter_") && isdir(joinpath(output_dir, n)), readdir(output_dir))))
    for name in sort!(readdir(pwd()))
        emit("record", "cwd_entry", name)
    end

    emit("control_done", "b13_native")
    return nothing
end

main(ARGS)
