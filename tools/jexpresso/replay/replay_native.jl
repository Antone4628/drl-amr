# The replay regression, the native leg: one `run_case` of the in-solve
# adaptive case, and where it wrote. No glue is loaded.
#
# `replay_regression.py` runs this file in plain Julia with Jexpresso's project
# active, from a working directory of its own that holds `meshes`:
#
#     julia --startup-file=no --project=<Jexpresso> replay_native.jl AdvDiff advection2d_dg_insolve_native
#
# It prints tab-separated `record` lines among the solver's own output and ends
# with `native_done`. The driver finds the output directory under the working
# directory and compares it, file by file, with the glue's.
#
# No name is looked up against Jexpresso's module before the run: a look-up of
# `rank` there binds it to LinearAlgebra's function and stops `run_case` at
# `src/run.jl` line 86.

import Jexpresso

emit(kind, fields...) = (println(join((kind, fields...), '\t')); flush(stdout))

function main(args)
    length(args) == 2 || error("usage: replay_native.jl <equations> <case>")
    equations, case = args
    emit("record", "leg", "native", equations, case)
    emit("record", "julia", string(VERSION))
    emit("record", "cwd", pwd())
    emit("record", "active_project", string(Base.active_project()))
    emit("record", "jexpresso_root", string(pkgdir(Jexpresso)))
    for variable in ("INSOLVE_TEND", "INSOLVE_DT_OUT", "OPENBLAS_NUM_THREADS", "JEXPRESSO_COUPLED")
        emit("record", "env", variable, get(ENV, variable, "(unset)"))
    end

    started = time()
    Jexpresso.run_case(equations, case)
    emit("record", "run_case_seconds", string(round(time() - started; digits=2)))

    # After the run the module owns `OUTPUT_DIR`: `src/run.jl` assigned it.
    output_dir = Core.eval(Jexpresso, :OUTPUT_DIR)
    emit("record", "output_dir", string(output_dir))
    frames = count(n -> startswith(n, "iter_") && isdir(joinpath(output_dir, n)), readdir(output_dir))
    emit("record", "frames", string(frames))
    emit("native_done")
    return nothing
end

main(ARGS)
