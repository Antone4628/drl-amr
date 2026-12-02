# Bridge B1.1, the route control: a stand-in for the glue package.
#
# It is found through a package-directory entry on the load path while
# Jexpresso's own project is the active project, and it has no manifest. It
# does the four things the glue will do at load: `using Jexpresso`, set one
# BLAS thread in `__init__`, find Jexpresso's directory, and hash source there.
# Nothing here is the glue; it exists to be loaded and to report.
module B11StandIn

using Jexpresso
using LinearAlgebra
import Pkg

const BLAS_AT_INIT = Ref(-1)
const BLAS_AFTER_INIT = Ref(-1)

function __init__()
    BLAS_AT_INIT[] = LinearAlgebra.BLAS.get_num_threads()
    LinearAlgebra.BLAS.set_num_threads(1)
    BLAS_AFTER_INIT[] = LinearAlgebra.BLAS.get_num_threads()
    return nothing
end

# MPI is a dependency of Jexpresso and is not in this package's [deps]: the
# load is expected to be refused, which is the rule the glue's project file
# has to live with.
function undeclared_dependency()
    try
        Base.require(B11StandIn, :MPI)
        return "loaded"
    catch err
        return "refused: " * String(first(split(sprint(showerror, err), '\n')))
    end
end

function timed_hash(f, path)
    t = @elapsed h = f(path)
    return bytes2hex(h), round(t * 1000; digits=2)
end

function report()
    io = IOBuffer()
    line(k, v...) = println(io, join(("standin", k, v...), '\t'))
    root = pkgdir(Jexpresso)
    p4 = Jexpresso.GridapP4est
    line("pkgdir", pkgdir(B11StandIn))
    line("jexpresso_dir", root)
    line("jexpresso_version", pkgversion(Jexpresso))
    line("gridapp4est_version", pkgversion(p4))
    line("gridapp4est_dir", pkgdir(p4))
    line("blas_at_init", BLAS_AT_INIT[])
    line("blas_after_init", BLAS_AFTER_INIT[])
    line("undeclared_dependency", undeclared_dependency())
    for rep in 1:2
        h, ms = timed_hash(Pkg.GitTools.tree_hash, joinpath(root, "src"))
        line("tree_src", rep, h, ms)
    end
    for rel in ("problems/drivers.jl", "problems/AbstractEquations.jl")
        h, ms = timed_hash(Pkg.GitTools.blob_hash, joinpath(root, rel))
        line("blob", rel, h, ms)
    end
    return String(take!(io))
end

end
