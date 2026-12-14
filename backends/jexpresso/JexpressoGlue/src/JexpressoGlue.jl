"""
    JexpressoGlue

The Julia side of the bridge between the DRL-AMR agent core and the solver:
the contract's nouns and verbs made real on its 2D DG-AMR (the solver contract
v2, section 8). It changes no solver source. What it reaches inside the solver
is in `internals.jl`, and what it was verified against is in `verified.jl`.
"""
module JexpressoGlue

import Jexpresso
using LinearAlgebra
import Pkg

include("internals.jl")
include("verified.jl")
include("case.jl")
include("loop.jl")
include("state.jl")
include("report.jl")
include("error.jl")
include("verbs.jl")

function __init__()
    # One BLAS thread per process: at the default a worker used about four
    # cores for no gain, and eight workers contended (bridge B0.4).
    LinearAlgebra.BLAS.set_num_threads(1)
    # Refuse to load against source the glue was not verified on.
    verify_source(jexpresso_root())
    return nothing
end

end