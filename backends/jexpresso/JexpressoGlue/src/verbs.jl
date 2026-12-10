# The contract's verbs on the Julia side, as far as the bridge has built
# them: a reset onto the base mesh (bridge roadmap B2.4; the solver contract
# v2, sections 5.3 and 6.2). `apply_marks` joins it at B3.1.
#
# A verb is what raises the contract's `mesh_epoch`. The loop's own functions
# (`start_run`, `advance!`, `adapt!`, `replay!`) never do, so a run driven
# through them alone, the replay regression's among them, reads epoch 0, and
# adapts made inside a verb are not counted one by one.
#
# This file names no solver internal: every reach is a function of
# internals.jl.

"The contract's `mesh_epoch`: one count for the process, never rewound."
const MESH_EPOCH = Ref(0)

"The contract's `mesh_epoch` now: how many verbs have given this process a new mesh."
mesh_epoch() = MESH_EPOCH[]

"""
    check_base_mesh(levels)

Throw unless every element is at level 0. `levels` is the mesh's levels as
`mesh_levels` returns them. It reads nothing else, so it can be handed a
vector made by hand.
"""
function check_base_mesh(levels)
    above = count(>(0), levels)
    above == 0 ||
        error("$above of the mesh's $(length(levels)) elements are above level 0 after the build; reset_run starts an episode on the base mesh, so the deck must not preadapt.")
    return nothing
end

"""
    reset_run(case; amr_freq)

Begin an episode on the loaded case's base mesh and return its
`RunningCase`: `amr_freq` is written to the inputs, the mesh is built again
by `build_mesh`, and `start_run` takes it to the start of its first segment,
replacing the run the process was on. `mesh_epoch` rises by one.

The remesh interval of the episode is `amr_freq` base steps: `build_tspan`
and `adapt!` read the key when they are called.

Refused: a case this process did not load; an `amr_freq` below 1; a built
mesh with an element above level 0; and what `build_mesh` and `start_run`
refuse. When the build or the start throws, the inputs' `amr_freq` is put
back, `mesh_epoch` does not move and the run the process was on stays the
current one.
"""
function reset_run(case::LoadedCase; amr_freq::Integer)
    case === LOADED[] || error("reset_run takes the case this process loaded.")
    amr_freq >= 1 || error("amr_freq is $amr_freq; a remesh interval is at least one base step.")
    inputs = case.inputs
    previous = inputs[:amr_freq]
    inputs[:amr_freq] = Int(amr_freq)
    run = try
        built = build_mesh(case)
        check_base_mesh(mesh_levels(built.sem.mesh))
        start_run(built; again=true)
    catch
        inputs[:amr_freq] = previous
        rethrow()
    end
    MESH_EPOCH[] += 1
    return run
end