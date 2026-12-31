
# Appended by the R3.4 probe block: the case's own initialize is renamed
# r34_case_initialize above, and this method runs the mortar-row and
# periodic-pair checks first.
Base.include(@__MODULE__, joinpath(homedir(), "projects", "drl-amr", "tools", "jexpresso", "retrofit", "r34_probe.jl"))

function initialize(SD::NSD_2D, PT, mesh::St_mesh, inputs, OUTPUT_DIR::String, TFloat)
    r34_probe(mesh)
    return r34_case_initialize(SD, PT, mesh, inputs, OUTPUT_DIR, TFloat)
end
