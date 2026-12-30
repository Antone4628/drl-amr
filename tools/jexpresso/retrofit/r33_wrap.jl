
# Appended by the R3.3 probe block: the case's own initialize is renamed
# r33_case_initialize above, and this method runs the mortar-row checks first.
Base.include(@__MODULE__, joinpath(homedir(), "projects", "drl-amr", "tools", "jexpresso", "retrofit", "r33_probe.jl"))

function initialize(SD::NSD_2D, PT, mesh::St_mesh, inputs, OUTPUT_DIR::String, TFloat)
    r33_probe(mesh)
    return r33_case_initialize(SD, PT, mesh, inputs, OUTPUT_DIR, TFloat)
end
