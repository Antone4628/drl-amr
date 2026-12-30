
# Appended by the R3.2 probe block: the case's own initialize is renamed
# r32_case_initialize above, and this method runs the table checks first.
Base.include(@__MODULE__, joinpath(homedir(), "projects", "drl-amr", "tools", "jexpresso", "retrofit", "r32_probe.jl"))

function initialize(SD::NSD_2D, PT, mesh::St_mesh, inputs, OUTPUT_DIR::String, TFloat)
    r32_probe(mesh)
    return r32_case_initialize(SD, PT, mesh, inputs, OUTPUT_DIR, TFloat)
end
