# Bridge B1.1, the route control: the sequence both hosts run.
#
# Plain Julia runs this file as its script; the Python control includes it
# into Main through juliacall. Either way Jexpresso's project is the active
# project and the stand-in package is found through the load path. Every line
# it prints is `control` or `standin`, tab-separated, so the two hosts' files
# can be compared by search.
using LinearAlgebra

b11_line(k, v...) = println(join(("control", k, v...), '\t'))
b11_loaded(name) = any(k -> k.name == name, keys(Base.loaded_modules))

b11_line("julia", VERSION)
b11_line("active_project", Base.active_project())
for p in Base.load_path()
    b11_line("load_path", p)
end
b11_line("blas_at_start", LinearAlgebra.BLAS.get_num_threads())
b11_line("openblas_env", get(ENV, "OPENBLAS_NUM_THREADS", "unset"))

b11_t = time()
using Jexpresso
b11_line("using_jexpresso_s", round(time() - b11_t; digits=2))
b11_line("pkg_loaded_before_standin", b11_loaded("Pkg"))
b11_line("sha_loaded_before_standin", b11_loaded("SHA"))
b11_line("mpi_initialized_before", Jexpresso.MPI.Initialized())
b11_line("blas_before_standin", LinearAlgebra.BLAS.get_num_threads())

b11_t = time()
using B11StandIn
b11_line("using_standin_s", round(time() - b11_t; digits=2))
print(B11StandIn.report())
b11_line("blas_after_standin", LinearAlgebra.BLAS.get_num_threads())
b11_line("mpi_initialized_after", Jexpresso.MPI.Initialized())
b11_line("jexpresso_is_one_module", B11StandIn.Jexpresso === Jexpresso)

for name in ("Jexpresso", "B11StandIn")
    id = Base.identify_package(name)
    files = id === nothing ? String[] : Base.find_all_in_cache_path(id)
    b11_line("cache_files", name, length(files))
    for f in sort(files)
        b11_line("cache_file", name, f)
    end
end

println("control_done")
flush(stdout)
