function user_inputs()
    inputs = Dict(
        #---------------------------------------------------------------------------
        # User define your inputs below: the order doesn't matter
        #---------------------------------------------------------------------------
        :tinit                => 0.0,
        :tend                 => 20.0,
        :ode_solver           => SSPRK33(),
        :Δt                   => 0.025,
        :ndiagnostics_outputs => 10,
        :diagnostics_at_times => collect(0.0:0.5:20.0),
        :lsource              => false,
        #---------------------------------------------------------------------------
        #Integration and quadrature properties
        #---------------------------------------------------------------------------
        :interpolation_nodes =>"lgl",
        :nop                 => 4,      # Polynomial order
        :lexact_integration  => false,  # collocated LGL
        :AD                  => DiscGal(),
        :numerical_flux      => upwind_flux(),
        #---------------------------------------------------------------------------
        # Physical parameters/constants:
        #---------------------------------------------------------------------------
        :lvisc                => false,
        # NOTE: :lkep must stay unset/false under DiscGal.
        :ivisc_equations      => [1],
        :μ                    => [0.0],
        #---------------------------------------------------------------------------
        # Mesh paramters and files:
        #---------------------------------------------------------------------------
        :lread_gmsh          => true,
        :gmsh_filename       => get(ENV, "BRIDGE_MESH", "./meshes/gmsh_grids/gate2d_4x4_periodic_native.msh"),
        #---------------------------------------------------------------------------
        # The bridge's own case (bridge roadmap B2.4): scalar advection on the
        # 4x4 gate family, driven through JexpressoGlue and never by run_case.
        # BRIDGE_MESH names the mesh: the natively periodic 4x4 by default, the
        # walled 4x4 or the natively periodic channel otherwise. There is no
        # preadapt, so the mesh sem_setup builds is the base mesh, every element
        # at level 0. :lamr is on because the glue repeats the in-solve adaptive
        # loop; the adapt flags are the caller's, and the hooks in initialize.jl
        # flag nothing. :amr_freq is the deck's starting value: a reset through
        # the glue writes its own. :amr_max_level is 3, the level the scripted
        # harness is written for (bridge roadmap section 8.4).
        #---------------------------------------------------------------------------
        :lpreadapt           => false,
        :lamr                => true,
        :amr_freq            => 20,
        :amr_max_level       => 3,
        :amr_start_time      => 0.0,
        #---------------------------------------------------------------------------
        # Plotting parameters
        #---------------------------------------------------------------------------
        :outformat           => "vtk",
        :output_dir          => "./output/",
        :loutput_pert        => true,
        #---------------------------------------------------------------------------
    ) #Dict
    #---------------------------------------------------------------------------
    # END User define your inputs below: the order doesn't matter
    #---------------------------------------------------------------------------

    return inputs

end
