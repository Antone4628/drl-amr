# Project Tree

Generated: 2026-12-30 08:00:46
Project: drl-amr
Included: .py
Data dirs: collapsed

```
drl-amr/
├── agent/
│   ├── __init__.py
│   ├── core.py
│   ├── masking.py
│   ├── normalization.py
│   ├── observation.py
│   ├── queue.py
│   ├── reward.py
│   ├── round_cache.py
│   ├── round_commit.py
│   ├── round_mask.py
│   ├── round_observation.py
│   ├── round_queue.py
│   ├── round_reward.py
│   ├── round_spec.py
│   └── round_state.py
├── analysis/
│   ├── __init__.py
│   ├── deployment_viz.py
│   └── round_sanity.py
├── backends/
│   ├── jexpresso/
│   │   ├── JexpressoGlue/
│   │   │   └── src/
│   │   ├── __init__.py
│   │   ├── backend.py
│   │   └── session.py
│   ├── mock_quad/
│   │   ├── __init__.py
│   │   ├── backend.py
│   │   ├── fields.py
│   │   ├── quadtree.py
│   │   └── realize.py
│   ├── python_1d/
│   │   ├── amr/
│   │   │   ├── __init__.py
│   │   │   ├── adapt.py
│   │   │   ├── forest.py
│   │   │   ├── mesh_utils.py
│   │   │   └── projection.py
│   │   ├── dg/
│   │   │   ├── __init__.py
│   │   │   ├── basis.py
│   │   │   └── matrices.py
│   │   ├── grid/
│   │   │   ├── __init__.py
│   │   │   └── mesh.py
│   │   ├── solvers/
│   │   │   ├── __init__.py
│   │   │   ├── dg_advection_solver_multiround.py
│   │   │   ├── error_indicators.py
│   │   │   └── utils.py
│   │   ├── __init__.py
│   │   ├── backend.py
│   │   └── contract_impl.py
│   └── __init__.py
├── configs/
├── contract/
│   ├── __init__.py
│   ├── _arrays.py
│   ├── backend.py
│   ├── checks.py
│   ├── element_state.py
│   ├── reports.py
│   ├── solver_contract.py
│   ├── solver_snapshot.py
│   └── state.py
├── deployment/
│   ├── __init__.py
│   ├── build.py
│   ├── evaluator.py
│   ├── metrics.py
│   └── runner.py
├── drivers/
│   ├── __init__.py
│   ├── multiround_driver.py
│   └── round_driver.py
├── drl_amr.egg-info/
├── envs/
│   ├── __init__.py
│   ├── multiround_env.py
│   └── round_env.py
├── results/ [8 dirs, 0 files]
├── runs/
├── tests/
│   ├── agent/
│   │   ├── test_core.py
│   │   ├── test_masking.py
│   │   ├── test_normalization.py
│   │   ├── test_observation.py
│   │   ├── test_queue.py
│   │   ├── test_reward.py
│   │   ├── test_round_cache.py
│   │   ├── test_round_commit.py
│   │   ├── test_round_dict.py
│   │   ├── test_round_mask.py
│   │   ├── test_round_nvar3.py
│   │   ├── test_round_observation.py
│   │   ├── test_round_queue.py
│   │   ├── test_round_reward.py
│   │   └── test_round_spec.py
│   ├── analysis/
│   │   ├── test_deployment_viz.py
│   │   └── test_round_sanity.py
│   ├── contract/
│   │   ├── test_contract_backend.py
│   │   ├── test_contract_reports.py
│   │   ├── test_contract_state.py
│   │   └── test_contract_topology.py
│   ├── deployment/
│   │   ├── test_evaluator.py
│   │   └── test_runner.py
│   ├── dg_2d/
│   │   ├── test_amr_overlay_2d.py
│   │   ├── test_analytic_operator_2d.py
│   │   ├── test_bracket_2d.py
│   │   ├── test_gate_2d_mortar.py
│   │   ├── test_gate_2d_permute_compare.py
│   │   └── test_wrap_identity_check.py
│   ├── drivers/
│   │   ├── test_driver.py
│   │   └── test_round_driver.py
│   ├── envs/
│   │   ├── test_env.py
│   │   └── test_round_env.py
│   ├── fixtures/
│   ├── integration/
│   │   └── test_multiround_smoke.py
│   ├── jexpresso/
│   │   ├── test_jexpresso_accumulate.py
│   │   ├── test_jexpresso_advance.py
│   │   ├── test_jexpresso_backend.py
│   │   ├── test_jexpresso_dry_run.py
│   │   ├── test_jexpresso_error.py
│   │   ├── test_jexpresso_failure.py
│   │   ├── test_jexpresso_ic.py
│   │   ├── test_jexpresso_interval.py
│   │   ├── test_jexpresso_level.py
│   │   ├── test_jexpresso_marks.py
│   │   ├── test_jexpresso_output.py
│   │   ├── test_jexpresso_report.py
│   │   └── test_jexpresso_snapshot.py
│   ├── mock_quad/
│   │   ├── test_mock_backend_adapt.py
│   │   ├── test_mock_backend_interval.py
│   │   ├── test_mock_backend_state.py
│   │   ├── test_mock_fields.py
│   │   ├── test_mock_quadtree.py
│   │   ├── test_mock_realize.py
│   │   └── test_mock_topology_checks.py
│   ├── notes/
│   │   └── test_split_records.py
│   ├── python_1d/
│   │   ├── amr/
│   │   │   ├── test_adapt.py
│   │   │   ├── test_amr_primitives.py
│   │   │   ├── test_forest.py
│   │   │   ├── test_projection_exactness.py
│   │   │   └── test_zz_projection_sanity.py
│   │   ├── dg/
│   │   │   ├── test_convergence.py
│   │   │   ├── test_matrices.py
│   │   │   └── test_operator.py
│   │   ├── solvers/
│   │   │   ├── test_dg_advection_solver_multiround.py
│   │   │   ├── test_error_indicators_plumbing.py
│   │   │   └── test_zz_indicator_sanity.py
│   │   ├── test_contract_impl.py
│   │   ├── test_python1d_backend_lockstep.py
│   │   └── test_python1d_backend_state.py
│   ├── tools/
│   │   ├── test_replay_regression.py
│   │   └── test_scripted_harness.py
│   ├── training/
│   │   ├── test_diagnostics.py
│   │   ├── test_round_policy.py
│   │   ├── test_train_config.py
│   │   └── test_train_round.py
│   ├── __init__.py
│   └── conftest.py
├── tools/
│   ├── jexpresso/
│   │   ├── bridge_b0/
│   │   │   ├── b01_ladder.py
│   │   │   ├── b02_overhead.py
│   │   │   ├── b03_child.py
│   │   │   ├── b03_host.py
│   │   │   ├── b03_worker.py
│   │   │   ├── b04_mem.py
│   │   │   ├── b04_vecenv.py
│   │   │   ├── b04_worker.py
│   │   │   ├── b05_gc.py
│   │   │   ├── b06_model.py
│   │   │   ├── b06_table.py
│   │   │   └── manifest_overlap.py
│   │   ├── bridge_b1/
│   │   │   ├── standin/
│   │   │   ├── b11_control.py
│   │   │   ├── b11_glue.py
│   │   │   ├── b11_internals.py
│   │   │   ├── b12_case.py
│   │   │   ├── b12_internals.py
│   │   │   └── b13_loop.py
│   │   ├── bridge_b2/
│   │   │   ├── b21_crossing.py
│   │   │   ├── b21_state.py
│   │   │   ├── b22_crossing.py
│   │   │   ├── b22_geometry.py
│   │   │   ├── b22_neighbors.py
│   │   │   ├── b23_family.py
│   │   │   ├── b23_geometry.py
│   │   │   └── b24_adapter.py
│   │   ├── bridge_b3/
│   │   │   ├── b31_adapter.py
│   │   │   ├── b31_crossing.py
│   │   │   ├── b32_adapter.py
│   │   │   ├── b32_crossing.py
│   │   │   ├── b33_controls.py
│   │   │   ├── b33_harness.py
│   │   │   ├── b34_controls.py
│   │   │   └── b34_rounds.py
│   │   ├── bridge_b4/
│   │   │   ├── b41_adapter.py
│   │   │   ├── b42_controls.py
│   │   │   ├── b42_cost.py
│   │   │   └── b42_harness.py
│   │   ├── bridge_b5/
│   │   │   ├── b51_adapter.py
│   │   │   ├── b51_controls.py
│   │   │   ├── b52_adapter.py
│   │   │   ├── b52_controls.py
│   │   │   └── b53_controls.py
│   │   ├── bridge_b6/
│   │   │   ├── b61_adapter.py
│   │   │   ├── b61_controls.py
│   │   │   ├── b62_adapter.py
│   │   │   ├── b62_controls.py
│   │   │   ├── b63_adapter.py
│   │   │   ├── b63_controls.py
│   │   │   ├── b64_adapter.py
│   │   │   ├── b64_controls.py
│   │   │   ├── b65_adapter.py
│   │   │   └── b65_controls.py
│   │   ├── bridge_b7/
│   │   │   ├── b71_adapter.py
│   │   │   ├── b71_controls.py
│   │   │   ├── b72_adapter.py
│   │   │   ├── b72_controls.py
│   │   │   ├── b73_adapter.py
│   │   │   ├── b73_cost.py
│   │   │   └── b74_controls.py
│   │   ├── bridge_b8/
│   │   │   ├── b81_adapter.py
│   │   │   ├── b81_controls.py
│   │   │   ├── b82_adapter.py
│   │   │   └── b82_patch_pins.py
│   │   ├── bridge_b9/
│   │   │   ├── b91_harness.py
│   │   │   ├── b92_deploy.py
│   │   │   └── b93_throughput.py
│   │   ├── cases/
│   │   │   ├── advection2d_dg_amr/
│   │   │   ├── advection2d_dg_amr_native/
│   │   │   ├── advection2d_dg_bridge/
│   │   │   ├── advection2d_dg_conv/
│   │   │   ├── advection2d_dg_gate/
│   │   │   ├── advection2d_dg_gate_native/
│   │   │   ├── advection2d_dg_insolve/
│   │   │   ├── advection2d_dg_insolve_l2/
│   │   │   ├── advection2d_dg_insolve_l2_native/
│   │   │   ├── advection2d_dg_insolve_l2_native_16x16/
│   │   │   ├── advection2d_dg_insolve_l2_native_32x32/
│   │   │   ├── advection2d_dg_insolve_native/
│   │   │   ├── advection2d_dg_insolve_walled/
│   │   │   └── advection2d_dg_walled/
│   │   ├── dg_md/
│   │   ├── juliacall_env/
│   │   ├── meshes/
│   │   │   └── generated/
│   │   ├── replay/
│   │   │   ├── replay_glue.py
│   │   │   └── replay_regression.py
│   │   ├── retrofit/
│   │   ├── swe_dg/
│   │   ├── bridge_regression.py
│   │   └── wrap_identity_check.py
│   ├── notes/
│   │   ├── split_records.py
│   │   ├── system_map_view1.py
│   │   ├── system_map_view2.py
│   │   └── system_map_view3.py
│   ├── __init__.py
│   ├── amr_overlay_2d.py
│   ├── analytic_operator_2d.py
│   ├── analytic_operator_2d_mortar.py
│   ├── balance_test.py
│   ├── bracket_2d.py
│   ├── convergence_study.py
│   ├── dump_dg_operator.py
│   ├── gate_2d_compare.py
│   ├── gate_2d_mortar.py
│   ├── gate_2d_permute_compare.py
│   ├── plot_dg_1d.py
│   ├── projection_exactness.py
│   ├── run_manifest.py
│   ├── scripted_harness.py
│   ├── tree_gen.py
│   └── visual_eval.py
├── training/
│   ├── __init__.py
│   ├── diagnostics.py
│   ├── round_policy.py
│   ├── train_multiround.py
│   └── train_round.py
└── verification/
    └── dg_1d/
```

---
*Generated by tools/tree_gen.py*