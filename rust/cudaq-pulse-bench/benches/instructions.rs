// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use cudaq_pulse_bench::{
    Case, CompilationCase, ControllerExportCase, DefinitionRebindCase, LoadCase, Prepared,
    PreparedAmplitudeRebind, PreparedBackendTree, PreparedCompilation, PreparedControllerExport,
    PreparedCouplingProjection, PreparedDefinitionKernels, PreparedDefinitionRebind,
    PreparedHostSubmit, PreparedLoad, PreparedSimulation, PreparedSpecialization, ProjectionCase,
    SpecializationCase,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use iai_callgrind::{LibraryBenchmarkConfig, library_benchmark, library_benchmark_group, main};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = Prepared::new)]
#[bench::bind_cached(args = (Case::BindCached,))]
#[bench::bind_new_value(args = (Case::BindNewValue,))]
#[bench::specialize_wait(args = (Case::SpecializeWait,))]
fn lower(prepared: Prepared) -> Prepared {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = lowering; benchmarks = lower);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedControllerExport::new)]
#[bench::export_to_controller(args = (ControllerExportCase::Flat,))]
#[bench::export_to_controller_sampled(args = (ControllerExportCase::FlatSampled,))]
#[bench::export_to_controller_detuned(args = (ControllerExportCase::Detuned,))]
#[bench::export_to_emulator(args = (ControllerExportCase::Emulator,))]
#[bench::export_to_controller_v2(args = (ControllerExportCase::Structured,))]
#[bench::export_to_controller_v2_sampled(args = (ControllerExportCase::Sampled,))]
fn controller_export(prepared: PreparedControllerExport) -> PreparedControllerExport {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = controller; benchmarks = controller_export);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedBackendTree::prepare)]
#[bench::walk_tree_tone_changes(args = ())]
fn walk(prepared: PreparedBackendTree) -> PreparedBackendTree {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedCouplingProjection::prepare)]
#[bench::without_coupling_lines(args = (ProjectionCase::Flat,))]
#[bench::without_coupling_lines_rolled(args = (ProjectionCase::Rolled,))]
fn project(prepared: PreparedCouplingProjection) -> PreparedCouplingProjection {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = backend_tree; benchmarks = walk, project);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedSpecialization::new)]
#[bench::specialize_amplitude(args = (SpecializationCase::Amplitude,))]
#[bench::specialize_length_and_amplitude(args = (SpecializationCase::LengthAndAmplitude,))]
fn specialize(prepared: PreparedSpecialization) -> PreparedSpecialization {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = specialization; benchmarks = specialize);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedCompilation::new)]
#[bench::first_compile(args = (CompilationCase::FirstCompile,))]
#[bench::compile_bell(args = (CompilationCase::Bell,))]
#[bench::compile_cnot_cr(args = (CompilationCase::CnotCr,))]
#[bench::compile_qaoa4(args = (CompilationCase::Qaoa4,))]
#[bench::compile_syndrome(args = (CompilationCase::Syndrome,))]
#[bench::compile_dd_cpmg8(args = (CompilationCase::DdCpmg8,))]
#[bench::compile_vqe_hea(args = (CompilationCase::VqeHea,))]
#[bench::compile_tone_list(args = (CompilationCase::ToneList,))]
#[bench::compile_drifting_nest(args = (CompilationCase::DriftingNest,))]
#[bench::compile_surface_d5(args = (CompilationCase::SurfaceD5,))]
#[bench::compile_calls_small(args = (CompilationCase::CallsSmall,))]
#[bench::compile_calls_large(args = (CompilationCase::CallsLarge,))]
#[bench::compile_arm_first_fetches(args = (CompilationCase::ArmFirstFetches,))]
#[bench::compile_constant_tone_chains(args = (CompilationCase::ConstantToneChains,))]
#[bench::compile_kept_requests(args = (CompilationCase::KeptRequests,))]
#[bench::compile_kept_retunes(args = (CompilationCase::KeptRetunes,))]
#[bench::compile_kept_retune_chain(args = (CompilationCase::KeptRetuneChain,))]
#[bench::compile_kept_phases_then_retune(args = (CompilationCase::KeptPhasesThenRetune,))]
#[bench::compile_kept_retune_loops(args = (CompilationCase::KeptRetuneLoops,))]
#[bench::compile_kept_phase_loops(args = (CompilationCase::KeptPhaseLoops,))]
fn compile(prepared: PreparedCompilation) -> PreparedCompilation {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = compilation; benchmarks = compile);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedLoad::prepare)]
#[bench::load_bytecode(args = (LoadCase::Bytecode,))]
#[bench::load_calls_asap(args = (LoadCase::CallsAsap,))]
#[bench::load_calls_rcp(args = (LoadCase::CallsRcp,))]
#[bench::load_calls_delayed(args = (LoadCase::CallsDelayed,))]
#[bench::load_kept_loop(args = (LoadCase::KeptLoop,))]
fn load(prepared: PreparedLoad) -> PreparedLoad {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedAmplitudeRebind::prepare)]
#[bench::rebind_amplitude(args = ())]
fn rebind(prepared: PreparedAmplitudeRebind) -> PreparedAmplitudeRebind {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedDefinitionRebind::prepare)]
#[bench::rebind_definitions_same_timing(args = (DefinitionRebindCase::SameTiming,))]
#[bench::rebind_definitions_length(args = (DefinitionRebindCase::NewLength,))]
fn rebind_definitions(prepared: PreparedDefinitionRebind) -> PreparedDefinitionRebind {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = loading; benchmarks = load, rebind, rebind_definitions);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedSimulation::prepare)]
#[bench::simulate_setup(args = ())]
fn simulate(prepared: PreparedSimulation) -> PreparedSimulation {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = simulation; benchmarks = simulate);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedHostSubmit::prepare)]
#[bench::submit(args = ())]
fn submit_host(prepared: PreparedHostSubmit) -> PreparedHostSubmit {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = host; benchmarks = submit_host);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark(setup = PreparedDefinitionKernels::prepare)]
#[bench::replace_definition_kernels(args = ())]
fn replace_definitions(prepared: PreparedDefinitionKernels) -> PreparedDefinitionKernels {
    prepared.run();
    prepared
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = calibrations; benchmarks = replace_definitions);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[library_benchmark]
#[bench::first_idle_replacement(args = ())]
fn replace_idle() -> Vec<u8> {
    cudaq_pulse_bench::first_idle_replacement()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
library_benchmark_group!(name = idle; benchmarks = replace_idle);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
main!(
    config = LibraryBenchmarkConfig::default().pass_through_env("LD_LIBRARY_PATH");
    library_benchmark_groups = lowering, controller, backend_tree, specialization, compilation, loading, simulation, host, calibrations, idle
);

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("Instruction counting uses the Linux x86-64 performance runner.");
}
