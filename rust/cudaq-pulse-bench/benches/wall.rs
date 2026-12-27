// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cudaq_pulse_bench::{
    Case, CompilationCase, ControllerExportCase, DefinitionRebindCase, LoadCase, Prepared,
    PreparedAmplitudeRebind, PreparedBackendTree, PreparedCompilation, PreparedControllerExport,
    PreparedCouplingProjection, PreparedDefinitionKernels, PreparedDefinitionRebind,
    PreparedHostSubmit, PreparedLoad, PreparedSimulation, PreparedSpecialization, ProjectionCase,
    SpecializationCase,
};
use divan::{Bencher, counter::ItemsCount};

fn main() {
    divan::main();
}

#[divan::bench(args = [Case::BindCached, Case::BindNewValue, Case::SpecializeWait], sample_size = 1)]
fn lower(bencher: Bencher, case: Case) {
    bencher
        .counter(ItemsCount::new(case.repetitions()))
        .with_inputs(|| Prepared::new(case))
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(
    args = [
        ControllerExportCase::Flat,
        ControllerExportCase::FlatSampled,
        ControllerExportCase::Detuned,
        ControllerExportCase::Emulator,
        ControllerExportCase::Structured,
        ControllerExportCase::Sampled,
    ],
    sample_size = 1
)]
fn controller_export(bencher: Bencher, case: ControllerExportCase) {
    bencher
        .counter(ItemsCount::new(case.repetitions()))
        .with_inputs(|| PreparedControllerExport::new(case))
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(sample_size = 1)]
fn walk_tree_tone_changes(bencher: Bencher) {
    bencher
        .counter(ItemsCount::new(PreparedBackendTree::REPETITIONS))
        .with_inputs(PreparedBackendTree::prepare)
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(args = [ProjectionCase::Flat, ProjectionCase::Rolled], sample_size = 1)]
fn without_coupling_lines(bencher: Bencher, case: ProjectionCase) {
    bencher
        .counter(ItemsCount::new(ProjectionCase::REPETITIONS))
        .with_inputs(|| PreparedCouplingProjection::prepare(case))
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(args = [SpecializationCase::Amplitude, SpecializationCase::LengthAndAmplitude], sample_size = 1)]
fn specialize(bencher: Bencher, case: SpecializationCase) {
    bencher
        .counter(ItemsCount::new(case.repetitions()))
        .with_inputs(|| PreparedSpecialization::new(case))
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(
    args = [
        CompilationCase::Bell,
        CompilationCase::CnotCr,
        CompilationCase::Qaoa4,
        CompilationCase::Syndrome,
        CompilationCase::DdCpmg8,
        CompilationCase::VqeHea,
        CompilationCase::ToneList,
        CompilationCase::DriftingNest,
        CompilationCase::SurfaceD5,
        CompilationCase::CallsSmall,
        CompilationCase::CallsLarge,
        CompilationCase::ArmFirstFetches,
        CompilationCase::ConstantToneChains,
        CompilationCase::KeptRequests,
    ],
    sample_size = 1
)]
fn compile(bencher: Bencher, case: CompilationCase) {
    bencher
        .counter(ItemsCount::new(case.repetitions()))
        .with_inputs(|| PreparedCompilation::new(case))
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(
    args = [LoadCase::Bytecode, LoadCase::CallsAsap, LoadCase::CallsRcp, LoadCase::CallsDelayed, LoadCase::KeptLoop],
    sample_size = 1
)]
fn load(bencher: Bencher, case: LoadCase) {
    bencher
        .counter(ItemsCount::new(PreparedLoad::REPETITIONS))
        .with_inputs(|| PreparedLoad::prepare(case))
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(sample_size = 1)]
fn rebind_amplitude(bencher: Bencher) {
    bencher
        .counter(ItemsCount::new(PreparedAmplitudeRebind::REPETITIONS))
        .with_inputs(PreparedAmplitudeRebind::prepare)
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(args = [DefinitionRebindCase::SameTiming, DefinitionRebindCase::NewLength], sample_size = 1)]
fn rebind_definitions(bencher: Bencher, case: DefinitionRebindCase) {
    bencher
        .counter(ItemsCount::new(case.repetitions()))
        .with_inputs(|| PreparedDefinitionRebind::prepare(case))
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(sample_size = 1)]
fn submit(bencher: Bencher) {
    bencher
        .counter(ItemsCount::new(PreparedHostSubmit::REPETITIONS))
        .with_inputs(PreparedHostSubmit::prepare)
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(sample_size = 1)]
fn replace_definition_kernels(bencher: Bencher) {
    bencher
        .counter(ItemsCount::new(PreparedDefinitionKernels::REPETITIONS))
        .with_inputs(PreparedDefinitionKernels::prepare)
        .bench_local_refs(|prepared| prepared.run());
}

#[divan::bench(sample_size = 1)]
fn simulate_setup(bencher: Bencher) {
    bencher
        .counter(ItemsCount::new(PreparedSimulation::REPETITIONS))
        .with_inputs(PreparedSimulation::prepare)
        .bench_local_refs(|prepared| prepared.run());
}
