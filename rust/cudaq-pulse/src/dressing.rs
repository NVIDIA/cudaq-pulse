// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The energy ladders and exchange dressing of the inline system models.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::{Index, IndexMut},
};

use crate::formatting::PythonFloat;

const PLAIN_JACOBI_LIMIT: usize = 32;
const HOPS: usize = 3;

/// Frequency of a qudit or readout, as stated in a system file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Frequency {
    /// An absolute frequency in hertz.
    Absolute(f64),
    /// An offset from the common system reference, in hertz.
    #[doc = include_str!("python_links/system/Frequency/Offset.md")]
    Offset(f64),
    /// A private carrier which the system does not state.
    OwnCarrier,
}

impl Frequency {
    /// The frequency value used by the compiler in its spectral tables.
    pub fn compiler_hz(self) -> f64 {
        match self {
            Self::Absolute(hz) | Self::Offset(hz) => hz,
            Self::OwnCarrier => 0.0,
        }
    }
}

impl fmt::Display for Frequency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Absolute(hz) => PythonFloat(hz).fmt(f),
            Self::Offset(hz) => write!(f, "Offset({})", PythonFloat(hz)),
            Self::OwnCarrier => f.write_str("None"),
        }
    }
}

/// The model assigned to a Rust quantum system.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelKind {
    /// A cat-state storage oscillator with a lossy buffer.
    Cat,
    /// A generic system with no model-specific coupling operator.
    Generic,
    /// Neutral atoms with configurable internal levels.
    NeutralAtom,
    /// Oscillators with a harmonic or anharmonic ladder and exchange coupling.
    Oscillator,
    /// Transmons with an anharmonic ladder and exchange coupling.
    Transmon,
}

impl ModelKind {
    /// The level count when the system does not specify one for this qudit.
    pub fn default_levels(self) -> usize {
        match self {
            Self::Generic | Self::NeutralAtom => 2,
            Self::Cat | Self::Oscillator | Self::Transmon => 3,
        }
    }

    pub(crate) fn uses_exchange(self) -> bool {
        matches!(self, Self::Cat | Self::Oscillator | Self::Transmon)
    }
}

/// Bare frequency and ladder data needed by the compiler.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BareQudit {
    pub frequency: Frequency,
    pub anharmonicity_hz: Option<f64>,
    pub levels: usize,
}

impl BareQudit {
    pub(crate) fn per_transition(self, model: ModelKind) -> bool {
        model == ModelKind::Transmon
            && self.levels > 2
            && self.frequency == Frequency::OwnCarrier
            && self.anharmonicity_hz.is_none()
    }

    fn energies(self, model: ModelKind, levels: usize) -> Result<Vec<f64>, SpectrumError> {
        let frequency = self.frequency.compiler_hz();
        if !model.uses_exchange() {
            return collect_energies(levels, |level| level as f64 * frequency);
        }
        if model == ModelKind::Transmon && levels > 2 && self.anharmonicity_hz.is_none() {
            if self.frequency == Frequency::OwnCarrier {
                return collect_energies(levels, |_| 0.0);
            }
            return Err(SpectrumError::MissingAnharmonicity);
        }
        let alpha = self.anharmonicity_hz.unwrap_or(0.0);
        collect_energies(levels, |level| {
            let product = (level as u128) * (level.saturating_sub(1) as u128);
            let quadratic = (product as f64) / 2.0;
            (level as f64) * frequency + quadratic * alpha
        })
    }
}

fn collect_energies(n: usize, energy: impl Fn(usize) -> f64) -> Result<Vec<f64>, SpectrumError> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| SpectrumError::Allocation)?;
    for index in 0..n {
        let value = energy(index);
        if !value.is_finite() {
            return Err(SpectrumError::NonFinite);
        }
        out.push(value);
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Exchange {
    pub qudits: [i64; 2],
    pub strength_hz: f64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SpectrumError {
    MissingAnharmonicity,
    MissingCarrier(i64),
    InvalidLadder,
    NonFinite,
    Allocation,
}

impl fmt::Display for SpectrumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingAnharmonicity => write!(
                f,
                "a transmon with three or more levels needs its anharmonicity"
            ),
            Self::MissingCarrier(carrier) => write!(f, "no carrier {carrier} in the system"),
            Self::InvalidLadder => write!(f, "invalid level or exchange coupling"),
            Self::NonFinite => write!(f, "the energy ladder or coupling is not finite"),
            Self::Allocation => write!(f, "the excitation sector does not fit in memory"),
        }
    }
}

impl std::error::Error for SpectrumError {}

struct Matrix {
    n: usize,
    data: Vec<f64>,
}

impl Matrix {
    fn zeros(n: usize) -> Result<Self, SpectrumError> {
        let len = n.checked_mul(n).ok_or(SpectrumError::Allocation)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| SpectrumError::Allocation)?;
        data.resize(len, 0.0);
        Ok(Self { n, data })
    }

    fn identity(n: usize) -> Result<Self, SpectrumError> {
        let mut result = Self::zeros(n)?;
        for i in 0..n {
            result[(i, i)] = 1.0;
        }
        Ok(result)
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;

    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.data[i * self.n + j]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.data[i * self.n + j]
    }
}

/// CPython 3.12's compensated float accumulation, used by sum().
#[derive(Default)]
struct FloatSum {
    high: f64,
    low: f64,
}

impl FloatSum {
    fn add(&mut self, value: f64) {
        let total = self.high + value;
        if self.high.abs() >= value.abs() {
            self.low += (self.high - total) + value;
        } else {
            self.low += (value - total) + self.high;
        }
        self.high = total;
    }

    fn result(self) -> f64 {
        if self.low != 0.0 && self.low.is_finite() {
            self.high + self.low
        } else {
            self.high
        }
    }
}

pub(super) fn float_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut total = FloatSum::default();
    for value in values {
        total.add(value);
    }
    total.result()
}

struct Eigensystem {
    values: Vec<f64>,
    vectors: Matrix,
}

impl Eigensystem {
    fn sorted_columns(&self) -> Vec<usize> {
        let mut order: Vec<_> = (0..self.values.len()).collect();
        order.sort_by(|&a, &b| self.values[a].total_cmp(&self.values[b]));
        order
    }
}

/// Cyclic Jacobi rotations in the same order as the Python system solver.
/// Separate operations retain their separate roundings.
fn jacobi(mut matrix: Matrix) -> Result<Eigensystem, SpectrumError> {
    let n = matrix.n;
    let mut vectors = Matrix::identity(n)?;
    let highest = matrix.data.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let scale = if highest == 0.0 { 1.0 } else { highest };
    let threshold = (1e-30 * scale).powf(2.0);
    for _ in 0..100 {
        let mut off = FloatSum::default();
        for i in 0..n {
            for j in (i + 1)..n {
                let element = matrix[(i, j)];
                off.add(element * element);
            }
        }
        if off.result() <= threshold {
            break;
        }
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let mixed = matrix[(p, q)];
                if mixed == 0.0 {
                    continue;
                }
                let theta = (matrix[(q, q)] - matrix[(p, p)]) / (2.0 * mixed);
                let t = 1.0_f64.copysign(theta) / (theta.abs() + (theta * theta + 1.0).sqrt());
                let cosine = 1.0 / (t * t + 1.0).sqrt();
                let sine = t * cosine;
                for k in 0..n {
                    let (left, right) = (matrix[(k, p)], matrix[(k, q)]);
                    matrix[(k, p)] = cosine * left - sine * right;
                    matrix[(k, q)] = sine * left + cosine * right;
                }
                for k in 0..n {
                    let (left, right) = (matrix[(p, k)], matrix[(q, k)]);
                    matrix[(p, k)] = cosine * left - sine * right;
                    matrix[(q, k)] = sine * left + cosine * right;
                }
                for k in 0..n {
                    let (left, right) = (vectors[(k, p)], vectors[(k, q)]);
                    vectors[(k, p)] = cosine * left - sine * right;
                    vectors[(k, q)] = sine * left + cosine * right;
                }
            }
        }
    }
    let values = (0..n).map(|i| matrix[(i, i)]).collect();
    Ok(Eigensystem { values, vectors })
}

const CHARGE_CUTOFF: usize = 25;

fn charge(index: usize) -> f64 {
    index as f64 - CHARGE_CUTOFF as f64
}

fn transmon_eigensystem(ec_hz: f64, ej_hz: f64) -> Result<Eigensystem, SpectrumError> {
    let dimension = 2 * CHARGE_CUTOFF + 1;
    let mut matrix = Matrix::zeros(dimension)?;
    let link = -0.5 * ej_hz;
    for index in 0..dimension {
        matrix[(index, index)] = 4.0 * ec_hz * charge(index).powi(2);
        if index > 0 {
            matrix[(index - 1, index)] = link;
            matrix[(index, index - 1)] = link;
        }
    }
    if matrix.data.iter().any(|value| !value.is_finite()) {
        return Err(SpectrumError::NonFinite);
    }
    jacobi(matrix)
}

fn charge_element(spectrum: &Eigensystem, first: usize, second: usize) -> f64 {
    float_sum((0..spectrum.vectors.n).map(|index| {
        spectrum.vectors[(index, first)] * (charge(index) * spectrum.vectors[(index, second)])
    }))
}

/// The ground-to-first-excited transition and charge matrix element.
pub(super) fn transmon_transition(ec_hz: f64, ej_hz: f64) -> Result<(f64, f64), SpectrumError> {
    let spectrum = transmon_eigensystem(ec_hz, ej_hz)?;
    let order = spectrum.sorted_columns();
    let (ground, first) = (order[0], order[1]);
    let frequency = spectrum.values[first] - spectrum.values[ground];
    let dipole = charge_element(&spectrum, ground, first).abs();
    if !frequency.is_finite() || !dipole.is_finite() {
        return Err(SpectrumError::NonFinite);
    }
    Ok((frequency, dipole))
}

fn transmon_charge_basis(
    ec_hz: f64,
    ej_hz: f64,
    level_count: usize,
) -> Result<(Vec<f64>, Matrix), SpectrumError> {
    let spectrum = transmon_eigensystem(ec_hz, ej_hz)?;
    let order = spectrum.sorted_columns();
    let levels = &order[..level_count];
    let ground = spectrum.values[levels[0]];
    let energies = levels
        .iter()
        .map(|&index| spectrum.values[index] - ground)
        .collect();
    let mut signs = vec![1.0; level_count];
    for index in 1..level_count {
        let element = charge_element(&spectrum, levels[index - 1], levels[index]);
        if signs[index - 1] * element < 0.0 {
            signs[index] = -1.0;
        }
    }
    let mut elements = Matrix::zeros(level_count)?;
    for i in 0..level_count {
        for j in 0..level_count {
            elements[(i, j)] =
                signs[i] * signs[j] * charge_element(&spectrum, levels[i], levels[j]);
        }
    }
    Ok((energies, elements))
}

/// The idle ZZ of a pair with five levels per transmon and charge coupling.
pub(super) fn transmon_idle_zz(
    data: (f64, f64),
    auxiliary: (f64, f64),
    coupling_hz: f64,
) -> Result<f64, SpectrumError> {
    let n = 5;
    let (data_energies, data_charge) = transmon_charge_basis(data.0, data.1, n)?;
    let (auxiliary_energies, auxiliary_charge) =
        transmon_charge_basis(auxiliary.0, auxiliary.1, n)?;
    let mut matrix = Matrix::zeros(n * n)?;
    for row in 0..(n * n) {
        let (a, b) = (row / n, row % n);
        for column in 0..(n * n) {
            let (c, d) = (column / n, column % n);
            matrix[(row, column)] = coupling_hz * (data_charge[(a, c)] * auxiliary_charge[(b, d)]);
        }
        matrix[(row, row)] += data_energies[a] + auxiliary_energies[b];
    }
    if matrix.data.iter().any(|value| !value.is_finite()) {
        return Err(SpectrumError::NonFinite);
    }
    let spectrum = jacobi(matrix)?;
    let energy = |state| {
        let mut owner = 0;
        for candidate in 1..(n * n) {
            if spectrum.vectors[(state, candidate)].abs() > spectrum.vectors[(state, owner)].abs() {
                owner = candidate;
            }
        }
        spectrum.values[owner]
    };
    Ok(energy(n + 1) - energy(n) - energy(1) + energy(0))
}

/// The dressed E11 - E01 - E10 + E00 of an exchange-coupled pair in Hz.
pub(super) fn exchange_zz_hz(
    model: ModelKind,
    [a, b]: [BareQudit; 2],
    exchange: f64,
    residual: [[f64; 3]; 3],
) -> Option<f64> {
    if !model.uses_exchange() || [a, b].iter().any(|q| q.frequency == Frequency::OwnCarrier) {
        return None;
    }
    let mut left = a.energies(model, 3).ok()?;
    let mut right = b.energies(model, 3).ok()?;
    let common = (left[1] + right[1]) / 2.0;
    for level in 1..3 {
        left[level] -= level as f64 * common;
        right[level] -= level as f64 * common;
    }
    // Exchange preserves excitation number. The one-excitation energies sum
    // to their block's trace. In the two-excitation block |11> is row 1.
    let energy = |i: usize, j: usize| left[i] + right[j] + residual[i][j];
    let one = energy(0, 1) + energy(1, 0);
    let mut double = Matrix::zeros(3).ok()?;
    for index in 0..3 {
        double[(index, index)] = energy(index, 2 - index);
    }
    let mixing = exchange * std::f64::consts::SQRT_2;
    for index in 0..2 {
        double[(index, index + 1)] = mixing;
        double[(index + 1, index)] = mixing;
    }
    if !double.data.iter().all(|element| element.is_finite()) {
        return None;
    }
    let eigen = jacobi(double).ok()?;
    let dominant = (0..3).find(|&i| eigen.vectors[(1, i)].powi(2) > 0.5)?;
    let rate = eigen.values[dominant] - one + energy(0, 0);
    rate.is_finite().then_some(rate)
}

/// Frequency and transition results used to construct the compile target.
#[derive(Clone)]
pub(crate) struct Spectrum {
    model: ModelKind,
    qudits: BTreeMap<i64, BareQudit>,
    exchanges: Vec<Exchange>,
    touching: BTreeMap<i64, Vec<i64>>,
    frequencies: BTreeMap<i64, f64>,
    lapack_01: BTreeSet<i64>,
}

impl Spectrum {
    pub(crate) fn new(
        model: ModelKind,
        qudits: BTreeMap<i64, BareQudit>,
        exchanges: Vec<Exchange>,
        dress: bool,
    ) -> Result<Self, SpectrumError> {
        let exchanges = if model.uses_exchange() && dress {
            exchanges
                .into_iter()
                .filter(|edge| edge.strength_hz != 0.0)
                .collect()
        } else {
            Vec::new()
        };
        let mut frequencies = BTreeMap::new();
        for (&id, qudit) in &qudits {
            let value = qudit.frequency.compiler_hz();
            if !value.is_finite() {
                return Err(SpectrumError::NonFinite);
            }
            if qudit.levels < 2 {
                return Err(SpectrumError::InvalidLadder);
            }
            frequencies.insert(id, value);
        }
        let mut touching = BTreeMap::<i64, Vec<i64>>::new();
        for exchange in &exchanges {
            let [a, b] = exchange.qudits;
            if a == b {
                return Err(SpectrumError::InvalidLadder);
            }
            if !exchange.strength_hz.is_finite() {
                return Err(SpectrumError::NonFinite);
            }
            for (from, to) in [(a, b), (b, a)] {
                if !frequencies.contains_key(&from) {
                    return Err(SpectrumError::MissingCarrier(from));
                }
                touching.entry(from).or_default().push(to);
            }
        }

        let mut result = Self {
            model,
            qudits,
            exchanges,
            touching,
            frequencies,
            lapack_01: BTreeSet::new(),
        };
        let mut seen = BTreeSet::new();
        let ids: Vec<_> = result.qudits.keys().copied().collect();
        for id in ids {
            if seen.contains(&id) {
                continue;
            }
            let group = result.group(id, None);
            seen.extend(group.iter().copied());
            if group.len() > 1 {
                result.dress_group(&group)?;
            }
        }
        Ok(result)
    }

    pub(crate) fn frequency(&self, id: i64) -> Option<f64> {
        self.frequencies.get(&id).copied()
    }

    pub(crate) fn is_derived_frequency(&self, id: i64) -> bool {
        self.lapack_01.contains(&id)
    }

    pub(crate) fn is_derived_tone(&self, id: i64, transition: [usize; 2]) -> bool {
        self.is_derived_frequency(id) || (!self.exchanges.is_empty() && transition[1] > 1)
    }

    pub(crate) fn transition_frequencies(
        &self,
        id: i64,
    ) -> Result<BTreeMap<[usize; 2], f64>, SpectrumError> {
        let energies = self.energies(id)?;
        let mut transitions = BTreeMap::new();
        for (low, &from) in energies.iter().enumerate() {
            for (high, &to) in energies.iter().enumerate().skip(low + 1) {
                transitions.insert([low, high], to - from);
            }
        }
        Ok(transitions)
    }

    pub(crate) fn energies(&self, id: i64) -> Result<Vec<f64>, SpectrumError> {
        let qudit = self.qudit(id)?;
        if self.exchanges.is_empty() {
            return qudit.energies(self.model, qudit.levels);
        }
        let mut energies = Vec::new();
        energies
            .try_reserve_exact(qudit.levels)
            .map_err(|_| SpectrumError::Allocation)?;
        energies.push(0.0);
        energies.push(self.frequencies[&id]);
        for level in 2..qudit.levels {
            energies.push(self.group_level(id, level)?);
        }
        Ok(energies)
    }

    fn qudit(&self, id: i64) -> Result<BareQudit, SpectrumError> {
        self.qudits
            .get(&id)
            .copied()
            .ok_or(SpectrumError::MissingCarrier(id))
    }

    fn group(&self, id: i64, max_distance: Option<usize>) -> Vec<i64> {
        let mut reached = BTreeSet::from([id]);
        let mut fringe = vec![id];
        let mut distance = 0;
        while !fringe.is_empty() && max_distance.is_none_or(|bound| distance < bound) {
            let mut next = Vec::new();
            for id in fringe {
                for &neighbour in self.touching.get(&id).into_iter().flatten() {
                    if reached.insert(neighbour) {
                        next.push(neighbour);
                    }
                }
            }
            distance += 1;
            fringe = next;
        }
        reached.into_iter().collect()
    }

    fn dress_group(&mut self, group: &[i64]) -> Result<(), SpectrumError> {
        let n = group.len();
        let mean = float_sum(group.iter().map(|q| self.frequencies[q])) / n as f64;
        let mut matrix = Matrix::zeros(n)?;
        for (row, id) in group.iter().enumerate() {
            matrix[(row, row)] = self.frequencies[id] - mean;
        }
        for edge in &self.exchanges {
            let [a, b] = edge.qudits;
            if let (Ok(i), Ok(j)) = (group.binary_search(&a), group.binary_search(&b)) {
                matrix[(i, j)] += edge.strength_hz;
                matrix[(j, i)] += edge.strength_hz;
            }
        }
        let solved = jacobi(matrix)?;
        let order = if n > PLAIN_JACOBI_LIMIT {
            self.lapack_01.extend(group.iter().copied());
            solved.sorted_columns()
        } else {
            (0..n).collect()
        };
        let mut ranked = Vec::new();
        let ranks = n.checked_mul(n).ok_or(SpectrumError::Allocation)?;
        ranked
            .try_reserve_exact(ranks)
            .map_err(|_| SpectrumError::Allocation)?;
        for row in 0..n {
            for (index, &column) in order.iter().enumerate() {
                ranked.push((solved.vectors[(row, column)].powf(2.0), row, index));
            }
        }
        ranked.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
        });
        let mut rows = vec![false; n];
        let mut states = vec![false; n];
        let mut assigned = 0;
        for (_, row, index) in ranked {
            if rows[row] || states[index] {
                continue;
            }
            rows[row] = true;
            states[index] = true;
            self.frequencies
                .insert(group[row], solved.values[order[index]] + mean);
            assigned += 1;
            if assigned == n {
                break;
            }
        }
        Ok(())
    }

    fn group_level(&self, id: i64, level: usize) -> Result<f64, SpectrumError> {
        let group = self.group(id, Some(HOPS));
        let row = group
            .binary_search(&id)
            .map_err(|_| SpectrumError::MissingCarrier(id))?;
        let energies: Vec<_> = group
            .iter()
            .map(|&member| {
                let qudit = self.qudit(member)?;
                let last = if member == id {
                    level
                } else {
                    level.min(qudit.levels - 1)
                };
                qudit.energies(self.model, last + 1)
            })
            .collect::<Result<_, _>>()?;
        let tops: Vec<_> = energies.iter().map(|e| e.len() - 1).collect();
        let basis = sector_basis(&tops, level)?;
        let within: Vec<_> = self
            .exchanges
            .iter()
            .filter_map(|edge| {
                let [a, b] = edge.qudits;
                Some((
                    group.binary_search(&a).ok()?,
                    group.binary_search(&b).ok()?,
                    edge.strength_hz,
                ))
            })
            .collect();
        let mut matrix = Matrix::zeros(basis.len())?;
        let mut moved = vec![0; group.len()];
        for (column, state) in basis.iter().enumerate() {
            matrix[(column, column)] = float_sum(energies.iter().zip(state).map(|(e, &n)| e[n]));
            for &(a, b, coupling) in &within {
                for (x, y) in [(a, b), (b, a)] {
                    let (na, nb) = (state[x], state[y]);
                    if nb == 0 || na >= tops[x] {
                        continue;
                    }
                    moved.copy_from_slice(state);
                    moved[x] += 1;
                    moved[y] -= 1;
                    let found = basis
                        .binary_search(&moved)
                        .map_err(|_| SpectrumError::InvalidLadder)?;
                    let product = (na as u128 + 1) * (nb as u128);
                    matrix[(found, column)] += coupling * (product as f64).sqrt();
                }
            }
        }
        let solved = jacobi(matrix)?;
        let mut bare = vec![0; group.len()];
        bare[row] = level;
        let bare_row = basis
            .binary_search(&bare)
            .map_err(|_| SpectrumError::InvalidLadder)?;
        let mut best = None::<(f64, usize)>;
        for column in solved.sorted_columns() {
            let overlap = solved.vectors[(bare_row, column)].abs();
            if best.is_none_or(|(weight, _)| overlap > weight) {
                best = Some((overlap, column));
            }
        }
        let (_, column) = best.ok_or(SpectrumError::InvalidLadder)?;
        Ok(solved.values[column])
    }
}

/// Enumerate viable occupations lexicographically, as the Python sector does.
fn sector_basis(tops: &[usize], excitations: usize) -> Result<Vec<Vec<usize>>, SpectrumError> {
    if tops.is_empty() {
        return Err(SpectrumError::InvalidLadder);
    }
    let n = tops.len();
    let mut suffix = vec![0usize; n + 1];
    for i in (0..n).rev() {
        suffix[i] = suffix[i + 1].saturating_add(tops[i]);
    }
    let mut basis = Vec::new();
    let mut state = vec![0; n];
    let mut stack = vec![(0, excitations, excitations.saturating_sub(suffix[1]))];
    while let Some((index, left, next)) = stack.pop() {
        if next > left.min(tops[index]) {
            continue;
        }
        state[index] = next;
        if index + 1 == n {
            basis
                .try_reserve(1)
                .map_err(|_| SpectrumError::Allocation)?;
            basis.push(state.clone());
            continue;
        }
        let remaining = left - next;
        stack.push((index, left, next + 1));
        stack.push((
            index + 1,
            remaining,
            remaining.saturating_sub(suffix[index + 2]),
        ));
    }
    Ok(basis)
}
