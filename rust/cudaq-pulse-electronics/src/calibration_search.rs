// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Ordering, fmt};

use crate::formatting::{PythonFloat, write_python_tuple};

const INVERSE_PHI: f64 = 0.618_033_988_749_894_9;

/// Invalid bounds, dimensions, tolerance or packed state for a calibration search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SearchError(&'static str);

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for SearchError {}

/// State of a golden-section search over a finite interval.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc = include_str!("python_links/classical/calibration/GoldenSection.md")]
pub struct GoldenSection {
    lo: f64,
    hi: f64,
    c: f64,
    d: f64,
    fc: f64,
    fd: f64,
    tolerance: f64,
}

impl fmt::Display for GoldenSection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GoldenSection(lo={}, hi={}, c={}, d={}, fc={}, fd={}, tolerance={})",
            PythonFloat(self.lo),
            PythonFloat(self.hi),
            PythonFloat(self.c),
            PythonFloat(self.d),
            PythonFloat(self.fc),
            PythonFloat(self.fd),
            PythonFloat(self.tolerance),
        )
    }
}

impl GoldenSection {
    /// Restore an interval, its two interior points, and their measured costs.
    pub fn new(
        lo: f64,
        hi: f64,
        c: f64,
        d: f64,
        fc: f64,
        fd: f64,
        tolerance: f64,
    ) -> Result<Self, SearchError> {
        let mut state = Self::start(lo, hi, tolerance)?;
        if !(lo <= c && c <= d && d <= hi) {
            return Err(SearchError(
                "the packed golden-section points must lie inside the interval",
            ));
        }
        state.c = c;
        state.d = d;
        state.fc = fc;
        state.fd = fd;
        Ok(state)
    }

    /// Start a search for a minimum in `[lo, hi]` with a positive tolerance.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/start.md")]
    pub fn start(lo: f64, hi: f64, tolerance: f64) -> Result<Self, SearchError> {
        let width = hi - lo;
        if !width.is_finite() || width < 0.0 {
            return Err(SearchError(
                "the search interval must be finite with lo <= hi",
            ));
        }
        if !(tolerance.is_finite() && tolerance > 0.0) {
            return Err(SearchError(
                "the search tolerance must be positive and finite",
            ));
        }
        Ok(Self {
            lo,
            hi,
            c: hi - INVERSE_PHI * width,
            d: lo + INVERSE_PHI * width,
            fc: f64::NAN,
            fd: f64::NAN,
            tolerance,
        })
    }

    /// Lower bound of the remaining interval.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/lo.md")]
    pub const fn lo(&self) -> f64 {
        self.lo
    }

    /// Upper bound of the remaining interval.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/hi.md")]
    pub const fn hi(&self) -> f64 {
        self.hi
    }

    /// Lower interior point.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/c.md")]
    pub const fn c(&self) -> f64 {
        self.c
    }

    /// Upper interior point.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/d.md")]
    pub const fn d(&self) -> f64 {
        self.d
    }

    /// Cost at the lower interior point, or NaN if it has yet to be measured.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/fc.md")]
    pub const fn fc(&self) -> f64 {
        self.fc
    }

    /// Cost at the upper interior point, or NaN if it has yet to be measured.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/fd.md")]
    pub const fn fd(&self) -> f64 {
        self.fd
    }

    /// Maximum interval width considered converged.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/tolerance.md")]
    pub const fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// The point that needs a cost next.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/next_point.md")]
    pub fn next_point(&self) -> f64 {
        if self.fc.is_nan() { self.c } else { self.d }
    }

    /// Whether the remaining interval is within tolerance.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/converged.md")]
    pub fn converged(&self) -> bool {
        self.hi - self.lo <= self.tolerance
    }

    /// The midpoint of the current interval.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/best.md")]
    pub fn best(&self) -> f64 {
        (self.lo + self.hi) / 2.0
    }

    /// The wire state in the order `lo, hi, c, d, fc, fd, tolerance`.
    /// An unmeasured cost is represented by NaN.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/as_floats.md")]
    pub fn as_floats(&self) -> [f64; 7] {
        [
            self.lo,
            self.hi,
            self.c,
            self.d,
            self.fc,
            self.fd,
            self.tolerance,
        ]
    }

    /// Restore a state from the first seven entries of a packed state.
    #[doc = include_str!("python_links/classical/calibration/GoldenSection/from_floats.md")]
    pub fn from_floats(values: &[f64]) -> Result<Self, SearchError> {
        let [lo, hi, c, d, fc, fd, tolerance, ..] = *values else {
            return Err(SearchError("the golden-section state needs seven floats"));
        };
        Self::new(lo, hi, c, d, fc, fd, tolerance)
    }
}

/// Supply a cost at the last requested point and return the updated state,
/// the next point (or the best estimate) and whether the search converged.
#[doc = include_str!("python_links/classical/calibration/golden_section_step.md")]
pub fn golden_section_step(mut state: GoldenSection, cost: f64) -> (GoldenSection, f64, bool) {
    if state.converged() {
        return (state, state.best(), true);
    }
    if state.fc.is_nan() {
        state.fc = cost;
    } else {
        state.fd = cost;
    }
    if state.fd.is_nan() {
        return (state, state.d, false);
    }
    if state.fc < state.fd {
        state.hi = state.d;
        state.d = state.c;
        state.fd = state.fc;
        state.c = state.hi - INVERSE_PHI * (state.hi - state.lo);
        state.fc = f64::NAN;
    } else {
        state.lo = state.c;
        state.c = state.d;
        state.fc = state.fd;
        state.d = state.lo + INVERSE_PHI * (state.hi - state.lo);
        state.fd = f64::NAN;
    }
    let done = state.converged();
    let next = if done {
        state.best()
    } else {
        state.next_point()
    };
    (state, next, done)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Stage {
    Initial = 0,
    Reflect = 1,
    Expand = 2,
    Contract = 3,
    Shrink = 4,
}

impl Stage {
    fn unpack(value: f64) -> Result<Self, SearchError> {
        match value {
            0.0 => Ok(Self::Initial),
            1.0 => Ok(Self::Reflect),
            2.0 => Ok(Self::Expand),
            3.0 => Ok(Self::Contract),
            4.0 => Ok(Self::Shrink),
            _ => Err(SearchError(
                "the packed Nelder–Mead state has an invalid stage",
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Vertex {
    point: Vec<f64>,
    cost: f64,
}

/// State of an ask-and-tell Nelder–Mead simplex search.
#[derive(Clone, Debug, PartialEq)]
#[doc = include_str!("python_links/classical/calibration/NelderMead.md")]
pub struct NelderMead {
    simplex: Vec<Vertex>,
    stage: Stage,
    index: usize,
    trial: Vec<f64>,
    trial_cost: f64,
    tolerance: f64,
}

struct FloatTuple<'a>(&'a [f64]);

impl fmt::Display for FloatTuple<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_python_tuple(f, self.0.iter().copied().map(PythonFloat))
    }
}

impl fmt::Display for NelderMead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NelderMead(simplex=")?;
        write_python_tuple(
            f,
            self.simplex.iter().map(|vertex| FloatTuple(&vertex.point)),
        )?;
        f.write_str(", costs=")?;
        write_python_tuple(
            f,
            self.simplex.iter().map(|vertex| PythonFloat(vertex.cost)),
        )?;
        write!(
            f,
            ", stage={}, index={}, trial={}, trial_cost={}, tolerance={})",
            self.stage as u8,
            self.index,
            FloatTuple(&self.trial),
            PythonFloat(self.trial_cost),
            PythonFloat(self.tolerance),
        )
    }
}

impl NelderMead {
    /// Restore vertices, measurements, and the trial point of a simplex search.
    pub fn new(
        simplex: Vec<Vec<f64>>,
        costs: Vec<f64>,
        stage: u8,
        index: usize,
        trial: Vec<f64>,
        trial_cost: f64,
        tolerance: f64,
    ) -> Result<Self, SearchError> {
        let dim = trial.len();
        if dim == 0
            || simplex.len().checked_sub(1) != Some(dim)
            || costs.len() != simplex.len()
            || simplex.iter().any(|point| point.len() != dim)
        {
            return Err(SearchError(
                "the Nelder–Mead state does not match its dimension",
            ));
        }
        let stage = Stage::unpack(f64::from(stage))?;
        if index > dim
            || !tolerance.is_finite()
            || tolerance < 0.0
            || !simplex
                .iter()
                .flatten()
                .chain(&trial)
                .all(|value| value.is_finite())
        {
            return Err(SearchError(
                "the packed Nelder–Mead state has invalid coordinates, index or tolerance",
            ));
        }
        let simplex = simplex
            .into_iter()
            .zip(costs)
            .map(|(point, cost)| Vertex { point, cost })
            .collect();
        Ok(Self {
            simplex,
            stage,
            index,
            trial,
            trial_cost,
            tolerance,
        })
    }

    /// Start with `x0` and vertices moved by `step` in one coordinate each.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/start.md")]
    pub fn start(x0: &[f64], step: f64, tolerance: f64) -> Result<Self, SearchError> {
        if x0.is_empty() || !x0.iter().all(|x| x.is_finite() && (x + step).is_finite()) {
            return Err(SearchError(
                "the initial simplex must have nonempty finite coordinates",
            ));
        }
        if !(tolerance.is_finite() && tolerance >= 0.0) {
            return Err(SearchError(
                "the search tolerance must be finite and nonnegative",
            ));
        }
        let simplex = (0..=x0.len())
            .map(|index| {
                let mut point = x0.to_vec();
                if index > 0 {
                    point[index - 1] += step;
                }
                Vertex {
                    point,
                    cost: f64::NAN,
                }
            })
            .collect();
        Ok(Self {
            simplex,
            stage: Stage::Initial,
            index: 0,
            trial: x0.to_vec(),
            trial_cost: f64::NAN,
            tolerance,
        })
    }

    /// Current simplex vertices in their search order.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/simplex.md")]
    pub fn simplex(&self) -> impl ExactSizeIterator<Item = &[f64]> {
        self.simplex.iter().map(|vertex| vertex.point.as_slice())
    }

    /// Costs in vertex order, with NaN for a cost not yet measured.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/costs.md")]
    pub fn costs(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.simplex.iter().map(|vertex| vertex.cost)
    }

    /// Wire stage code for initialization, reflection, expansion, contraction or shrink.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/stage.md")]
    pub const fn stage(&self) -> u8 {
        self.stage as u8
    }

    /// Vertex index used while initializing or shrinking the simplex.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/index.md")]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Trial point retained by the current search stage.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/trial.md")]
    pub fn trial(&self) -> &[f64] {
        &self.trial
    }

    /// Retained trial cost, or NaN if it has yet to be measured.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/trial_cost.md")]
    pub const fn trial_cost(&self) -> f64 {
        self.trial_cost
    }

    /// Maximum difference from the best vertex along any axis at convergence.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/tolerance.md")]
    pub const fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Number of coordinates of each point.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/dim.md")]
    pub fn dim(&self) -> usize {
        self.simplex.len() - 1
    }

    /// Number of values in the wire state for the given dimension.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/size.md")]
    pub fn size(dim: usize) -> Option<usize> {
        let vertices = dim.checked_add(1)?;
        vertices
            .checked_mul(vertices)?
            .checked_add(dim)?
            .checked_add(4)
    }

    /// The point that needs a cost next.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/next_point.md")]
    pub fn next_point(&self) -> &[f64] {
        if matches!(self.stage, Stage::Initial | Stage::Shrink) {
            &self.simplex[self.index].point
        } else {
            &self.trial
        }
    }

    /// The lowest-cost vertex. A measured vertex takes precedence over unmeasured vertices.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/best.md")]
    pub fn best(&self) -> &[f64] {
        &self
            .simplex
            .iter()
            .min_by(|a, b| compare_cost(a.cost, b.cost))
            .unwrap()
            .point
    }

    /// Whether all costs are known and every vertex is within tolerance of the best.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/converged.md")]
    pub fn converged(&self) -> bool {
        if self.simplex.iter().any(|vertex| vertex.cost.is_nan()) {
            return false;
        }
        let best = self.best();
        self.simplex.iter().all(|vertex| {
            vertex
                .point
                .iter()
                .zip(best)
                .all(|(x, y)| (x - y).abs() <= self.tolerance)
        })
    }

    /// Pack vertices, their costs, stage, vertex index, tolerance, trial and trial cost.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/as_floats.md")]
    pub fn as_floats(&self) -> Vec<f64> {
        let mut values = Vec::with_capacity(Self::size(self.dim()).unwrap());
        values.extend(self.simplex.iter().flat_map(|vertex| &vertex.point));
        values.extend(self.simplex.iter().map(|vertex| vertex.cost));
        values.extend([
            f64::from(self.stage as u8),
            self.index as f64,
            self.tolerance,
        ]);
        values.extend(&self.trial);
        values.push(self.trial_cost);
        values
    }

    /// Restore a packed state with the dimension used when it was written.
    #[doc = include_str!("python_links/classical/calibration/NelderMead/from_floats.md")]
    pub fn from_floats(values: &[f64], dim: usize) -> Result<Self, SearchError> {
        let size = Self::size(dim).ok_or(SearchError("the Nelder–Mead dimension is too large"))?;
        let values = values.get(..size).filter(|_| dim > 0).ok_or(SearchError(
            "the Nelder–Mead state does not match its dimension",
        ))?;
        let vertices = dim + 1;
        let (points, metadata) = values.split_at(vertices * dim);
        let (costs, metadata) = metadata.split_at(vertices);
        let stage = Stage::unpack(metadata[0])?;
        let index = metadata[1];
        let tolerance = metadata[2];
        let trial = &metadata[3..3 + dim];
        if !(index.fract() == 0.0
            && (0.0..=dim as f64).contains(&index)
            && tolerance.is_finite()
            && tolerance >= 0.0
            && points.iter().chain(trial).all(|value| value.is_finite()))
        {
            return Err(SearchError(
                "the packed Nelder–Mead state has invalid coordinates, index or tolerance",
            ));
        }
        let simplex = points
            .chunks_exact(dim)
            .zip(costs)
            .map(|(point, &cost)| Vertex {
                point: point.to_vec(),
                cost,
            })
            .collect();
        Ok(Self {
            simplex,
            stage,
            index: index as usize,
            trial: trial.to_vec(),
            trial_cost: metadata[3 + dim],
            tolerance,
        })
    }

    fn centroid(&self) -> Vec<f64> {
        let dim = self.dim();
        let mut center = vec![0.0; dim];
        for vertex in &self.simplex[..dim] {
            for (coordinate, &value) in center.iter_mut().zip(&vertex.point) {
                *coordinate += value;
            }
        }
        for coordinate in &mut center {
            *coordinate /= dim as f64;
        }
        center
    }

    fn reflect(&mut self) {
        self.simplex.sort_by(|a, b| compare_cost(a.cost, b.cost));
        self.trial = along(&self.simplex.last().unwrap().point, &self.centroid(), 2.0);
        self.stage = Stage::Reflect;
        self.index = 0;
        self.trial_cost = f64::NAN;
    }

    fn replace_worst(&mut self, point: Vec<f64>, cost: f64) {
        *self.simplex.last_mut().unwrap() = Vertex { point, cost };
        self.reflect();
    }

    fn shrink(&mut self) {
        let (best, others) = self.simplex.split_first_mut().unwrap();
        for vertex in others {
            vertex.point = along(&best.point, &vertex.point, 0.5);
            vertex.cost = f64::NAN;
        }
        self.stage = Stage::Shrink;
        self.index = 1;
        self.trial_cost = f64::NAN;
    }

    fn answer(self, done: bool) -> (Self, Vec<f64>, bool) {
        let point = if done { self.best() } else { self.next_point() }.to_vec();
        (self, point, done)
    }
}

fn compare_cost(a: f64, b: f64) -> Ordering {
    a.is_nan()
        .cmp(&b.is_nan())
        .then_with(|| a.partial_cmp(&b).unwrap_or(Ordering::Equal))
}

fn along(a: &[f64], b: &[f64], t: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + t * (y - x)).collect()
}

/// Supply a cost at the last requested point and return the updated simplex,
/// the next point (or the best measured vertex) and whether the search converged.
/// Once converged, the search keeps its state and best point.
#[doc = include_str!("python_links/classical/calibration/nelder_mead_step.md")]
pub fn nelder_mead_step(mut state: NelderMead, cost: f64) -> (NelderMead, Vec<f64>, bool) {
    if state.converged() {
        return state.answer(true);
    }
    match state.stage {
        Stage::Initial | Stage::Shrink => {
            state.simplex[state.index].cost = cost;
            state.index += 1;
            if state.index <= state.dim() {
                return state.answer(false);
            }
            state.reflect();
        }
        Stage::Reflect => {
            let dim = state.dim();
            let worst = &state.simplex[dim];
            if cost < state.simplex[0].cost {
                state.trial = along(&worst.point, &state.centroid(), 3.0);
                state.stage = Stage::Expand;
                state.index = 0;
                state.trial_cost = cost;
                return state.answer(false);
            }
            if cost < state.simplex[dim - 1].cost {
                let point = std::mem::take(&mut state.trial);
                state.replace_worst(point, cost);
            } else {
                let other = if cost < worst.cost {
                    &state.trial
                } else {
                    &worst.point
                };
                state.trial = along(&state.centroid(), other, 0.5);
                state.stage = Stage::Contract;
                state.index = 0;
                state.trial_cost = if worst.cost < cost { worst.cost } else { cost };
                return state.answer(false);
            }
        }
        Stage::Expand => {
            if cost < state.trial_cost {
                let point = std::mem::take(&mut state.trial);
                state.replace_worst(point, cost);
            } else {
                let reflection =
                    along(&state.simplex.last().unwrap().point, &state.centroid(), 2.0);
                state.replace_worst(reflection, state.trial_cost);
            }
        }
        Stage::Contract => {
            if cost < state.trial_cost {
                let point = std::mem::take(&mut state.trial);
                state.replace_worst(point, cost);
            } else {
                state.shrink();
                return state.answer(false);
            }
        }
    }
    let done = state.converged();
    state.answer(done)
}
