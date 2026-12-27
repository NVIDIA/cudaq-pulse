// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Complex64, SimulationResult};
use crate::Error;

/// The density matrix of a qubit conditioned on remaining in its code space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CodeState {
    /// Normalized density in the two-state code basis.
    pub density_matrix: [[Complex64; 2]; 2],
    /// Probability outside the two code states before conditioning.
    pub leakage: f64,
}

impl SimulationResult {
    /// Project a carrier onto its first two levels after tracing out the other carriers.
    #[doc = include_str!("../python_links/simulation/SimulationResult/code_state.md")]
    pub fn code_state(&self, qudit: i64) -> Result<CodeState, Error> {
        let (mode, levels) = self.code_mode(qudit)?;
        let mut zero = vec![Complex64::default(); levels];
        let mut one = zero.clone();
        zero[0].real = 1.0;
        one[1].real = 1.0;
        self.project_code(mode, [&zero, &one])
    }

    /// Project a storage onto coherent states with real amplitudes ±√`photons`.
    pub fn cat_code_state(&self, qudit: i64, photons: f64) -> Result<CodeState, Error> {
        let (mode, levels) = self.code_mode(qudit)?;
        if !photons.is_finite() || photons <= 0.0 {
            return Err(invalid("a cat code needs a finite positive photon number"));
        }
        let mut log_factorial = 0.0;
        let log_alpha = 0.5 * photons.ln();
        let positive: Vec<_> = (0..levels)
            .map(|level| {
                log_factorial += (level.max(1) as f64).ln();
                let log_magnitude = -0.5 * photons + level as f64 * log_alpha - 0.5 * log_factorial;
                Complex64::new(log_magnitude.exp(), 0.0)
            })
            .collect();
        let negative: Vec<_> = positive
            .iter()
            .enumerate()
            .map(|(level, value)| scaled(*value, if level % 2 == 0 { 1.0 } else { -1.0 }))
            .collect();
        self.project_code(mode, [&positive, &negative])
    }

    /// Project a carrier onto two supplied, linearly independent code vectors.
    /// The vectors are symmetrically orthonormalized before projection.
    pub fn code_state_in(&self, qudit: i64, states: [&[Complex64]; 2]) -> Result<CodeState, Error> {
        let (mode, levels) = self.code_mode(qudit)?;
        if states.iter().any(|state| state.len() != levels) {
            return Err(invalid(
                "each code vector must have one entry per simulated level",
            ));
        }
        self.project_code(mode, states)
    }

    fn code_mode(&self, qudit: i64) -> Result<(usize, usize), Error> {
        let mode = self
            .qudits
            .iter()
            .position(|&carrier| carrier == qudit)
            .ok_or_else(|| invalid("the code-state carrier was not simulated"))?;
        let levels = self.dims[mode];
        if levels < 2 {
            return Err(invalid(
                "a code-state carrier needs at least two simulated levels",
            ));
        }
        Ok((mode, levels))
    }

    fn project_code(&self, mode: usize, states: [&[Complex64]; 2]) -> Result<CodeState, Error> {
        let levels = self.dims[mode];
        let dimension = self.density.dimension();
        let stride = self.dims[..mode].iter().product::<usize>();
        let density = self.density.density();
        let mut reduced = vec![Complex64::default(); levels * levels];
        for base in (0..dimension).filter(|base| (base / stride) % levels == 0) {
            for row in 0..levels {
                let index = (base + row * stride) * dimension + base;
                for column in 0..levels {
                    accumulate(
                        &mut reduced[row * levels + column],
                        density[index + column * stride],
                    );
                }
            }
        }
        project(&reduced, states)
    }
}

fn invalid(reason: &'static str) -> Error {
    Error::InvalidSimulationInput(reason.into())
}

fn scaled(value: Complex64, factor: f64) -> Complex64 {
    Complex64::new(value.real * factor, value.imaginary * factor)
}

fn conjugate(value: Complex64) -> Complex64 {
    Complex64::new(value.real, -value.imaginary)
}

fn multiply(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(
        a.real * b.real - a.imaginary * b.imaginary,
        a.real * b.imaginary + a.imaginary * b.real,
    )
}

fn accumulate(sum: &mut Complex64, value: Complex64) {
    sum.real += value.real;
    sum.imaginary += value.imaginary;
}

fn inner(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    let mut overlap = Complex64::default();
    for (&a, &b) in a.iter().zip(b) {
        accumulate(&mut overlap, multiply(conjugate(a), b));
    }
    overlap
}

fn project(density: &[Complex64], [zero, one]: [&[Complex64]; 2]) -> Result<CodeState, Error> {
    let levels = zero.len();
    let aa = inner(zero, zero).real;
    let ab = inner(zero, one);
    let bb = inner(one, one).real;
    let root = (aa * bb - ab.real * ab.real - ab.imaginary * ab.imaginary).sqrt();
    if !root.is_finite() || root <= 0.0 {
        return Err(invalid(
            "the two code vectors must be finite and linearly independent",
        ));
    }
    // For a two-by-two positive Gram matrix G with d = sqrt(det G), the
    // inverse square root is sqrt(tr G + 2d) times (G + dI)^{-1}.
    let scale = (root * (aa + bb + 2.0 * root).sqrt()).recip();
    let mut basis = [Vec::with_capacity(levels), Vec::with_capacity(levels)];
    for (&a, &b) in zero.iter().zip(one) {
        let mut z = scaled(a, bb + root);
        accumulate(&mut z, scaled(multiply(b, conjugate(ab)), -1.0));
        basis[0].push(scaled(z, scale));
        let mut o = scaled(b, aa + root);
        accumulate(&mut o, scaled(multiply(a, ab), -1.0));
        basis[1].push(scaled(o, scale));
    }
    let mut inside = [[Complex64::default(); 2]; 2];
    for (i, left) in basis.iter().enumerate() {
        for (j, right) in basis.iter().enumerate() {
            for (row, &left) in density.chunks_exact(levels).zip(left) {
                for (&element, &right) in row.iter().zip(right) {
                    accumulate(
                        &mut inside[i][j],
                        multiply(conjugate(left), multiply(element, right)),
                    );
                }
            }
        }
    }
    let trace: f64 = density
        .iter()
        .step_by(levels + 1)
        .map(|element| element.real)
        .sum();
    let kept = inside[0][0].real + inside[1][1].real;
    if !kept.is_finite() || kept <= 0.0 || !trace.is_finite() || trace <= 0.0 {
        return Err(invalid("the carrier has no probability in the code space"));
    }
    Ok(CodeState {
        density_matrix: inside.map(|row| row.map(|element| scaled(element, kept.recip()))),
        leakage: (1.0 - kept / trace).max(0.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_code_vectors_are_orthonormalized_symmetrically() {
        let z = Complex64::default();
        let real = |value| Complex64::new(value, 0.0);
        let imag = |value| Complex64::new(0.0, value);
        // The two columns form a positive Hermitian change of basis in the
        // first two levels, so their symmetric orthonormalization is identity.
        let zero = [real(1.0), imag(0.5), z];
        let one = [imag(-0.5), real(1.0), z];
        let density = [
            real(0.3),
            imag(-0.3),
            z,
            imag(0.3),
            real(0.3),
            z,
            z,
            z,
            real(0.4),
        ];
        let state = project(&density, [&zero, &one]).unwrap();
        let expected = [[real(0.5), imag(-0.5)], [imag(0.5), real(0.5)]];
        for (actual, expected) in state
            .density_matrix
            .into_iter()
            .flatten()
            .zip(expected.into_iter().flatten())
        {
            assert!((actual.real - expected.real).abs() < 1e-12);
            assert!((actual.imaginary - expected.imaginary).abs() < 1e-12);
        }
        assert!((state.leakage - 0.4).abs() < 1e-12);
        assert!(project(&density, [&zero, &zero]).is_err());
    }
}
