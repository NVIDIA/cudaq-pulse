// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    BuildError, BuildResult, DriveLine, KernelBuilder, LineKind, Measurement, ReadoutLine, Tone,
};
use crate::{DriveCalibration, Gate, GateCalibration, ReadoutCalibration, units::Time};

impl DriveLine {
    /// Fetch this carrier's resolved gate on the selected transition.
    pub fn calibration(
        &self,
        builder: &KernelBuilder<'_>,
        gate: Gate,
        transition: [i64; 2],
    ) -> BuildResult<DriveCalibration> {
        let LineKind::Qudit(carrier, ..) = builder.line_state(self.0)?.kind else {
            unreachable!("drive line carrier");
        };
        let calibration = builder
            .target
            .and_then(|target| target.gate_calibration(carrier, gate, transition));
        match calibration {
            Some(GateCalibration::Drag(pulse)) => Ok(DriveCalibration::Drag(pulse)),
            Some(GateCalibration::VirtualZ { phase_rad }) => {
                Ok(DriveCalibration::VirtualZ { phase_rad })
            }
            _ => Err(BuildError::Calibration(
                "the target does not publish this drive calibration",
            )),
        }
    }
}

impl ReadoutLine {
    /// Fetch this carrier's published readout calibration.
    pub fn calibration(
        &self,
        builder: &KernelBuilder<'_>,
        transition: [i64; 2],
    ) -> BuildResult<ReadoutCalibration> {
        let LineKind::Qudit(carrier, ..) = builder.line_state(self.0)?.kind else {
            unreachable!("readout line carrier");
        };
        let calibration = builder
            .target
            .and_then(|target| target.gate_calibration(carrier, Gate::Readout, transition));
        match calibration {
            Some(GateCalibration::Readout(pulse)) => Ok(pulse),
            _ => Err(BuildError::Calibration(
                "the target does not publish this readout calibration",
            )),
        }
    }
}

impl KernelBuilder<'_> {
    /// Apply the drive calibration using the line's default tone.
    #[track_caller]
    pub fn drive_calibrated(
        &mut self,
        line: &mut DriveLine,
        calibration: DriveCalibration,
    ) -> BuildResult<()> {
        let tone = line.tone();
        self.drive_calibrated_with_tone(line, calibration, tone)
    }

    /// Play the calibrated DRAG waveform or apply the calibrated phase shift on the supplied tone.
    #[track_caller]
    pub fn drive_calibrated_with_tone(
        &mut self,
        line: &mut DriveLine,
        calibration: DriveCalibration,
        tone: Tone,
    ) -> BuildResult<()> {
        self.line_state(line.0)?;
        self.tone_id(tone)?;
        match calibration {
            DriveCalibration::Drag(pulse) => {
                let duration = Time::from_nanoseconds(pulse.duration_ns)?;
                let sigma = Time::from_nanoseconds(pulse.sigma_ns)?;
                let beta = Time::from_nanoseconds(pulse.beta_ns)?;
                let mut waveform = self.drag(duration.clone(), pulse.amplitude, sigma, beta)?;
                if let Some([real, imaginary]) = pulse.phase_rotation {
                    let weight = self.square_complex(duration, real, imaginary)?;
                    waveform = self.wf_mul(waveform, weight)?;
                }
                self.drive_with_tone(line, waveform, tone)
            }
            DriveCalibration::VirtualZ { phase_rad } => self.shift_phase(tone, phase_rad),
        }
    }

    /// Play the calibrated readout pulse on the line's default tone and return its measurement.
    ///
    /// # Errors
    ///
    /// Returns an error when the calibration has no pulse duration or its waveform is invalid.
    #[track_caller]
    pub fn readout_calibrated(
        &mut self,
        line: &mut ReadoutLine,
        calibration: ReadoutCalibration,
    ) -> BuildResult<Measurement> {
        self.line_state(line.0)?;
        let Some(duration_ns) = calibration.duration_ns else {
            return Err(BuildError::Calibration(
                "the readout calibration has no duration",
            ));
        };
        let duration = Time::from_nanoseconds(duration_ns)?;
        let amplitude = calibration.amplitude.unwrap_or(1.0);
        let waveform = if let Some(sigma_ns) = calibration.sigma_ns.filter(|sigma| *sigma != 0.0) {
            let sigma = Time::from_nanoseconds(sigma_ns)?;
            let width = Time::from_nanoseconds((duration_ns - 4.0 * sigma_ns).max(0.0))?;
            self.gaussian_square(duration, amplitude, sigma, width)?
        } else {
            self.square(duration, amplitude)?
        };
        self.readout(line, waveform)
    }
}
