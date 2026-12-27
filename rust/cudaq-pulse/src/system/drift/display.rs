// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt::{self, Display};

use super::{
    ConstantRate, DriftLaw, DriftedSystem, LogWalk, OrnsteinUhlenbeck, ParameterDrift, RandomWalk,
    Telegraph,
};
use crate::{
    Time,
    formatting::{PythonFloat, PythonOption},
};

impl Display for Telegraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        telegraph(f, self.low_fraction(), self.dwell_time())
    }
}

impl Display for OrnsteinUhlenbeck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        mean_reverting(
            f,
            "OrnsteinUhlenbeck",
            self.sigma(),
            self.correlation_time(),
        )
    }
}

impl Display for RandomWalk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        periodic(f, "RandomWalk", self.sigma(), self.per())
    }
}

impl Display for LogWalk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        periodic(f, "LogWalk", self.sigma(), self.per())
    }
}

impl Display for ConstantRate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        periodic(f, "ConstantRate", self.sigma(), self.per())
    }
}

impl Display for DriftLaw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OrnsteinUhlenbeck {
                sigma,
                correlation_time,
            } => mean_reverting(f, "OrnsteinUhlenbeck", *sigma, correlation_time),
            Self::RelativeOrnsteinUhlenbeck {
                sigma,
                correlation_time,
            } => mean_reverting(f, "RelativeOrnsteinUhlenbeck", *sigma, correlation_time),
            Self::Telegraph {
                low_fraction,
                dwell,
            } => telegraph(f, *low_fraction, dwell),
            Self::RandomWalk { sigma, per } => periodic(f, "RandomWalk", *sigma, per),
            Self::LogWalk { sigma, per } => periodic(f, "LogWalk", *sigma, per),
            Self::ConstantRate { sigma, per } => periodic(f, "ConstantRate", *sigma, per),
        }
    }
}

impl Display for ParameterDrift {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ParameterDrift(frequency={}, t1={}, amplitude={})",
            PythonOption(self.frequency()),
            PythonOption(self.t1()),
            PythonOption(self.amplitude())
        )
    }
}

impl Display for DriftedSystem<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let system = self.calibrated();
        let count = system.layout().len();
        let units = if count == 1 { "qudit" } else { "qudits" };
        write!(
            f,
            "<QuantumSystem {} ({count} {units}) at drift age {}>",
            system.name(),
            self.age()
        )
    }
}

fn mean_reverting(f: &mut fmt::Formatter<'_>, name: &str, sigma: f64, time: &Time) -> fmt::Result {
    write!(
        f,
        "{name}(sigma={}, correlation_time={time})",
        PythonFloat(sigma)
    )
}

fn telegraph(f: &mut fmt::Formatter<'_>, fraction: f64, dwell: &Time) -> fmt::Result {
    write!(
        f,
        "Telegraph(low_fraction={}, dwell_time={dwell})",
        PythonFloat(fraction)
    )
}

fn periodic(f: &mut fmt::Formatter<'_>, name: &str, sigma: f64, per: &Time) -> fmt::Result {
    write!(f, "{name}(sigma={}, per={per})", PythonFloat(sigma))
}
