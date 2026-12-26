// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::ClassicalFunction;

/// A classical declaration with a typed implementation for calls on the host.
pub struct HostFunction<F> {
    declaration: ClassicalFunction,
    implementation: F,
}

impl<F> HostFunction<F> {
    /// Attach a Rust implementation to a classical declaration.
    pub fn new(declaration: ClassicalFunction, implementation: F) -> Self {
        Self {
            declaration,
            implementation,
        }
    }

    /// The signature and link used when referring to the function in a kernel.
    pub fn declaration(&self) -> &ClassicalFunction {
        &self.declaration
    }

    /// Run the host implementation immediately and return its ready answer.
    pub fn submit<Args, R>(&self, arguments: Args) -> HostAnswer<R>
    where
        F: Fn(Args) -> R,
    {
        HostAnswer((self.implementation)(arguments))
    }
}

/// The completed answer of a classical function submitted on the host.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostAnswer<R>(R);

impl<R> HostAnswer<R> {
    /// A host submission has completed by the time it returns.
    pub const fn done(&self) -> bool {
        true
    }

    /// Borrow the result of the completed call.
    pub const fn result(&self) -> &R {
        &self.0
    }

    /// Return the in-time flag and value in the shape of a timed kernel call.
    pub const fn timed_result(&self) -> (bool, &R) {
        (true, &self.0)
    }

    /// Take ownership of the completed call's result.
    pub fn into_result(self) -> R {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn host_submit_completes_once_before_the_answer_is_read() {
        let calls = Cell::new(0);
        let declaration = ClassicalFunction::new("host_counter", 50.0);
        let function = HostFunction::new(declaration, |increment: usize| {
            calls.set(calls.get() + 1);
            vec![increment]
        });
        let answer = function.submit(7);
        assert_eq!(calls.get(), 1);
        assert!(answer.done());
        assert_eq!(answer.result(), &[7]);
        assert_eq!(answer.timed_result(), (true, &vec![7]));
        assert_eq!(answer.into_result(), vec![7]);
        assert_eq!(calls.get(), 1);
        assert_eq!(function.declaration().name, "host_counter");
    }
}
