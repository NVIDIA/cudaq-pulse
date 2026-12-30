// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::marker::PhantomData;

use super::{HostAnswer, HostFunction, set_fixed_signature};
use crate::{BuildError, BuildResult, ClassicalFunction, Error, wire::Value};

/// An array whose element count is part of its Rust type.
pub type Length<T, const N: usize> = [T; N];

/// A fixed host signature made from supported wire scalars and arrays.
///
/// A pair supplies its fields in order, and pairs can be nested. Use `()`
/// for an empty argument or result list. Each array is one wire field,
/// including `Length<bool, N>` for packed bits.
pub trait FixedHostFields: fields::Fields {}

impl<T: fields::Fields> FixedHostFields for T {}

/// A host function with a wire signature derived from its Rust argument and result types.
pub struct FixedHostFunction<F, Args, R> {
    function: HostFunction<F>,
    signature: PhantomData<fn(Args) -> R>,
}

impl<F> HostFunction<F> {
    /// Declare a typed host callback with fixed wire field widths.
    ///
    /// A declaration with an existing signature must agree with the callback.
    /// Use its declaration to submit from a kernel and its wire handler to
    /// register the implementation for simulation or emulation.
    ///
    /// A runtime argument may change what an answer contains. Its result
    /// type still has to specify the number of wire elements.
    ///
    /// ```compile_fail,E0277
    /// # // parity: variable_result
    /// use cudaq_pulse::{ClassicalFunction, classical::HostFunction};
    ///
    /// let _ = HostFunction::fixed(ClassicalFunction::new("variable", 20.0),
    ///     |count: i64| vec![true; count as usize]);
    /// ```
    ///
    /// ```
    /// use cudaq_pulse::{ClassicalFunction, classical::{HostFunction, Length}};
    ///
    /// let prefix = HostFunction::fixed(ClassicalFunction::new("prefix", 20.0),
    ///     |count: i64| -> Length<bool, 4> {
    ///         std::array::from_fn(|index| (index as i64) < count)
    ///     })?;
    /// assert_eq!(prefix.submit(2).into_result(), [true, true, false, false]);
    /// # Ok::<(), cudaq_pulse::BuildError>(())
    /// ```
    #[doc = include_str!("../../python_links/classical/HostFunction/fixed.md")]
    pub fn fixed<Args, R>(
        mut declaration: ClassicalFunction,
        implementation: F,
    ) -> BuildResult<FixedHostFunction<F, Args, R>>
    where
        Args: FixedHostFields,
        R: FixedHostFields,
        F: Fn(Args) -> R,
    {
        let mut args = Vec::new();
        let mut results = Vec::new();
        Args::declare(&mut args);
        R::declare(&mut results);
        if args.iter().chain(&results).any(|&field| {
            let count = field.count();
            count == 0 || u32::try_from(count).is_err()
        }) {
            return Err(BuildError::InvalidInput(
                "fixed field lengths must be positive and fit in u32",
            ));
        }
        set_fixed_signature(
            &mut declaration,
            args,
            results,
            "classical declaration does not match the fixed host signature",
        )?;
        Ok(FixedHostFunction {
            function: Self::new(declaration, implementation),
            signature: PhantomData,
        })
    }
}

impl<F, Args, R> FixedHostFunction<F, Args, R>
where
    Args: FixedHostFields,
    R: FixedHostFields,
    F: Fn(Args) -> R,
{
    /// The fixed wire signature and link to use when recording a kernel call.
    pub fn declaration(&self) -> &ClassicalFunction {
        self.function.declaration()
    }

    /// Run the typed host implementation immediately.
    pub fn submit(&self, arguments: Args) -> HostAnswer<R> {
        self.function.submit(arguments)
    }

    /// Adapt the callback to fields decoded with the declared wire signature.
    pub fn wire_handler(&self) -> impl Fn(&[Value]) -> Result<Vec<Value>, Error> + '_ {
        |values| {
            let mut values = values.iter();
            let arguments = Args::read(&mut values)?;
            if values.next().is_some() {
                return Err(Error::InvalidWireInput(
                    "field count does not match the fixed host signature",
                ));
            }
            let mut results = Vec::new();
            self.submit(arguments).into_result().write(&mut results);
            Ok(results)
        }
    }
}

pub(super) fn read_bits<const N: usize>(bits: &[u8]) -> Result<Length<bool, N>, Error> {
    let bits: &[u8; N] = bits
        .try_into()
        .map_err(|_| Error::InvalidWireInput("bit field width does not match the declaration"))?;
    if bits.iter().any(|&bit| bit > 1) {
        return Err(Error::InvalidWireInput(
            "bit field contains a value above one",
        ));
    }
    Ok(bits.map(|bit| bit != 0))
}

pub(super) fn write_bits<const N: usize>(bits: Length<bool, N>) -> Value {
    Value::U8(bits.into_iter().map(u8::from).collect())
}

mod fields {
    use std::slice::Iter;

    use crate::{ClassicalType, Error, wire::Value};

    use super::{read_bits, write_bits};

    pub trait Fields: Sized {
        fn declare(types: &mut Vec<ClassicalType>);
        fn read(values: &mut Iter<'_, Value>) -> Result<Self, Error>;
        fn write(self, values: &mut Vec<Value>);
    }

    fn field_shape() -> Error {
        Error::InvalidWireInput("field type or length does not match the fixed host signature")
    }

    impl Fields for () {
        fn declare(_: &mut Vec<ClassicalType>) {}

        fn read(_: &mut Iter<'_, Value>) -> Result<Self, Error> {
            Ok(())
        }

        fn write(self, _: &mut Vec<Value>) {}
    }

    impl<A: Fields, B: Fields> Fields for (A, B) {
        fn declare(types: &mut Vec<ClassicalType>) {
            A::declare(types);
            B::declare(types);
        }

        fn read(values: &mut Iter<'_, Value>) -> Result<Self, Error> {
            Ok((A::read(values)?, B::read(values)?))
        }

        fn write(self, values: &mut Vec<Value>) {
            self.0.write(values);
            self.1.write(values);
        }
    }

    impl<const N: usize> Fields for [bool; N] {
        fn declare(types: &mut Vec<ClassicalType>) {
            types.push(ClassicalType::Bits(N));
        }

        fn read(values: &mut Iter<'_, Value>) -> Result<Self, Error> {
            let Some(Value::U8(bits)) = values.next() else {
                return Err(field_shape());
            };
            read_bits(bits)
        }

        fn write(self, values: &mut Vec<Value>) {
            values.push(write_bits(self));
        }
    }

    macro_rules! scalar_field {
        ($ty:ty, $kind:ident) => {
            impl Fields for $ty {
                fn declare(types: &mut Vec<ClassicalType>) {
                    types.push(ClassicalType::$kind);
                }

                fn read(values: &mut Iter<'_, Value>) -> Result<Self, Error> {
                    let Some(Value::$kind(field)) = values.next() else {
                        return Err(field_shape());
                    };
                    let [scalar] = field.as_slice() else {
                        return Err(field_shape());
                    };
                    Ok(*scalar)
                }

                fn write(self, values: &mut Vec<Value>) {
                    values.push(Value::$kind(vec![self]));
                }
            }
        };
    }

    macro_rules! array_field {
        ($ty:ty, $scalar:ident, $array:ident) => {
            impl<const N: usize> Fields for [$ty; N] {
                fn declare(types: &mut Vec<ClassicalType>) {
                    types.push(ClassicalType::$array(N));
                }

                fn read(values: &mut Iter<'_, Value>) -> Result<Self, Error> {
                    let Some(Value::$scalar(field)) = values.next() else {
                        return Err(field_shape());
                    };
                    field.as_slice().try_into().map_err(|_| field_shape())
                }

                fn write(self, values: &mut Vec<Value>) {
                    values.push(Value::$scalar(self.into()));
                }
            }
        };
    }

    scalar_field!(u8, U8);
    scalar_field!(i32, I32);
    scalar_field!(i64, I64);
    scalar_field!(f32, F32);
    scalar_field!(f64, F64);
    array_field!(u8, U8, U8Array);
    array_field!(i32, I32, I32Array);
    array_field!(f32, F32, F32Array);
    array_field!(f64, F64, F64Array);
}
