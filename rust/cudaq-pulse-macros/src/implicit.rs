// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use proc_macro2::Span;
use quote::format_ident;
use syn::{
    Attribute, Block, Expr, ExprCall, ExprPath, FnArg, GenericArgument, Ident, Item, ItemFn,
    Lifetime, LitStr, Macro, PathArguments, ReturnType, Stmt, Type,
    ext::IdentExt,
    parse_quote, parse_quote_spanned,
    spanned::Spanned,
    visit_mut::{self, VisitMut},
};

pub(super) fn wrap(function: &mut ItemFn, builder: &Ident) {
    let target = Ident::new("__pulse_target", Span::mixed_site());
    let lifetime = (0..)
        .map(|index| Lifetime::new(&format!("'__pulse_target_{index}"), Span::mixed_site()))
        .find(|name| {
            function
                .sig
                .generics
                .lifetimes()
                .all(|existing| existing.lifetime.ident != name.ident)
        })
        .expect("a function has finitely many lifetime parameters");
    let name = &function.sig.ident;
    let body = &function.block;
    let (output, recorded) = match &function.sig.output {
        ReturnType::Default => (
            parse_quote!(::cudaq_pulse::BuildResult<()>),
            parse_quote!({ let () = #body; ::core::result::Result::Ok(()) }),
        ),
        ReturnType::Type(_, ty) => (ty.as_ref().clone(), body.as_ref().clone()),
    };
    let (record, kernel_type) = match returned_type(&function.sig.output) {
        Some(value) => (
            quote::quote!(::cudaq_pulse::__rt::record_returning),
            quote::quote!(::cudaq_pulse::ReturningKernel<#lifetime, #value>),
        ),
        None => (
            quote::quote!(::cudaq_pulse::__rt::record),
            quote::quote!(::cudaq_pulse::Kernel<#lifetime>),
        ),
    };
    let span = name.span();
    function.block = parse_quote_spanned! {span=> {
        #record(::core::stringify!(#name), #target, move |#builder| -> #output #recorded)
    }};
    function
        .sig
        .generics
        .params
        .insert(0, parse_quote!(#lifetime));
    let target_argument: FnArg = parse_quote!(#target: &#lifetime ::cudaq_pulse::Target);
    function.sig.inputs.insert(0, target_argument);
    function.sig.output = parse_quote!(-> ::cudaq_pulse::BuildResult<#kernel_type>);
}

fn returned_type(output: &ReturnType) -> Option<&Type> {
    let ReturnType::Type(_, output) = output else {
        return None;
    };
    let Type::Path(path) = output.as_ref() else {
        return None;
    };
    let result = path.path.segments.last()?;
    if result.ident != "BuildResult" && result.ident != "Result" {
        return None;
    }
    let PathArguments::AngleBracketed(arguments) = &result.arguments else {
        return None;
    };
    let GenericArgument::Type(value) = arguments.args.first()? else {
        return None;
    };
    (!matches!(value, Type::Tuple(tuple) if tuple.elems.is_empty())).then_some(value)
}

pub(super) fn lower_calls(body: &mut Block, builder: &Ident) {
    Operations {
        builder,
        lowered: 0,
    }
    .visit_block_mut(body);
}

pub(super) fn wrap_helper(function: &mut ItemFn, builder: &Ident) {
    let recorder: FnArg = parse_quote!(#builder: &mut ::cudaq_pulse::__rt::Recorder<'_>);
    if function.sig.receiver().is_some() {
        // Let nested pulse operations finish before the method borrows the recorder.
        function.sig.inputs.push(recorder);
    } else {
        function.sig.inputs.insert(0, recorder);
    }
    if matches!(function.sig.output, ReturnType::Default) {
        let body = &function.block;
        function.block = parse_quote!({
            let () = #body;
            ::core::result::Result::Ok(())
        });
        function.sig.output = parse_quote!(-> ::cudaq_pulse::BuildResult<()>);
    }
}

struct Operations<'a> {
    builder: &'a Ident,
    lowered: usize,
}

impl Operations<'_> {
    fn lower_static_value(&mut self, call: &ExprCall, path: &ExprPath) -> Option<Expr> {
        let mut segments = path.path.segments.iter().rev();
        let method = segments
            .next()
            .filter(|entry| entry.ident == "static_value")?;
        segments.next().filter(|entry| entry.ident == "Param")?;

        let mut args = call.args.iter();
        let (value, operation) = match (args.next(), args.next(), args.next()) {
            (Some(Expr::Path(value)), Some(operation), None) => (value, operation),
            _ => {
                let error = syn::Error::new_spanned(
                    call,
                    "Param::static_value needs a named float argument and an operation",
                )
                .into_compile_error();
                return Some(parse_quote!({ #error }));
            }
        };
        let Some(name) = value.path.get_ident().filter(|_| value.qself.is_none()) else {
            let error = syn::Error::new_spanned(
                value,
                "Param::static_value expects the name of a host float argument",
            )
            .into_compile_error();
            return Some(parse_quote!({ #error }));
        };

        self.lowered += 1;
        // Use Rust name resolution to verify the authored Param type.
        let mut owner = path.path.clone();
        owner.segments.pop();
        owner.segments.pop_punct();
        let arguments = &mut owner
            .segments
            .last_mut()
            .expect("the Param segment")
            .arguments;
        if matches!(arguments, PathArguments::None) {
            *arguments = PathArguments::AngleBracketed(parse_quote!(<::core::primitive::f64>));
        }
        let parameter = LitStr::new(&name.unraw().to_string(), name.span());
        let recorder = self.builder;
        let attrs = &call.attrs;
        Some(parse_quote_spanned! {method.ident.span()=> #(#attrs)* {
            let _: ::core::marker::PhantomData<::cudaq_pulse::Param<::core::primitive::f64>> =
                ::core::marker::PhantomData::<#owner>;
            ::cudaq_pulse::__rt::static_value(#value, #parameter, #operation, #recorder)
        }})
    }

    fn lower_inline(&self, call: &ExprCall, before: usize) -> Expr {
        let builder = self.builder;
        let span = call.func.span();
        let mut outer_arguments = call.args.iter();
        let helper = match (outer_arguments.next(), outer_arguments.next()) {
            (Some(Expr::Call(helper)), None) => helper,
            (Some(Expr::MethodCall(method)), None) => {
                let mut method = method.clone();
                method.attrs.splice(0..0, call.attrs.iter().cloned());
                method.args.push(parse_quote_spanned!(span=> #builder));
                return Expr::MethodCall(method);
            }
            _ => {
                let error = syn::Error::new_spanned(
                    call,
                    "inline needs a call to a function or method annotated with #[kernel(helper)]",
                )
                .into_compile_error();
                return parse_quote!({ #error });
            }
        };
        let function = &helper.func;
        let arguments = &helper.args;
        let attrs = call.attrs.iter().chain(&helper.attrs);
        if self.lowered == before {
            let values = arguments.iter();
            return parse_quote_spanned! {span=> #(#attrs)* #function(#builder, #(#values),*) };
        }
        // The typed closure reborrows mutable arguments and evaluates nested
        // pulse operations before lending the recorder to the helper.
        let parameters: Vec<_> = (0..arguments.len())
            .map(|index| format_ident!("__pulse_helper_arg_{index}", span = Span::mixed_site()))
            .collect();
        let invoke = Ident::new("__pulse_invoke_helper", Span::mixed_site());
        let recorder = Ident::new("__pulse_helper_recorder", Span::mixed_site());
        let values = arguments.iter();
        parse_quote_spanned! {span=> #(#attrs)*
            {
                let #invoke = |#(#parameters,)* #recorder: &mut ::cudaq_pulse::__rt::Recorder<'_>|
                    #function(#recorder, #(#parameters),*);
                #invoke(#(#values,)* #builder)
            }
        }
    }

    fn lower_assertion(&mut self, mac: &Macro, attrs: &[Attribute]) -> Option<Expr> {
        if !mac.path.is_ident("assert") {
            return None;
        }
        self.lowered += 1;
        let builder = self.builder;
        let args = &mac.tokens;
        Some(parse_quote_spanned! {mac.path.span()=> #(#attrs)* {
            ::cudaq_pulse::ensure!(#builder, #args)?;
        }})
    }
}

impl VisitMut for Operations<'_> {
    fn visit_stmt_mut(&mut self, statement: &mut Stmt) {
        let lowered = match statement {
            Stmt::Macro(mac) => self
                .lower_assertion(&mac.mac, &mac.attrs)
                .map(|assertion| Stmt::Expr(assertion, mac.semi_token)),
            _ => None,
        };
        if let Some(lowered) = lowered {
            *statement = lowered;
            return;
        }
        visit_mut::visit_stmt_mut(self, statement);
    }

    fn visit_expr_mut(&mut self, expression: &mut Expr) {
        if matches!(expression, Expr::Closure(_) | Expr::Async(_)) {
            return;
        }
        let assertion = match expression {
            Expr::Macro(mac) => self.lower_assertion(&mac.mac, &mac.attrs),
            _ => None,
        };
        if let Some(assertion) = assertion {
            *expression = assertion;
            return;
        }
        let before = self.lowered;
        visit_mut::visit_expr_mut(self, expression);
        if matches!(expression, Expr::If(branch) if super::lowers_value_branch(branch)) {
            // The control-flow pass will borrow the recorder to choose the value.
            self.lowered += 1;
            return;
        }
        let Expr::Call(call) = expression else {
            return;
        };
        let Expr::Path(path) = call.func.as_ref() else {
            return;
        };
        let Some(name) = path.path.get_ident().filter(|_| path.qself.is_none()) else {
            if path.qself.is_none()
                && let Some(static_value) = self.lower_static_value(call, path)
            {
                *expression = static_value;
            }
            return;
        };
        let builder = self.builder;
        let span = name.span();
        let args = &call.args;
        let attrs = &call.attrs;
        let operation = name.to_string();
        let method = match operation.as_str() {
            "inline" => {
                *expression = self.lower_inline(call, before);
                self.lowered += 1;
                return;
            }
            "qec_enqueue_syndromes"
            | "qec_enqueue_syndromes_mapped"
            | "qec_get_corrections"
            | "qec_get_corrections_with_latency"
            | "qec_get_logical_measurements"
            | "qec_reset_decoder" => {
                let function = Ident::new(operation.trim_start_matches("qec_"), span);
                let call = parse_quote_spanned! {span=> #(#attrs)*
                    inline(::cudaq_pulse::__rt::qec::#function(#args))
                };
                *expression = self.lower_inline(&call, before);
                self.lowered += 1;
                return;
            }
            "block" | "repeat" | "repeat_measurement" | "repeat_condition" => {
                // The control-flow visitor lowers scoped bodies after
                // rewriting their bare operations.
                self.lowered += 1;
                return;
            }
            "get_drive_line" => Ident::new("drive_line", span),
            "get_readout_line" => Ident::new("readout_line", span),
            "get_coupling_line" => Ident::new("coupling_line", span),
            "drive_calibration" | "readout_calibration" => {
                let Some(receiver) = args.first() else { return };
                let rest = args.iter().skip(1);
                let line_type = if operation == "drive_calibration" {
                    Ident::new("DriveLine", span)
                } else {
                    Ident::new("ReadoutLine", span)
                };
                let line = Ident::new("__pulse_calibration_line", Span::mixed_site());
                let nested = Ident::new("__pulse_calibration_builder", Span::mixed_site());
                let params: Vec<_> = (1..args.len())
                    .map(|index| format_ident!("__pulse_arg_{index}", span = Span::mixed_site()))
                    .collect();
                *expression = parse_quote_spanned! {span=> #(#attrs)*
                    (|#line: &::cudaq_pulse::#line_type, #(#params,)* #nested: &::cudaq_pulse::__rt::Recorder<'_>|
                        #line.calibration(#nested, #(#params),*)) (#receiver, #(#rest,)* &*#builder)
                };
                self.lowered += 1;
                return;
            }
            "sync" if args.len() > 1 && self.lowered == before => {
                let lines = args.iter();
                *expression = parse_quote_spanned! {span=> #(#attrs)* #builder.sync(&mut [#((#lines).into()),*]) };
                self.lowered += 1;
                return;
            }
            "acquire"
            | "acquire_with_level_expressions"
            | "area_pulse"
            | "area_pulse_for_qudit"
            | "area_pulse_with_tone"
            | "bound_qudit"
            | "broadcast_drive_line"
            | "call"
            | "compare_classical"
            | "cosine"
            | "coupling_line"
            | "coupling_line_with_placement"
            | "coupling_tone"
            | "custom"
            | "custom_area"
            | "custom_samples"
            | "custom_samples_area"
            | "custom_samples_at_rate"
            | "declare_classical"
            | "derivative"
            | "drag"
            | "drag_area_auto"
            | "drag_area_with_shape"
            | "drive"
            | "drive_calibrated"
            | "drive_calibrated_with_tone"
            | "drive_coupling"
            | "drive_coupling_with_tone"
            | "drive_gaussian_area"
            | "drive_gaussian_area_with_ceiling"
            | "drive_line"
            | "drive_line_named"
            | "drive_with_tone"
            | "enable_unit_warnings"
            | "expectation"
            | "gaussian"
            | "gaussian_area_auto"
            | "gaussian_area_with_sigma"
            | "gaussian_square"
            | "gaussian_square_area"
            | "gaussian_square_area_with_shape"
            | "is_set"
            | "leave_if"
            | "limit_cycles"
            | "move_line"
            | "move_qudits"
            | "name_line"
            | "name_tone"
            | "named_custom"
            | "probe"
            | "probe_with_tone"
            | "qudit"
            | "readout"
            | "readout_calibrated"
            | "readout_line"
            | "readout_with_tone"
            | "record_site"
            | "round_duration"
            | "round_period"
            | "round_period_at"
            | "runtime_qudit"
            | "select_waveform"
            | "set_frequency"
            | "set_phase"
            | "shaped_area_pulse"
            | "shift_frequency"
            | "shift_phase"
            | "square"
            | "square_complex"
            | "submit_classical"
            | "sync"
            | "tanh_ramp"
            | "tanh_ramp_area_with_sigma"
            | "tone"
            | "transition_tone"
            | "variable_wait"
            | "wait"
            | "wait_classical"
            | "wf_add"
            | "wf_mul"
            | "wf_neg"
            | "wf_scale"
            | "wf_scale_complex"
            | "wf_sub" => name.clone(),
            _ => return,
        };
        *expression = if self.lowered == before {
            parse_quote_spanned! {span=> #(#attrs)* #builder.#method(#args) }
        } else {
            // Evaluate arguments before borrowing the builder for the outer operation.
            // Using a typed call preserves the method's ordinary argument coercions.
            let params: Vec<_> = (0..args.len())
                .map(|index| format_ident!("__pulse_arg_{index}", span = Span::mixed_site()))
                .collect();
            let nested = Ident::new("__pulse_op_builder", Span::mixed_site());
            let values = args.iter();
            parse_quote_spanned! {span=> #(#attrs)*
                (|#(#params,)* #nested: &mut ::cudaq_pulse::__rt::Recorder<'_>|
                    #nested.#method(#(#params),*)) (#(#values,)* #builder)
            }
        };
        self.lowered += 1;
    }

    fn visit_item_mut(&mut self, _: &mut Item) {}
}

pub(super) fn nested_method<'a>(call: &'a ExprCall, builder: &Ident) -> Option<&'a Ident> {
    let Expr::Paren(callee) = call.func.as_ref() else {
        return None;
    };
    let Expr::Closure(closure) = callee.expr.as_ref() else {
        return None;
    };
    let Expr::MethodCall(method) = closure.body.as_ref() else {
        return None;
    };
    let Expr::Path(receiver) = method.receiver.as_ref() else {
        return None;
    };
    if receiver.path.is_ident("__pulse_op_builder")
        && matches!(call.args.last(), Some(Expr::Path(path)) if path.path.is_ident(builder))
    {
        Some(&method.method)
    } else {
        None
    }
}
