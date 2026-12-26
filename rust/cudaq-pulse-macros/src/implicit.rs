// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use proc_macro2::Span;
use quote::format_ident;
use syn::{
    Block, Expr, ExprCall, FnArg, Ident, Item, ItemFn, Lifetime, ReturnType, parse_quote,
    parse_quote_spanned,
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
    let span = name.span();
    function.block = parse_quote_spanned! {span=> {
        ::cudaq_pulse::Kernel::new(::core::stringify!(#name), #target, move |#builder| -> #output #recorded)
    }};
    function
        .sig
        .generics
        .params
        .insert(0, parse_quote!(#lifetime));
    let target_argument: FnArg = parse_quote!(#target: &#lifetime ::cudaq_pulse::Target);
    function.sig.inputs.insert(0, target_argument);
    function.sig.output =
        parse_quote!(-> ::cudaq_pulse::BuildResult<::cudaq_pulse::Kernel<#lifetime>>);
}

pub(super) fn lower_calls(body: &mut Block, builder: &Ident) {
    Operations {
        builder,
        lowered: 0,
    }
    .visit_block_mut(body);
}

struct Operations<'a> {
    builder: &'a Ident,
    lowered: usize,
}

impl VisitMut for Operations<'_> {
    fn visit_expr_mut(&mut self, expression: &mut Expr) {
        if matches!(expression, Expr::Closure(_) | Expr::Async(_)) {
            return;
        }
        let before = self.lowered;
        visit_mut::visit_expr_mut(self, expression);
        let Expr::Call(call) = expression else {
            return;
        };
        let Expr::Path(path) = call.func.as_ref() else {
            return;
        };
        let Some(name) = path.path.get_ident().filter(|_| path.qself.is_none()) else {
            return;
        };
        let builder = self.builder;
        let span = name.span();
        let args = &call.args;
        let attrs = &call.attrs;
        let operation = name.to_string();
        let method = match operation.as_str() {
            "block" | "repeat" => {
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
                    (|#line: &::cudaq_pulse::#line_type, #(#params,)* #nested: &::cudaq_pulse::KernelBuilder<'_>|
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
            | "broadcast_drive_line"
            | "call"
            | "compare_classical"
            | "cosine"
            | "coupling_line"
            | "coupling_line_with_placement"
            | "coupling_tone"
            | "custom"
            | "custom_samples"
            | "custom_samples_at_rate"
            | "declare_classical"
            | "derivative"
            | "drag"
            | "drive"
            | "drive_calibrated"
            | "drive_calibrated_with_tone"
            | "drive_coupling"
            | "drive_coupling_with_tone"
            | "drive_line"
            | "drive_line_named"
            | "drive_with_tone"
            | "enable_unit_warnings"
            | "expectation"
            | "gaussian"
            | "gaussian_square"
            | "leave_if"
            | "limit_cycles"
            | "move_line"
            | "move_qudits"
            | "name_line"
            | "name_tone"
            | "named_custom"
            | "probe"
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
            | "shift_frequency"
            | "shift_phase"
            | "square"
            | "square_complex"
            | "submit_classical"
            | "sync"
            | "tanh_ramp"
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
                (|#(#params,)* #nested: &mut ::cudaq_pulse::KernelBuilder<'_>|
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
