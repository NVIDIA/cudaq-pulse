// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Attribute macros for the CUDA-Q Pulse Rust frontend.

use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;
use syn::{
    Error, Expr, ExprForLoop, ExprIf, ExprMatch, Ident, ItemFn, ReturnType, Stmt,
    parse_macro_input, parse_quote_spanned,
    spanned::Spanned,
    visit_mut::{self, VisitMut},
};

mod component;
mod counted;
mod implicit;
mod joined;
mod operation_profile;
mod patterns;

/// Generate a measured variant of a fixed arithmetic callback for the frontend.
#[doc(hidden)]
#[proc_macro_attribute]
pub fn operation_profile(attribute: TokenStream, input: TokenStream) -> TokenStream {
    let name = parse_macro_input!(attribute as Ident);
    let function = parse_macro_input!(input as ItemFn);
    match operation_profile::expand(name, function) {
        Ok(output) => output.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Collect the named parts of a control-electronics instrument.
#[proc_macro_derive(Component)]
pub fn component(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as syn::DeriveInput);
    match component::expand(input) {
        Ok(output) => output.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Record a Rust kernel written with bare pulse operations.
/// A match statement on a chosen value accepts literals and `|` alternatives
/// followed by a wildcard arm.
#[proc_macro_attribute]
pub fn kernel(attribute: TokenStream, input: TokenStream) -> TokenStream {
    let mut function = parse_macro_input!(input as ItemFn);
    match expand(&mut function, &attribute.to_string()) {
        Ok(()) => quote!(#function).into(),
        Err(error) => error.into_compile_error().into(),
    }
}

fn expand(function: &mut ItemFn, option: &str) -> syn::Result<()> {
    if !matches!(option, "" | "implicit" | "helper") {
        return Err(Error::new_spanned(
            &function.sig.ident,
            "the kernel attribute takes no arguments, `helper`, or `implicit`",
        ));
    }
    if let Some(token) = function.sig.asyncness {
        return Err(Error::new(token.span, "pulse kernels cannot be async"));
    }
    if let Some(receiver) = function.sig.receiver().filter(|_| option != "helper") {
        return Err(Error::new_spanned(
            receiver,
            "only a pulse kernel helper can take a self receiver",
        ));
    }
    let builder = Ident::new("__pulse_builder", Span::mixed_site());
    implicit::lower_calls(&mut function.block, &builder);
    let unit_body = matches!(function.sig.output, ReturnType::Default);
    lower_body(&mut function.block, &builder, unit_body)?;
    if option == "helper" {
        implicit::wrap_helper(function, &builder);
    } else {
        implicit::wrap(function, &builder);
    }
    Ok(())
}

fn lower_body(body: &mut syn::Block, builder: &Ident, unit_body: bool) -> syn::Result<()> {
    let mut lower = Lower {
        builder,
        recorded_arm: false,
        error: None,
    };
    if unit_body {
        joined::join_local_bindings(&mut body.stmts);
        lower.visit_arm(body);
    } else {
        lower.visit_block_mut(body);
    }
    lower.error.map_or(Ok(()), Err)
}

struct Lower<'a> {
    builder: &'a Ident,
    recorded_arm: bool,
    error: Option<Error>,
}

impl Lower<'_> {
    fn refuse(&mut self, expression: &Expr, message: &str) {
        let error = Error::new(expression.span(), message);
        if let Some(previous) = &mut self.error {
            previous.combine(error);
        } else {
            self.error = Some(error);
        }
    }

    fn visit_arm(&mut self, block: &mut syn::Block) {
        for statement in &mut block.stmts {
            self.visit_stmt_mut(statement);
        }
    }

    fn timing_block(&mut self, expression: &mut Expr) {
        let Expr::Call(call) = expression else {
            unreachable!("timing block is a call");
        };
        let mut arguments = call.args.iter_mut();
        let (Some(policy), Some(name), Some(maximum), Some(Expr::Block(body)), None) = (
            arguments.next(),
            arguments.next(),
            arguments.next(),
            arguments.next(),
            arguments.next(),
        ) else {
            self.refuse(
                expression,
                "a pulse block needs a policy, a name, a maximum duration, and a block body",
            );
            return;
        };
        self.visit_expr_mut(policy);
        self.visit_expr_mut(name);
        self.visit_expr_mut(maximum);
        joined::join_local_bindings(&mut body.block.stmts);
        self.visit_arm(&mut body.block);

        let span = call.func.span();
        let builder = self.builder;
        let attrs = &call.attrs;
        *expression = parse_quote_spanned! {span=> #(#attrs)*
            ::cudaq_pulse::__rt::timing_block(#policy, #name, #maximum, |#builder| {
                let () = #body;
                ::core::result::Result::Ok(())
            }, #builder)
        };
    }

    fn repeat_block(&mut self, expression: &mut Expr, keeps_measurement: bool) {
        let Expr::Call(call) = expression else {
            unreachable!("an explicit pulse repeat is a call");
        };
        let mut arguments = call.args.iter_mut();
        let (Some(range), Some(option), Some(Expr::Block(body)), None) = (
            arguments.next(),
            arguments.next(),
            arguments.next(),
            arguments.next(),
        ) else {
            self.refuse(
                expression,
                if keeps_measurement {
                    "a measurement repeat needs a range, a name, and a block yielding a measurement"
                } else {
                    "a pulse repeat needs a range, a LoopMode, and a block body"
                },
            );
            return;
        };
        self.visit_expr_mut(range);
        self.visit_expr_mut(option);
        let span = call.func.span();
        let builder = self.builder;
        let attrs = &call.attrs;
        *expression = if keeps_measurement {
            self.visit_block_mut(&mut body.block);
            parse_quote_spanned! {span=> #(#attrs)*
                ::cudaq_pulse::__rt::repeat_measurement_with_result(#range, #option, |#builder| {
                    ::core::result::Result::Ok(#body)
                }, #builder)
            }
        } else {
            joined::join_local_bindings(&mut body.block.stmts);
            self.visit_arm(&mut body.block);
            parse_quote_spanned! {span=> #(#attrs)*
                ::cudaq_pulse::__rt::repeat_with_mode(#range, #option, |#builder| {
                    let () = #body;
                    ::core::result::Result::Ok(())
                }, #builder)
            }
        };
    }

    fn repeat_condition(&mut self, expression: &mut Expr) {
        let Expr::Call(call) = expression else {
            unreachable!("a pulse condition repeat is a call");
        };
        let mut arguments = call.args.iter_mut();
        let (Some(range), Some(name), Some(entering), Some(Expr::Block(body)), None) = (
            arguments.next(),
            arguments.next(),
            arguments.next(),
            arguments.next(),
            arguments.next(),
        ) else {
            self.refuse(
                expression,
                "a condition repeat needs a range, a name, an initial condition, and a block yielding a condition",
            );
            return;
        };
        self.visit_expr_mut(range);
        self.visit_expr_mut(name);
        self.visit_expr_mut(entering);
        self.visit_block_mut(&mut body.block);
        let span = call.func.span();
        let builder = self.builder;
        let attrs = &call.attrs;
        *expression = parse_quote_spanned! {span=> #(#attrs)*
            ::cudaq_pulse::__rt::repeat_condition(#range, #name, #entering, |#builder| {
                ::core::result::Result::Ok(#body)
            }, #builder)
        };
    }

    fn counted_loop(&mut self, loop_: &mut ExprForLoop) -> Option<Stmt> {
        let calls = counted::builder_calls(loop_, self.builder)?;
        let builder = self.builder;
        let range = &loop_.expr;
        let body = &loop_.body;
        let span = loop_.for_token.span;
        let temp = Ident::new("__pulse_range", Span::mixed_site());
        Some(parse_quote_spanned! {span=>
            {
                let #temp = #range;
                ::cudaq_pulse::__rt::repeat(#builder, #temp, #calls, |#builder| {
                    #body
                    ::core::result::Result::Ok(())
                })?;
            }
        })
    }

    fn measurement_exit_loop(&self, loop_: &ExprForLoop) -> Option<Stmt> {
        let exit = counted::measurement_exit(loop_, self.builder)?;
        let builder = self.builder;
        let measurement = &exit.measurement;
        let name = measurement.to_string();
        let mut recorded = loop_.clone();
        let span = loop_.for_token.span;
        let saved = Ident::new("__pulse_exit_measurement", Span::mixed_site());
        let outcome = if exit.on_false {
            quote!(False)
        } else {
            quote!(True)
        };
        recorded.body.stmts[exit.statement] = parse_quote_spanned! {span=>
            #builder.leave_if(#saved, ::cudaq_pulse::ExitWhen::#outcome, ::cudaq_pulse::LoopExit::Leave)?;
        };
        recorded.body.stmts.insert(
            exit.statement,
            parse_quote_spanned! {span=>
                let #saved = #measurement;
            },
        );
        counted::builder_calls(&recorded, builder)?;
        let statements = &recorded.body.stmts;
        let range = &recorded.expr;
        let temp = Ident::new("__pulse_range", Span::mixed_site());
        Some(parse_quote_spanned! {span=>
            {
                let #temp = #range;
                ::cudaq_pulse::__rt::repeat_measurement(#builder, #temp, #name, |#builder| {
                    #(#statements)*
                    ::core::result::Result::Ok(#saved)
                })?;
            }
        })
    }

    fn visit_value_branch(&mut self, expression: &mut Expr) {
        let Expr::If(branch) = expression else {
            unreachable!("value branch is an if expression");
        };
        self.visit_expr_mut(&mut branch.cond);
        let enclosing_arm = self.recorded_arm;
        self.recorded_arm = true;
        self.visit_block_mut(&mut branch.then_branch);
        let (_, other) = branch
            .else_branch
            .as_mut()
            .expect("value branch has an else");
        self.visit_expr_mut(other);
        self.recorded_arm = enclosing_arm;

        let span = branch.if_token.span;
        let builder = self.builder;
        let test = &branch.cond;
        let body = &branch.then_branch;
        let condition = Ident::new("__pulse_condition", Span::mixed_site());
        let taken = Ident::new("__pulse_taken", Span::mixed_site());
        *expression = parse_quote_spanned! {span=>
            {
                let #condition = #test;
                ::cudaq_pulse::__rt::choose(#builder, #condition, |#builder, #taken| {
                    let _ = &#builder;
                    ::core::result::Result::Ok(if #taken #body else #other)
                })?
            }
        };
    }

    fn match_statement(&mut self, expression: &mut ExprMatch) -> Option<Stmt> {
        let patterns = patterns::literal_arms(&expression.arms)?;
        self.visit_expr_mut(&mut expression.expr);
        let enclosing_arm = self.recorded_arm;
        self.recorded_arm = true;
        for arm in &mut expression.arms {
            self.visit_expr_mut(&mut arm.body);
        }
        self.recorded_arm = enclosing_arm;

        let span = expression.match_token.span;
        let builder = self.builder;
        let subject = &expression.expr;
        let value = Ident::new("__pulse_match_subject", Span::mixed_site());
        let index = Ident::new("__pulse_match_arm", Span::mixed_site());
        let arms = expression.arms.iter().enumerate().map(|(index, arm)| {
            let body = &arm.body;
            if index < patterns.len() {
                quote! { #index => { #body; } }
            } else {
                quote! { _ => { #body; } }
            }
        });
        Some(parse_quote_spanned! {span=>
            {
                let #value = &(#subject);
                ::cudaq_pulse::__rt::MatchSubject::match_(
                    #value, #builder, &[#(#patterns),*], |#builder, #index| {
                        let _ = &#builder;
                        match #index { #(#arms),* }
                        ::core::result::Result::Ok(())
                    }
                )?;
            }
        })
    }
}

fn lowers_value_branch(branch: &ExprIf) -> bool {
    branch.else_branch.is_some() && !has_let(&branch.cond) && !counted::has_loop_control(branch)
}

fn has_let(expression: &Expr) -> bool {
    match expression {
        Expr::Let(_) => true,
        Expr::Binary(expression) => has_let(&expression.left) || has_let(&expression.right),
        Expr::Group(expression) => has_let(&expression.expr),
        Expr::Paren(expression) => has_let(&expression.expr),
        _ => false,
    }
}

impl VisitMut for Lower<'_> {
    fn visit_stmt_mut(&mut self, statement: &mut Stmt) {
        if let Stmt::Expr(Expr::Match(expression), _) = statement {
            if let Some(lowered) = self.match_statement(expression) {
                *statement = lowered;
                return;
            }
        }
        if let Stmt::Expr(Expr::ForLoop(loop_), _) = statement {
            if let Some(lowered) = self
                .measurement_exit_loop(loop_)
                .or_else(|| self.counted_loop(loop_))
            {
                *statement = lowered;
                return;
            }
        }
        let Stmt::Expr(Expr::If(branch), _) = statement else {
            visit_mut::visit_stmt_mut(self, statement);
            return;
        };
        if has_let(&branch.cond) || counted::has_loop_control(branch) {
            visit_mut::visit_stmt_mut(self, statement);
            return;
        }
        self.visit_expr_mut(&mut branch.cond);
        let enclosing_arm = self.recorded_arm;
        self.recorded_arm = true;
        self.visit_arm(&mut branch.then_branch);
        let other = branch.else_branch.as_mut().map(|(_, branch)| {
            if let Expr::Block(block) = branch.as_mut() {
                self.visit_arm(&mut block.block);
                return Stmt::Expr((**branch).clone(), None);
            }
            let mut statement = Stmt::Expr((**branch).clone(), None);
            self.visit_stmt_mut(&mut statement);
            statement
        });
        self.recorded_arm = enclosing_arm;

        let span = branch.if_token.span;
        let builder = self.builder;
        let test = &branch.cond;
        let body = &branch.then_branch;
        let condition = Ident::new("__pulse_condition", Span::mixed_site());
        let taken = Ident::new("__pulse_taken", Span::mixed_site());
        *statement = parse_quote_spanned! {span=>
            {
                let #condition = #test;
                ::cudaq_pulse::__rt::if_(#builder, #condition, |#builder, #taken| {
                    let _ = &#builder;
                    if #taken #body else { #other }
                    ::core::result::Result::Ok(())
                })?;
            }
        };
    }

    fn visit_block_mut(&mut self, block: &mut syn::Block) {
        joined::join_local_bindings(&mut block.stmts);
        if let Some((last, earlier)) = block.stmts.split_last_mut() {
            for statement in earlier {
                self.visit_stmt_mut(statement);
            }
            match last {
                // A final value expression still follows ordinary Rust typing.
                Stmt::Expr(expression, None) => self.visit_expr_mut(expression),
                _ => self.visit_stmt_mut(last),
            }
        }
    }

    fn visit_expr_mut(&mut self, expression: &mut Expr) {
        match expression {
            Expr::Call(call)
                if matches!(call.func.as_ref(), Expr::Path(path)
                        if path.qself.is_none() && path.path.is_ident("block")) =>
            {
                self.timing_block(expression);
            }
            Expr::Call(call)
                if matches!(call.func.as_ref(), Expr::Path(path)
                        if path.qself.is_none() && path.path.is_ident("repeat")) =>
            {
                self.repeat_block(expression, false);
            }
            Expr::Call(call)
                if matches!(call.func.as_ref(), Expr::Path(path)
                        if path.qself.is_none() && path.path.is_ident("repeat_measurement")) =>
            {
                self.repeat_block(expression, true);
            }
            Expr::Call(call)
                if matches!(call.func.as_ref(), Expr::Path(path)
                        if path.qself.is_none() && path.path.is_ident("repeat_condition")) =>
            {
                self.repeat_condition(expression);
            }
            Expr::ForLoop(loop_) => {
                self.visit_expr_mut(&mut loop_.expr);
                joined::join_local_bindings(&mut loop_.body.stmts);
                self.visit_arm(&mut loop_.body);
            }

            Expr::If(branch) if lowers_value_branch(branch) => self.visit_value_branch(expression),
            Expr::While(_) => self.refuse(expression, "pulse kernels do not support while loops"),
            Expr::Loop(_) => {
                self.refuse(expression, "pulse kernels do not support loop expressions")
            }
            Expr::Async(_) => self.refuse(expression, "pulse kernels do not support async blocks"),
            Expr::Return(_) if self.recorded_arm => {
                self.refuse(expression, "return cannot exit a recorded pulse branch")
            }
            Expr::Assign(_) if self.recorded_arm => self.refuse(
                expression,
                "a recorded pulse branch must use an if expression to choose a value",
            ),
            Expr::Binary(binary) if self.recorded_arm && counted::assignment(&binary.op) => self
                .refuse(
                    expression,
                    "a recorded pulse branch must use an if expression to choose a value",
                ),
            // Closures can be ordinary Rust helpers or explicit builder regions.
            Expr::Closure(_) => {}
            _ => visit_mut::visit_expr_mut(self, expression),
        }
    }

    fn visit_item_mut(&mut self, _: &mut syn::Item) {}
}
