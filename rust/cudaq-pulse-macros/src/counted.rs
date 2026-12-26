// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use syn::{
    BinOp, Expr, ExprForLoop, ExprIf, Ident, Pat, RangeLimits, Stmt, UnOp,
    visit::{self, Visit},
};

use crate::implicit::nested_method;

/// A single loop exit on a measurement recorded earlier in the body.
pub(super) struct MeasurementExit {
    pub statement: usize,
    pub measurement: Ident,
    pub on_false: bool,
}

pub(super) fn measurement_exit(
    loop_: &ExprForLoop,
    builder: &Ident,
    implicit: bool,
) -> Option<MeasurementExit> {
    let mut exits = loop_.body.stmts.iter().enumerate().filter_map(|(index, stmt)| {
        let Stmt::Expr(Expr::If(branch), _) = stmt else {
            return None;
        };
        let [Stmt::Expr(Expr::Break(exit), _)] = branch.then_branch.stmts.as_slice() else {
            return None;
        };
        if branch.else_branch.is_some() || exit.label.is_some() || exit.expr.is_some() {
            return None;
        }
        let (condition, on_false) = match branch.cond.as_ref() {
            Expr::Unary(unary) if matches!(unary.op, UnOp::Not(_)) => (unary.expr.as_ref(), true),
            other => (other, false),
        };
        let Expr::Path(path) = condition else {
            return None;
        };
        let measurement = path.path.get_ident()?;
        let binding = loop_.body.stmts[..index].iter().rev().find_map(|stmt| match stmt {
            Stmt::Local(local) if matches!(&local.pat, Pat::Ident(name) if name.ident == *measurement) => {
                Some(local)
            }
            _ => None,
        })?;
        let Expr::Try(record) = binding.init.as_ref()?.expr.as_ref() else {
            return None;
        };
        let method = match record.expr.as_ref() {
            Expr::MethodCall(call)
                if matches!(call.receiver.as_ref(), Expr::Path(path) if path.path.is_ident(builder)) => &call.method,
            Expr::Call(call) if implicit => nested_method(call, builder)?,
            _ => return None,
        };
        if method != "readout" && method != "readout_calibrated" {
            return None;
        }
        Some(MeasurementExit { statement: index, measurement: measurement.clone(), on_false })
    });
    let exit = exits.next()?;
    exits.next().is_none().then_some(exit)
}

pub(crate) fn has_loop_control(branch: &ExprIf) -> bool {
    struct LoopControl(bool);

    impl<'ast> Visit<'ast> for LoopControl {
        fn visit_expr(&mut self, expression: &'ast Expr) {
            match expression {
                Expr::Break(_) | Expr::Continue(_) => self.0 = true,
                Expr::Closure(_) | Expr::ForLoop(_) | Expr::Loop(_) | Expr::While(_) => {}
                _ => visit::visit_expr(self, expression),
            }
        }

        fn visit_item(&mut self, _: &'ast syn::Item) {}
    }

    let mut found = LoopControl(false);
    found.visit_expr_if(branch);
    found.0
}

pub(crate) fn builder_calls(loop_: &ExprForLoop, builder: &Ident, implicit: bool) -> Option<usize> {
    let Expr::Range(range) = loop_.expr.as_ref() else {
        return None;
    };
    if loop_.label.is_some()
        || !matches!(range.limits, RangeLimits::HalfOpen(_))
        || range.start.is_none()
        || range.end.is_none()
    {
        return None;
    }
    let index = match loop_.pat.as_ref() {
        Pat::Wild(_) => None,
        Pat::Ident(index) if index.by_ref.is_none() && index.subpat.is_none() => Some(&index.ident),
        _ => return None,
    };
    let mut body = Body {
        builder,
        implicit,
        index,
        calls: 0,
        plain_rust: false,
    };
    body.visit_block(&loop_.body);
    (!body.plain_rust && body.calls != 0).then_some(body.calls)
}

struct Body<'a> {
    builder: &'a Ident,
    implicit: bool,
    index: Option<&'a Ident>,
    calls: usize,
    plain_rust: bool,
}

impl<'ast> Visit<'ast> for Body<'_> {
    fn visit_expr(&mut self, expression: &'ast Expr) {
        if self.plain_rust {
            return;
        }
        match expression {
            Expr::Call(call) if self.implicit && nested_method(call, self.builder).is_some() => {
                self.calls += 1;
                for argument in &call.args {
                    self.visit_expr(argument);
                }
                return;
            }
            Expr::MethodCall(call) if matches!(call.receiver.as_ref(), Expr::Path(path) if path.path.is_ident(self.builder)) =>
            {
                self.calls += 1;
            }
            Expr::MethodCall(call)
                if call.method == "into"
                    && call.args.is_empty()
                    && call.turbofish.is_none()
                    && mutable_line_reference(&call.receiver) => {}
            Expr::Binary(binary) if assignment(&binary.op) => {
                self.plain_rust = true;
            }
            Expr::Path(path) if self.index.is_some_and(|index| path.path.is_ident(index)) => {
                self.plain_rust = true;
            }
            Expr::Assign(_)
            | Expr::Async(_)
            | Expr::Break(_)
            | Expr::Call(_)
            | Expr::Closure(_)
            | Expr::Continue(_)
            | Expr::ForLoop(_)
            | Expr::If(_)
            | Expr::Loop(_)
            | Expr::Macro(_)
            | Expr::Match(_)
            | Expr::MethodCall(_)
            | Expr::Return(_)
            | Expr::While(_) => self.plain_rust = true,
            _ => {}
        }
        visit::visit_expr(self, expression);
    }

    fn visit_stmt_macro(&mut self, _: &'ast syn::StmtMacro) {
        self.plain_rust = true;
    }

    fn visit_item(&mut self, _: &'ast syn::Item) {
        self.plain_rust = true;
    }
}

fn mutable_line_reference(expression: &Expr) -> bool {
    match expression {
        Expr::Paren(group) => mutable_line_reference(&group.expr),
        Expr::Reference(reference) if reference.mutability.is_some() => {
            matches!(reference.expr.as_ref(), Expr::Path(_))
        }
        _ => false,
    }
}

pub(crate) fn assignment(operator: &BinOp) -> bool {
    matches!(
        operator,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}
