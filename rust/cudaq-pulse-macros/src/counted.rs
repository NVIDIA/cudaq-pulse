// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use syn::{
    BinOp, Expr, ExprForLoop, ExprIf, Ident, Pat, RangeLimits,
    visit::{self, Visit},
};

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

pub(crate) fn builder_calls(loop_: &ExprForLoop, builder: &Ident) -> Option<usize> {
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
        index,
        calls: 0,
        plain_rust: false,
    };
    body.visit_block(&loop_.body);
    (!body.plain_rust && body.calls != 0).then_some(body.calls)
}

struct Body<'a> {
    builder: &'a Ident,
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
