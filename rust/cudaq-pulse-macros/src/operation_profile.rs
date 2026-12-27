// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    BinOp, Error, Expr, Ident, ItemFn, UnOp, parse_quote, parse_quote_spanned,
    spanned::Spanned,
    visit_mut::{self, VisitMut},
};

pub fn expand(name: Ident, original: ItemFn) -> syn::Result<TokenStream> {
    let mut measured = original.clone();
    measured.attrs.clear();
    measured.vis = parse_quote!();
    measured.sig.ident = name;
    measured.sig.inputs.push(parse_quote!(
        __pulse_operation_counts: &mut crate::controller::OpCounts
    ));
    let mut profile = Profile::default();
    profile.visit_block_mut(&mut measured.block);
    if let Some(error) = profile.error {
        return Err(error);
    }
    Ok(quote!(#original #measured))
}

#[derive(Default)]
struct Profile {
    error: Option<Error>,
}

impl Profile {
    fn wrap(expression: &mut Expr, class: &str) {
        let span = expression.span();
        let class = Ident::new(class, span);
        *expression = parse_quote_spanned!(span=> {
            let __pulse_operation_result = #expression;
            __pulse_operation_counts.record(crate::controller::OpClass::#class);
            __pulse_operation_result
        });
    }
}

impl VisitMut for Profile {
    fn visit_expr_mut(&mut self, expression: &mut Expr) {
        visit_mut::visit_expr_mut(self, expression);
        let class = match expression {
            Expr::If(node) if !matches!(*node.cond, Expr::Let(_)) => {
                Self::wrap(&mut node.cond, "Branch");
                return;
            }
            Expr::Binary(node) => match node.op {
                BinOp::Add(_) | BinOp::Sub(_) => "Add",
                BinOp::Mul(_) => "Mul",
                BinOp::Div(_) => "Div",
                BinOp::Eq(_)
                | BinOp::Lt(_)
                | BinOp::Le(_)
                | BinOp::Ne(_)
                | BinOp::Ge(_)
                | BinOp::Gt(_) => "Compare",
                BinOp::And(_) | BinOp::Or(_) => {
                    // Only count the decision after the left operand runs.
                    // Keeping the original operator preserves short-circuiting.
                    Self::wrap(&mut node.left, "Branch");
                    return;
                }
                _ => return self.unsupported(expression),
            },
            Expr::Unary(node) => match node.op {
                UnOp::Neg(_) => "Add",
                UnOp::Not(_) => "Compare",
                _ => return self.unsupported(expression),
            },
            Expr::MethodCall(node) => match node.method.to_string().as_str() {
                "is_finite" | "is_nan" => "Compare",
                "ln" => "Log",
                "exp" => "Exp",
                _ => return self.unsupported(expression),
            },
            Expr::Block(_)
            | Expr::Lit(_)
            | Expr::Paren(_)
            | Expr::Path(_)
            | Expr::Return(_)
            | Expr::Tuple(_) => return,
            _ => return self.unsupported(expression),
        };
        Self::wrap(expression, class);
    }
}

impl Profile {
    fn unsupported(&mut self, expression: &Expr) {
        self.error.get_or_insert_with(|| {
            Error::new_spanned(
                expression,
                "operation profiling supports fixed arithmetic and boolean branches",
            )
        });
    }
}
