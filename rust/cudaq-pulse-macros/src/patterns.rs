// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Arm, Expr, Pat,
    visit::{self, Visit},
};

pub(super) fn literal_arms(arms: &[Arm]) -> Option<Vec<TokenStream>> {
    let (default, explicit) = arms.split_last()?;
    if explicit.is_empty() || !matches!(default.pat, Pat::Wild(_)) {
        return None;
    }
    let mut control = HostControl(false);
    for arm in arms {
        if !arm.attrs.is_empty() {
            return None;
        }
        control.visit_expr(&arm.body);
    }
    if control.0 {
        return None;
    }
    explicit
        .iter()
        .map(|arm| {
            let mut values = Vec::new();
            literals(&arm.pat, &mut values)?;
            Some(quote! { &[#(#values),*] })
        })
        .collect()
}

fn literals<'a>(pattern: &'a Pat, values: &mut Vec<&'a syn::Lit>) -> Option<()> {
    match pattern {
        Pat::Lit(literal) => values.push(&literal.lit),
        Pat::Or(alternatives) => {
            for pattern in &alternatives.cases {
                literals(pattern, values)?;
            }
        }
        Pat::Paren(group) => literals(&group.pat, values)?,
        _ => return None,
    }
    Some(())
}

struct HostControl(bool);

impl<'ast> Visit<'ast> for HostControl {
    fn visit_expr(&mut self, expression: &'ast Expr) {
        match expression {
            Expr::Assign(_) | Expr::Break(_) | Expr::Continue(_) | Expr::Return(_) => self.0 = true,
            Expr::Binary(binary) if crate::counted::assignment(&binary.op) => self.0 = true,
            Expr::Closure(_) => {}
            _ => visit::visit_expr(self, expression),
        }
    }

    fn visit_item(&mut self, _: &'ast syn::Item) {}
}
