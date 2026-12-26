// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use syn::{Block, Expr, Ident, Pat, Stmt, parse_quote_spanned, spanned::Spanned};

/// Convert an uninitialized binding followed by an exhaustive assignment
/// into an if expression. The ordinary value-branch lowering can then
/// record the selected result.
pub(super) fn join_local_bindings(statements: &mut Vec<Stmt>) {
    let mut index = 0;
    while index + 1 < statements.len() {
        if let Some(joined) = join_assignment(&statements[index], &statements[index + 1]) {
            statements.splice(index..index + 2, [joined]);
        }
        index += 1;
    }
}

fn join_assignment(declaration: &Stmt, next: &Stmt) -> Option<Stmt> {
    let Stmt::Local(local) = declaration else {
        return None;
    };
    let Pat::Ident(binding) = &local.pat else {
        return None;
    };
    if local.init.is_some()
        || !local.attrs.is_empty()
        || binding.by_ref.is_some()
        || binding.mutability.is_some()
        || binding.subpat.is_some()
    {
        return None;
    }
    let Stmt::Expr(Expr::If(branch), _) = next else {
        return None;
    };
    if !branch.attrs.is_empty() {
        return None;
    }
    let mut branch = branch.clone();
    let (_, other) = branch.else_branch.as_mut()?;
    let Expr::Block(other) = other.as_mut() else {
        return None;
    };
    let name = &binding.ident;
    replace_assignment(&mut branch.then_branch, name)?;
    replace_assignment(&mut other.block, name)?;
    Some(parse_quote_spanned! {local.span()=> let #name = #branch; })
}

fn replace_assignment(block: &mut Block, binding: &Ident) -> Option<()> {
    let (last, earlier) = block.stmts.split_last_mut()?;
    // A local declaration in an arm can shadow the binding being joined.
    let shadows_binding = earlier.iter().any(|statement| match statement {
        Stmt::Local(local) => !matches!(&local.pat, Pat::Ident(other) if other.ident != *binding),
        _ => false,
    });
    if shadows_binding {
        return None;
    }
    let Stmt::Expr(Expr::Assign(assignment), _) = last else {
        return None;
    };
    let Expr::Path(left) = assignment.left.as_ref() else {
        return None;
    };
    if !left.path.is_ident(binding) || !assignment.attrs.is_empty() {
        return None;
    }
    *last = Stmt::Expr((*assignment.right).clone(), None);
    Some(())
}
