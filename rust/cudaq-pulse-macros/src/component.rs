// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use proc_macro2::TokenStream;
use quote::quote;
use syn::{Data, DeriveInput, Error, Fields};

pub(super) fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let Data::Struct(data) = input.data else {
        return Err(Error::new_spanned(
            input.ident,
            "Component needs a struct of named parts",
        ));
    };
    let Fields::Named(fields) = data.fields else {
        return Err(Error::new_spanned(
            input.ident,
            "Component needs named fields",
        ));
    };
    let name = input.ident;
    let (parameters, arguments, bounds) = input.generics.split_for_impl();
    let fields = fields
        .named
        .iter()
        .map(|field| field.ident.as_ref().expect("named field"));
    Ok(quote! {
        impl #parameters ::cudaq_pulse::electronics::Component for #name #arguments #bounds {
            fn parts(&self) -> ::cudaq_pulse::electronics::Parts {
                let mut parts = ::cudaq_pulse::electronics::Parts::default();
                #(
                    ::cudaq_pulse::electronics::ComponentField::append(
                        &self.#fields, stringify!(#fields), &mut parts,
                    );
                )*
                parts
            }
        }

        impl #parameters ::cudaq_pulse::electronics::ComponentField for #name #arguments #bounds {
            fn append(&self, name: &str, parts: &mut ::cudaq_pulse::electronics::Parts) {
                parts.add_component(name, self);
            }
        }
    })
}
