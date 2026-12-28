//! `#[derive(ContextValue)]`: the slot key a `ToolContext` value lives under.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{DeriveInput, Meta};

use crate::resolve::CrateRefs;

/// Expand `#[derive(ContextValue)]`. The key defaults to the type's name;
/// `#[context(key = "…")]` overrides it. Generic types are rejected: a key
/// names one value shape, and a generic type is a family of them.
pub(crate) fn expand_derive_context_value(input: &DeriveInput) -> syn::Result<TokenStream> {
    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "`ContextValue` cannot be derived for a generic type: a slot key names one value shape; implement the trait by hand for each instantiation",
        ));
    }
    let ident = &input.ident;
    const EXPECT_KEY: &str = "expected `#[context(key = \"…\")]`";
    let mut key = None;
    for attr in input
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("context"))
    {
        let Meta::List(list) = &attr.meta else {
            return Err(syn::Error::new_spanned(attr, EXPECT_KEY));
        };
        let value: Meta = list.parse_args()?;
        let expr = match value {
            Meta::NameValue(nv) if nv.path.is_ident("key") => nv.value,
            other => return Err(syn::Error::new_spanned(other, EXPECT_KEY)),
        };
        let text = crate::string_literal(&expr)
            .ok_or_else(|| syn::Error::new_spanned(&expr, "`key` takes a string literal"))?
            .value();
        if text.is_empty() {
            return Err(syn::Error::new_spanned(
                attr,
                "a `ContextValue` key must not be empty",
            ));
        }
        key = Some(text);
    }
    let key = key.unwrap_or_else(|| ident.to_string());
    let core = CrateRefs::resolve().core;
    Ok(quote! {
        impl #core::tool::ContextValue for #ident {
            const KEY: &'static str = #key;
        }
    })
}
