//! Print a declaration outline, not compilable Rust. Never descend into function bodies.
use proc_macro2::{Delimiter, TokenStream, TokenTree};
use quote::{quote, ToTokens};
use std::collections::BTreeSet;
use syn::*;

fn public(v: &Visibility) -> bool { matches!(v, Visibility::Public(_)) }

// Reject opaque code embedded in a retained signature (e.g. a const block or type macro).
fn check(stream: TokenStream) -> syn::Result<()> {
    let mut bang = false;
    for t in stream {
        match &t {
            TokenTree::Group(_) if bang => return Err(Error::new(t.span(), "review macro manually")),
            TokenTree::Group(g) if g.delimiter() != Delimiter::Brace => check(g.stream())?,
            TokenTree::Group(_) => return Err(Error::new(t.span(), "review braced syntax manually")),
            TokenTree::Punct(p) if p.as_char() == '#' => return Err(Error::new(t.span(), "review nested attribute manually")),
            TokenTree::Literal(l) if !l.to_string().starts_with(|c: char| c.is_ascii_digit()) =>
                return Err(Error::new(t.span(), "review nonnumeric literal manually")),
            _ => {}
        }
        bang = matches!(t, TokenTree::Punct(p) if p.as_char() == '!');
    }
    Ok(())
}
fn docs(out: &mut String, attrs: &[Attribute]) {
    for a in attrs {
        if a.path().is_ident("derive") { out.push_str(&format!("{}\n", a.to_token_stream())); }
        if a.path().is_ident("doc") {
            if let Meta::NameValue(n) = &a.meta {
                if let Expr::Lit(ExprLit { lit: Lit::Str(doc), .. }) = &n.value {
                    for s in doc.value().lines() { out.push_str(&format!("/// {s}\n")); }
                }
            }
        }
    }
}
fn line(out: &mut String, attrs: &[Attribute], code: impl ToTokens, end: &str) -> syn::Result<()> {
    docs(out, attrs);
    let stream = code.into_token_stream();
    check(stream.clone())?;
    let s = stream.to_string().replace(" :: ", "::").replace(" < ", "<").replace(" >", ">")
        .replace(" ,", ",").replace(" : ", ": ").replace("& ", "&").replace(" (", "(");
    out.push_str(&format!("{s}{end}\n"));
    Ok(())
}
fn body(out: &mut String, inner: &str, end: &str) {
    for s in inner.lines() { out.push_str(&format!("    {s}\n")); }
    out.push_str(end);
    out.push('\n');
}
fn fields(out: &mut String, fs: &Fields, variant: bool) -> syn::Result<()> {
    let mut inner = String::new();
    let mut hidden = false;
    for f in fs {
        if !variant && !public(&f.vis) {
            hidden = true;
            if matches!(fs, Fields::Unnamed(_)) { inner.push_str("/* private */,\n"); }
            continue;
        }
        let (v, id, colon, ty) = (&f.vis, &f.ident, &f.colon_token, &f.ty);
        line(&mut inner, &f.attrs, quote!(#v #id #colon #ty), ",")?;
    }
    if hidden { inner.push_str("// private fields: cannot construct directly\n"); }
    match fs {
        Fields::Named(_) => { out.push_str(" {\n"); body(out, &inner, "}"); }
        Fields::Unnamed(_) => { out.push_str("(\n"); body(out, &inner, ")"); }
        Fields::Unit => {}
    }
    Ok(())
}
fn mentions_private(stream: TokenStream, private: &BTreeSet<String>) -> bool {
    stream.into_iter().any(|t| match t {
        TokenTree::Ident(id) => private.contains(&id.to_string()),
        TokenTree::Group(g) => mentions_private(g.stream(), private),
        _ => false,
    })
}
fn outline(items: &[Item]) -> syn::Result<String> {
    let mut out = String::new();
    let private = items.iter().filter_map(|i| match i {
        Item::Struct(n) if !public(&n.vis) => Some(n.ident.to_string()),
        Item::Enum(n) if !public(&n.vis) => Some(n.ident.to_string()),
        Item::Trait(n) if !public(&n.vis) => Some(n.ident.to_string()),
        _ => None,
    }).collect();
    for item in items {
        match item {
            Item::Use(n) => {
                let (v, root, tree) = (&n.vis, &n.leading_colon, &n.tree);
                if public(v) { docs(&mut out, &n.attrs); }
                let s = quote!(#v use #root #tree).to_string().replace(" :: ", "::").replace(" ,", ",");
                out.push_str(&format!("{s};\n"));
            }
            Item::Fn(n) if public(&n.vis) => {
                let sig = &n.sig;
                line(&mut out, &n.attrs, quote!(pub #sig), ";")?;
            }
            Item::Const(n) if public(&n.vis) => {
                let (id, ty) = (&n.ident, &n.ty);
                line(&mut out, &n.attrs, quote!(pub const #id: #ty), ";")?;
            }
            Item::Struct(n) if public(&n.vis) => {
                let (id, g, w) = (&n.ident, &n.generics, &n.generics.where_clause);
                line(&mut out, &n.attrs, quote!(pub struct #id #g #w), "")?;
                out.pop();
                fields(&mut out, &n.fields, false)?;
                out.push('\n');
            }
            Item::Enum(n) if public(&n.vis) => {
                let (id, g, w) = (&n.ident, &n.generics, &n.generics.where_clause);
                line(&mut out, &n.attrs, quote!(pub enum #id #g #w), " {")?;
                let mut inner = String::new();
                for v in &n.variants {
                    line(&mut inner, &v.attrs, &v.ident, "")?;
                    inner.pop();
                    fields(&mut inner, &v.fields, true)?;
                    inner.push_str(",\n");
                }
                body(&mut out, &inner, "}");
            }
            Item::Trait(n) if public(&n.vis) => {
                let (id, g, colon, bounds, w) = (&n.ident, &n.generics, &n.colon_token, &n.supertraits, &n.generics.where_clause);
                line(&mut out, &n.attrs, quote!(pub trait #id #g #colon #bounds #w), " {")?;
                let mut inner = String::new();
                for t in &n.items {
                    match t {
                        TraitItem::Fn(f) => line(&mut inner, &f.attrs, &f.sig, if f.default.is_some() { "; // provided" } else { ";" })?,
                        TraitItem::Type(a) => {
                            let (id, g, colon, b, w) = (&a.ident, &a.generics, &a.colon_token, &a.bounds, &a.generics.where_clause);
                            line(&mut inner, &a.attrs, quote!(type #id #g #colon #b #w), ";")?;
                        }
                        TraitItem::Const(c) => {
                            let (id, ty) = (&c.ident, &c.ty);
                            line(&mut inner, &c.attrs, quote!(const #id: #ty), ";")?;
                        }
                        _ => {}
                    }
                }
                body(&mut out, &inner, "}");
            }
            Item::Impl(n) => {
                let tr = if let Some((neg, p, _)) = &n.trait_ {
                    quote!(#neg #p for)
                } else { TokenStream::new() };
                let (g, ty, w) = (&n.generics, &n.self_ty, &n.generics.where_clause);
                let header = quote!(impl #g #tr #ty #w);
                if mentions_private(header.clone(), &private) { continue; }
                let mut inner = String::new();
                for t in &n.items {
                    match t {
                        ImplItem::Fn(f) if n.trait_.is_none() && public(&f.vis) => {
                            let sig = &f.sig;
                            line(&mut inner, &f.attrs, quote!(pub #sig), ";")?;
                        }
                        ImplItem::Const(c) if public(&c.vis) => {
                            let (id, ty) = (&c.ident, &c.ty);
                            line(&mut inner, &c.attrs, quote!(pub const #id: #ty), ";")?;
                        }
                        ImplItem::Type(a) if n.trait_.is_some() => {
                            let (id, g, ty, w) = (&a.ident, &a.generics, &a.ty, &a.generics.where_clause);
                            line(&mut inner, &a.attrs, quote!(type #id #g = #ty #w), ";")?;
                        }
                        _ => {}
                    }
                }
                if n.trait_.is_none() && inner.is_empty() { continue; }
                line(&mut out, &n.attrs, header, " {")?;
                body(&mut out, &inner, "}");
            }
            Item::Mod(n) if public(&n.vis) => {
                let id = &n.ident;
                if let Some((_, items)) = &n.content {
                    line(&mut out, &n.attrs, quote!(pub mod #id), " {")?;
                    body(&mut out, &outline(items)?, "}");
                } else { line(&mut out, &n.attrs, quote!(pub mod #id), ";")?; }
            }
            _ => {}
        }
    }
    Ok(out)
}
fn controls() -> syn::Result<()> {
    let src = r#"use x::Y; pub use y::{Z, W}; pub const N: &str = "SECRET";
        /// Visible docs
        pub struct A { pub value: Y, hidden: Helper }
        struct Helper; impl Helper { pub fn leak() {} }
        impl T for &Helper { type Item = Y; }
        pub trait T { type Item; fn go() { helper("SECRET"); } }
        impl T for A { type Item = Y; fn go() { helper("SECRET"); } }
        impl A { pub fn get(&self) -> Y { helper("SECRET") } fn helper() {} }
        fn helper() {} pub fn run() { helper(); }"#;
    let s = outline(&parse_file(src)?.items)?;
    for yes in ["use x::Y", "Visible docs", "pub value: Y", "cannot construct", "fn go();", "type Item = Y;", "pub fn get(&self) -> Y;", "pub fn run();", "pub use y::"] { assert!(s.contains(yes), "missing {yes}"); }
    for no in ["SECRET", "helper", "Helper", "leak", "hidden"] { assert!(!s.contains(no)); }
    Ok(())
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    controls()?;
    let path = std::env::args_os().nth(1).ok_or("expected a Rust source file")?;
    let file = parse_file(&std::fs::read_to_string(path)?)?;
    let mut out = String::new();
    docs(&mut out, &file.attrs);
    out.push_str(&outline(&file.items)?);
    print!("{out}");
    Ok(())
}
