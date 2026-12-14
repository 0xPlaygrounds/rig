use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::{fs, io};

use proc_macro2::{TokenStream, TokenTree};
use quote::ToTokens;
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{Attribute, Expr, Lit, Meta, Token};

// Unknown means some shipping configuration might enable this predicate.
fn shipping(meta: &Meta) -> Option<bool> {
    let path = meta.path();
    if path.is_ident("test") {
        return Some(false);
    }
    if let Meta::NameValue(pair) = meta {
        if let Expr::Lit(value) = &pair.value {
            if path.is_ident("feature") && matches!(&value.lit, Lit::Str(s) if s.value() == "test-utils") {
                return Some(false);
            }
        }
    }
    let Meta::List(list) = meta else { return None };
    let args = list.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated).ok()?;
    if path.is_ident("not") {
        return shipping(args.first()?).map(|v| !v);
    }
    let all = path.is_ident("all");
    if !all && !path.is_ident("any") {
        return None;
    }
    let mut result = Some(all);
    for arg in args {
        match shipping(&arg) {
            Some(value) if value != all => return Some(value),
            None => result = None,
            _ => {}
        }
    }
    result
}

fn excluded(attr: &Attribute) -> bool {
    attr.path().segments.last().is_some_and(|s| s.ident == "test" || s.ident == "bench")
        || (attr.path().is_ident("cfg") && attr.parse_args::<Meta>().ok().as_ref().and_then(shipping) == Some(false))
}

// Compute a node's full span only when an attribute actually removes it.
struct Scan<'ast, 'a> {
    owners: Vec<&'ast dyn ToTokens>,
    removed: Vec<Range<usize>>,
    directory: PathBuf,
    modules: &'a mut HashMap<PathBuf, bool>,
}

macro_rules! owners {
    ($($method:ident: $ty:ident),*) => {$(
        fn $method(&mut self, node: &'ast syn::$ty) {
            self.owners.push(node);
            visit::$method(self, node);
            self.owners.pop();
        }
    )*};
}

impl<'ast> Visit<'ast> for Scan<'ast, '_> {
    owners!(visit_file: File, visit_item: Item, visit_impl_item: ImplItem,
        visit_trait_item: TraitItem, visit_foreign_item: ForeignItem,
        visit_stmt: Stmt, visit_expr: Expr, visit_arm: Arm, visit_field: Field,
        visit_field_value: FieldValue, visit_variant: Variant, visit_fn_arg: FnArg,
        visit_generic_param: GenericParam, visit_field_pat: FieldPat);

    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        if !excluded(attr) {
            return;
        }
        let mut owners = self.owners.iter().rev();
        if let Some(owner) = owners.next() {
            let mut range = owner.span().byte_range();
            // Include a wrapping expression statement's trailing semicolon.
            if owners.len() > 1 {
                if let Some(parent) = owners.next() {
                    let outer = parent.span().byte_range();
                    if outer.start == range.start {
                        range = outer;
                    }
                }
            }
            self.removed.push(range);
        }
    }

    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        self.directory.push(node.ident.to_string().trim_start_matches("r#"));
        let keep = !node.attrs.iter().any(excluded);
        if node.content.is_none() {
            self.modules.entry(self.directory.clone()).and_modify(|v| *v |= keep).or_insert(keep);
        }
        if keep {
            visit::visit_item_mod(self, node);
        } else {
            self.removed.push(node.span().byte_range());
        }
        self.directory.pop();
    }
}

// Original lexer spans, including both delimiters but not the gaps between
// tokens. Doc comments are synthetic #[doc] tokens sharing a comment span.
fn mark(stream: TokenStream, source: &str, code: &mut [bool]) {
    for tree in stream {
        let range = tree.span().byte_range();
        let text = &source[range.clone()];
        if text.starts_with("//") || text.starts_with("/*") {
            continue;
        }
        if let TokenTree::Group(group) = tree {
            code[group.span_open().byte_range()].fill(true);
            mark(group.stream(), source, code);
            code[group.span_close().byte_range()].fill(true);
        } else {
            code[range].fill(true);
        }
    }
}

fn count(path: &Path, source: &str, modules: &mut HashMap<PathBuf, bool>) -> Result<usize, syn::Error> {
    let stream = source.parse::<TokenStream>()?;
    let file = syn::parse2::<syn::File>(stream.clone())?;
    let directory = match path.file_name().and_then(|s| s.to_str()) {
        Some("lib.rs" | "main.rs" | "mod.rs") => path.parent().unwrap_or(Path::new("")).to_owned(),
        _ => path.with_extension(""),
    };
    let mut scan = Scan { owners: Vec::new(), removed: Vec::new(), directory, modules };
    scan.visit_file(&file);
    let mut code = vec![false; source.len()];
    mark(stream, source, &mut code);
    for range in scan.removed {
        let end = range.end;
        code[range].fill(false);
        if let Some(next) = (end..source.len()).find(|&i| code[i]) {
            if source.as_bytes()[next] == b',' {
                code[next] = false;
            }
        }
    }
    let mut offset = 0;
    Ok(source.split_inclusive('\n').filter(|line| {
        let start = offset;
        offset += line.len();
        line.char_indices().any(|(i, ch)| !ch.is_whitespace() && code[start + i])
    }).count())
}

fn candidate(path: &str) -> bool {
    let Some(stem) = path.strip_suffix(".rs") else { return false };
    let parts: Vec<_> = stem.split('/').collect();
    let rest = match parts.as_slice() {
        ["src", rest @ ..] | ["crates" | "plugins", _, "src", rest @ ..] => rest,
        _ => return false,
    };
    !rest.iter().any(|p| matches!(*p, "tests" | "test" | "fixtures" | "fixture" | "generated")
        || p.ends_with("_tests") || p.ends_with("_test") || p.ends_with("_fixtures")
        || p.ends_with(".generated") || p.ends_with("_generated"))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut modules = HashMap::new();
    let mut counts = Vec::new();
    for line in io::stdin().lines() {
        let name = line?;
        if !candidate(&name) {
            continue;
        }
        let source = fs::read_to_string(&name)?;
        let source = source.trim_start_matches('\u{feff}');
        if source.lines().take(8).any(|line| line.trim_start().starts_with("//")
            && ["@generated", "automatically generated", "do not edit"].iter().any(|s| line.to_lowercase().contains(*s))) {
            continue;
        }
        let n = count(Path::new(&name), source, &mut modules)
            .map_err(|e| format!("{name}:{}: {e}", e.span().start().line))?;
        counts.push((name, n));
    }
    let mut files = 0;
    let mut total = 0;
    for (name, n) in counts {
        if Path::new(&name).with_extension("").ancestors().any(|p| modules.get(p) == Some(&false)) {
            continue;
        }
        println!("METER {name} {n}");
        files += 1;
        total += n;
    }
    eprintln!("METER: {total} production Rust lines in {files} files");
    Ok(())
}
