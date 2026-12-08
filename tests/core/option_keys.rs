//! Typed provider-option keys are prefix-free: no two keys a provider takes
//! write overlapping JSON pointers into one body. Two keys overlap when one
//! pointer equals the other or is a prefix of it (`/a` and `/a/b`), and they
//! meet when their sections reach the same body: the same section, or one of
//! them the shared `"*"`. An overlap would let one key's value replace or
//! nest inside another's.
//!
//! The keys are `pub const` items of type `Opt<S, _>` or `MapOpt<S, _, _>`,
//! so no type lists them. This guard walks the provider sources, reads each
//! key's schema and path and each `impl Supports<S> for P` section, and
//! checks every provider's keys pairwise. A section it cannot resolve, or a
//! schema a provider supports with no key, fails the guard.
//!
//! Reply keys, `pub const` items of type `Extra<S, _>`, read rather than
//! write, so they may overlap; each needs a literal path of non-empty
//! segments and a schema some provider supports.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use syn::visit::Visit;

/// The source directories that declare keys or `Supports` impls.
const SOURCES: [&str; 5] = [
    "crates/rig-core/src/providers",
    "crates/rig-bedrock/src",
    "crates/rig-gemini-grpc/src",
    "crates/rig-vertexai/src",
    "crates/rig-candle/src",
];

/// A declared key.
#[derive(Debug)]
struct Key {
    name: String,
    schema: String,
    path: Vec<String>,
}

/// What one file declares.
#[derive(Default)]
struct Declared {
    keys: Vec<Key>,
    /// The reply keys.
    extras: Vec<Key>,
    /// `(provider, schema, section expression)`.
    supports: Vec<(String, String, syn::Expr)>,
    /// The file's `const NAME: &str = "..."` items.
    strings: BTreeMap<String, String>,
}

impl<'ast> Visit<'ast> for Declared {
    fn visit_item_const(&mut self, item: &'ast syn::ItemConst) {
        let name = item.ident.to_string();
        if let syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(value),
            ..
        }) = item.expr.as_ref()
        {
            self.strings.insert(name.clone(), value.value());
        }
        if let Some((kind, schema)) = key_schema(&item.ty) {
            let path = key_path(&item.expr)
                .unwrap_or_else(|| panic!("key `{name}`: its path is not a literal array"));
            assert!(!path.is_empty(), "key `{name}` has an empty path");
            assert!(
                path.iter().all(|segment| !segment.is_empty()),
                "key `{name}` has an empty segment"
            );
            let key = Key { name, schema, path };
            if kind == "Extra" {
                self.extras.push(key);
            } else {
                self.keys.push(key);
            }
        }
    }

    fn visit_item_impl(&mut self, item: &'ast syn::ItemImpl) {
        let Some((trait_path, _)) = &item.trait_ else {
            return;
        };
        let Some(last) = trait_path.segments.last() else {
            return;
        };
        if last.ident != "Supports" {
            return;
        }
        let schema = first_type_arg(&last.arguments).unwrap_or_default();
        let provider = type_name(&item.self_ty).unwrap_or_default();
        let section = item.items.iter().find_map(|member| match member {
            syn::ImplItem::Const(constant) if constant.ident == "SECTION" => {
                Some(constant.expr.clone())
            }
            _ => None,
        });
        let section = section
            .unwrap_or_else(|| panic!("`impl Supports<{schema}> for {provider}` names no SECTION"));
        self.supports.push((provider, schema, section));
    }

    // A function body's items are local.
    fn visit_item_fn(&mut self, _: &'ast syn::ItemFn) {}
    fn visit_impl_item_fn(&mut self, _: &'ast syn::ImplItemFn) {}
}

/// The last identifier of `ty`'s path.
fn type_name(ty: &syn::Type) -> Option<String> {
    match ty {
        syn::Type::Path(path) => path.path.segments.last().map(|s| s.ident.to_string()),
        _ => None,
    }
}

/// The first type argument of a path segment's generics.
fn first_type_arg(arguments: &syn::PathArguments) -> Option<String> {
    let syn::PathArguments::AngleBracketed(generics) = arguments else {
        return None;
    };
    generics.args.iter().find_map(|arg| match arg {
        syn::GenericArgument::Type(ty) => type_name(ty),
        _ => None,
    })
}

/// The kind and schema of a key's type, `Opt<S, _>`, `MapOpt<S, _, _>` or
/// `Extra<S, _>`.
fn key_schema(ty: &syn::Type) -> Option<(String, String)> {
    let syn::Type::Path(path) = ty else {
        return None;
    };
    let last = path.path.segments.last()?;
    let kind = last.ident.to_string();
    if !["Opt", "MapOpt", "Extra"].contains(&kind.as_str()) {
        return None;
    }
    Some((kind, first_type_arg(&last.arguments)?))
}

/// The path array a key's constructor takes after its schema, as in
/// `Opt::new(Schema(()), &["a", "b"])`, `Opt::with_encoder(Schema(()),
/// &["a"], encode)`, `MapOpt::new(Schema(()), &["a"])` or
/// `Extra::with_decoder(Schema(()), &["a"], decode)`.
fn key_path(expr: &syn::Expr) -> Option<Vec<String>> {
    let syn::Expr::Call(call) = expr else {
        return None;
    };
    let syn::Expr::Reference(reference) = call.args.iter().nth(1)? else {
        return None;
    };
    let syn::Expr::Array(array) = reference.expr.as_ref() else {
        return None;
    };
    array
        .elems
        .iter()
        .map(|element| match element {
            syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(value),
                ..
            }) => Some(value.value()),
            _ => None,
        })
        .collect()
}

/// The section `expr` names: a literal, `SHARED`, or a string constant of
/// the same file.
fn section(expr: &syn::Expr, strings: &BTreeMap<String, String>) -> Option<String> {
    match expr {
        syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(value),
            ..
        }) => Some(value.value()),
        syn::Expr::Path(path) => {
            let name = path.path.segments.last()?.ident.to_string();
            if name == "SHARED" {
                return Some("*".to_owned());
            }
            strings.get(&name).cloned()
        }
        _ => None,
    }
}

/// Every non-test Rust file under `dir`: neither under a `tests` directory
/// nor named `tests.rs` or `*_tests.rs`.
fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let entries = std::fs::read_dir(&dir)
            .unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
            .flatten();
        for entry in entries {
            let path = entry.path();
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default();
            if path.is_dir() {
                if name != "tests" {
                    pending.push(path);
                }
            } else if name.ends_with(".rs") && name != "tests.rs" && !name.ends_with("_tests.rs") {
                files.push(path);
            }
        }
    }
    files
}

/// Whether one path equals the other or is a prefix of it.
fn overlap(a: &[String], b: &[String]) -> bool {
    a.iter().zip(b).all(|(x, y)| x == y)
}

#[test]
fn every_providers_keys_are_prefix_free() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut keys: BTreeMap<String, Vec<Key>> = BTreeMap::new();
    let mut extras: BTreeMap<String, Vec<Key>> = BTreeMap::new();
    let mut supports: Vec<(String, String, String)> = Vec::new();
    for dir in SOURCES {
        for file in rust_files(&root.join(dir)) {
            let text = std::fs::read_to_string(&file)
                .unwrap_or_else(|error| panic!("{}: {error}", file.display()));
            let parsed = syn::parse_file(&text)
                .unwrap_or_else(|error| panic!("{}: {error}", file.display()));
            let mut declared = Declared::default();
            declared.visit_file(&parsed);
            for key in declared.keys {
                keys.entry(key.schema.clone()).or_default().push(key);
            }
            for key in declared.extras {
                extras.entry(key.schema.clone()).or_default().push(key);
            }
            for (provider, schema, expr) in declared.supports {
                let section = section(&expr, &declared.strings).unwrap_or_else(|| {
                    panic!(
                        "{}: the SECTION of `impl Supports<{schema}> for {provider}` does not resolve",
                        file.display()
                    )
                });
                supports.push((provider, schema, section));
            }
        }
    }

    let mut by_provider: BTreeMap<&str, Vec<(&str, &Key)>> = BTreeMap::new();
    for (provider, schema, section) in &supports {
        assert!(
            keys.contains_key(schema) || extras.contains_key(schema),
            "{provider} supports `{schema}`, which declares no key"
        );
        by_provider.entry(provider).or_default().extend(
            keys.get(schema)
                .into_iter()
                .flatten()
                .map(|key| (section.as_str(), key)),
        );
    }
    let unread: Vec<&str> = extras
        .values()
        .flatten()
        .filter(|key| !supports.iter().any(|(_, schema, _)| *schema == key.schema))
        .map(|key| key.name.as_str())
        .collect();
    assert!(
        unread.is_empty(),
        "reply keys no provider reads: {unread:?}"
    );
    let replies: usize = extras.values().map(Vec::len).sum();
    assert!(replies >= 50, "only {replies} reply keys found");
    let declared: usize = keys.values().map(Vec::len).sum();
    assert!(declared >= 150, "only {declared} keys found");
    assert!(
        by_provider.len() >= 20,
        "only {} providers found",
        by_provider.len()
    );

    let mut clashes = Vec::new();
    for (provider, taken) in &by_provider {
        for (index, (section, key)) in taken.iter().enumerate() {
            for (other_section, other) in taken.iter().skip(index + 1) {
                let meet = section == other_section || *section == "*" || *other_section == "*";
                if meet && overlap(&key.path, &other.path) {
                    clashes.push(format!(
                        "{provider}: {} ({section}, /{}) and {} ({other_section}, /{})",
                        key.name,
                        key.path.join("/"),
                        other.name,
                        other.path.join("/")
                    ));
                }
            }
        }
    }
    assert!(
        clashes.is_empty(),
        "overlapping keys:\n{}",
        clashes.join("\n")
    );
}
