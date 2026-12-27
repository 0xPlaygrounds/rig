//! The typed-error guard, run by `verify --check source-guards`: outside
//! tests, no crate or plugin has a `Result` whose error is only text. A
//! caller cannot act on text, and turning an error into it drops the cause.

use std::path::Path;

use syn::spanned::Spanned;
use syn::visit::{self, Visit};

use super::guards::{is_cfg_test, is_test_file, item_attrs};

/// Folders whose code only tests, benchmarks or examples build.
const NOT_SHIPPED: [&str; 3] = ["/test_utils", "/benches/", "/examples/"];

/// Fail on every text error under `crates/` and `plugins/`.
pub(super) fn check(root: &Path) -> Result<(), String> {
    let mut findings = Vec::new();
    for dir in ["crates", "plugins"] {
        for path in crate::support::files_under(&root.join(dir), Some("rs"))? {
            let relative = path.strip_prefix(root).unwrap_or(&path);
            let relative = relative.to_string_lossy().replace('\\', "/");
            if is_test_file(&relative) || NOT_SHIPPED.iter().any(|dir| relative.contains(dir)) {
                continue;
            }
            let source =
                std::fs::read_to_string(&path).map_err(|error| format!("{relative}: {error}"))?;
            let lines = text_errors(&source).map_err(|error| format!("{relative}: {error}"))?;
            findings.extend(lines.iter().map(|line| format!("{relative}:{line}")));
        }
    }
    if findings.is_empty() {
        return Ok(());
    }
    Err(format!(
        "an error that is only text; give it a type with a kind, and put the text in a field:\n{}",
        findings.join("\n")
    ))
}

/// The lines of `source` that name a `Result` with a text error, or make text
/// the `Err` or `Error` of a trait.
fn text_errors(source: &str) -> syn::Result<Vec<usize>> {
    let mut finder = Finder(Vec::new());
    finder.visit_file(&syn::parse_file(source)?);
    Ok(finder.0)
}

struct Finder(Vec<usize>);

impl<'ast> Visit<'ast> for Finder {
    fn visit_item(&mut self, item: &'ast syn::Item) {
        if !is_cfg_test(item_attrs(item)) {
            visit::visit_item(self, item);
        }
    }

    fn visit_impl_item_type(&mut self, item: &'ast syn::ImplItemType) {
        if (item.ident == "Err" || item.ident == "Error") && is_text(&item.ty) {
            self.0.push(item.span().start().line);
        }
        visit::visit_impl_item_type(self, item);
    }

    fn visit_path_segment(&mut self, segment: &'ast syn::PathSegment) {
        if segment.ident == "Result"
            && let syn::PathArguments::AngleBracketed(arguments) = &segment.arguments
            && let Some(syn::GenericArgument::Type(error)) = arguments.args.iter().nth(1)
            && is_text(error)
        {
            self.0.push(segment.span().start().line);
        }
        visit::visit_path_segment(self, segment);
    }
}

/// Whether `ty` is `String`, `str`, or a reference, `Box`, `Arc`, `Rc` or
/// `Cow` of one.
fn is_text(ty: &syn::Type) -> bool {
    match ty {
        syn::Type::Reference(reference) => is_text(&reference.elem),
        syn::Type::Path(path) => path.path.segments.last().is_some_and(|last| {
            if last.ident == "String" || last.ident == "str" {
                return true;
            }
            let syn::PathArguments::AngleBracketed(arguments) = &last.arguments else {
                return false;
            };
            ["Box", "Arc", "Rc", "Cow"]
                .iter()
                .any(|name| last.ident == name)
                && arguments.args.iter().any(
                    |argument| matches!(argument, syn::GenericArgument::Type(ty) if is_text(ty)),
                )
        }),
        _ => false,
    }
}

#[cfg(test)]
mod tests;
