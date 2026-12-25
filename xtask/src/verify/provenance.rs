//! The physical-provenance guard, run by `verify --check source-guards`: only
//! the fronts the person touches name `PhysicalFront`, which attests that the
//! person answered. Files are parsed with `syn`, so a comment or a doc link
//! that names it is no finding, and an import under another name is one.
//! `#[cfg(test)]` items and test files are skipped.

use std::path::Path;

use syn::visit::{self, Visit};

use super::guards::{is_cfg_test, is_test_file, item_attrs, token_paths};

/// The type that attests the person's hands.
const FRONT: &str = "PhysicalFront";

/// The files, or the directories they are in, that may name it.
const ALLOWED: &[&str] = &[
    "crates/rig-harness/",
    "plugins/rig-tui/",
    "plugins/rig-companion/",
    "plugins/rig-acp/",
    "plugins/rig-basics/src/print.rs",
    "test-support/rig-harness-test-support/",
];

/// Runs the guard over the Rust files git knows at `root`.
pub(crate) fn check(root: &Path) -> Result<(), String> {
    let arguments = [
        "ls-files",
        "--cached",
        "--others",
        "--exclude-standard",
        "-z",
        "*.rs",
    ];
    let files = super::execute::git_paths(root, &arguments).map_err(|error| error.to_string())?;
    let mut findings = Vec::new();
    for file in files {
        let source = match std::fs::read_to_string(root.join(&file)) {
            Ok(source) => source,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(format!("{file}: {error}")),
        };
        if source.contains(FRONT) {
            findings.extend(offenders(&file, &source)?);
        }
    }
    if findings.is_empty() {
        Ok(())
    } else {
        Err(findings.join("\n"))
    }
}

/// Every place `source`, the file at `file`, names [`FRONT`] and may not.
pub(super) fn offenders(file: &str, source: &str) -> Result<Vec<String>, String> {
    let allowed = ALLOWED.iter().any(|place| match place.ends_with('/') {
        true => file.starts_with(place),
        false => file == *place,
    });
    if allowed || is_test_file(file) || file.starts_with("tests/") {
        return Ok(Vec::new());
    }
    let parsed = syn::parse_file(source).map_err(|error| format!("{file}: {error}"))?;
    let mut names = Names {
        file,
        findings: Vec::new(),
    };
    names.visit_file(&parsed);
    Ok(names.findings)
}

struct Names<'a> {
    file: &'a str,
    findings: Vec<String>,
}

impl Names<'_> {
    fn note(&mut self, name: &str, span: proc_macro2::Span) {
        if name == FRONT {
            self.findings.push(format!(
                "physical-provenance: {}:{}: names `{FRONT}`, which only a front the person \
                 touches may hold; answer without it, or ask with `MinProvenance::Any`",
                self.file,
                span.start().line
            ));
        }
    }
}

impl<'ast> Visit<'ast> for Names<'_> {
    fn visit_item(&mut self, item: &'ast syn::Item) {
        if !is_cfg_test(item_attrs(item)) {
            visit::visit_item(self, item);
        }
    }

    fn visit_ident(&mut self, ident: &'ast proc_macro2::Ident) {
        self.note(&ident.to_string(), ident.span());
    }

    // A macro's tokens are not parsed.
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        let mut paths = Vec::new();
        token_paths(mac.tokens.clone(), &mut Vec::new(), &mut paths);
        for (segments, span) in paths {
            for segment in segments {
                self.note(&segment, span);
            }
        }
        visit::visit_macro(self, mac);
    }
}
