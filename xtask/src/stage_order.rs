//! `check-stage-order`: every plugin that adds systems to the agent loop's
//! stages is checked to have them ordered against the default plugins' and
//! against each other. One of rig's own is, when `built_in_plugins!` lists it:
//! `rig-defaults-test-support` builds the agent with every plugin listed there
//! and fails on two that write the same data in no order. Any other has a test
//! of its own that calls `rig_defaults_test_support::assert_stages_ordered`
//! (or invokes `stages_ordered_test!`), or `assert_stages_ordered_replacing`
//! for a plugin that replaces a default.
//!
//! A plugin is a module at the top of its crate: `src/<plugin>.rs` and the
//! files under `src/<plugin>/`. It adds stage systems when a file it ships
//! calls `.add_systems(AgentPass, …)`. Test-only files are told apart as
//! `check-test-layout` tells them; source is parsed with `syn`, so a
//! comment or a string naming either call does not count.

use std::path::{Path, PathBuf};

use rig_harness_protocol::config::BUILT_IN;
use syn::visit::{self, Visit};
use syn::{Expr, ExprCall, ExprMethodCall};

/// The plugins outside `plugins/`, written as another crate writes them.
const EXAMPLES: &str = "examples/plugins";

/// A workspace of its own, which the agent of a rig checkout never adds.
const STANDALONE: &str = "rig-voice";

/// The listed plugin the test of every listed one leaves out, as it builds
/// the SQL stores.
const LEFT_OUT: &str = "rig_db_sessions::";

/// The fewest modules with stage systems there must be to have looked at.
const FEWEST: usize = 12;

/// A module at the top of a plugin crate.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Module {
    /// Where it is, such as `plugins/rig-basics/src/compaction`.
    name: String,
    /// What the paths of its types start with, such as
    /// `rig_basics::compaction::`.
    path: String,
    /// `src/<module>.rs` and every `.rs` file under `src/<module>/`.
    files: Vec<PathBuf>,
}

/// Run the check over the crates in `plugins/` and [`EXAMPLES`] under
/// `workspace`.
pub(crate) fn check(workspace: &Path) -> Result<(), String> {
    let plugins = workspace.join("plugins");
    let mut crates = vec![EXAMPLES.to_owned()];
    for entry in read(&plugins)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name != STANDALONE && plugins.join(&name).join("src").is_dir() {
            crates.push(format!("plugins/{name}"));
        }
    }
    let mut modules = Vec::new();
    for krate in &crates {
        modules.extend(modules_of(workspace, krate)?);
    }
    modules.sort();
    let mut found = 0;
    let mut unchecked = Vec::new();
    for module in &modules {
        let mut parsed = Vec::new();
        for path in &module.files {
            let source = std::fs::read_to_string(path)
                .map_err(|error| format!("could not read {}: {error}", path.display()))?;
            let file = syn::parse_file(&source)
                .map_err(|error| format!("could not parse {}: {error}", path.display()))?;
            parsed.push((path.clone(), file));
        }
        let test_only = crate::test_layout::test_only_files(&parsed);
        let files = parsed
            .iter()
            .map(|(path, file)| (file, test_only.contains(path)));
        let Some(tested) = tests_its_stages(files) else {
            continue;
        };
        found += 1;
        if !tested && !listed(&module.path) {
            unchecked.push(format!("  {}", module.name));
        }
    }
    if found < FEWEST {
        return Err(format!(
            "found only {found} plugins with agent-loop systems; refusing to pass vacuously"
        ));
    }
    if unchecked.is_empty() {
        println!("ok: every plugin with stage systems has their order checked ({found} plugins)");
        return Ok(());
    }
    Err(format!(
        "these plugins add agent-loop systems, `built_in_plugins!` does not list them, and no \
         test of theirs calls `rig_defaults_test_support::assert_stages_ordered`:\n{}",
        unchecked.join("\n")
    ))
}

/// Whether `built_in_plugins!` lists a plugin whose type is under `path`,
/// one the test of every listed plugin adds.
fn listed(path: &str) -> bool {
    !path.starts_with(LEFT_OUT) && BUILT_IN.iter().any(|it| it.plugin.starts_with(path))
}

fn read(dir: &Path) -> Result<impl Iterator<Item = Result<std::fs::DirEntry, String>>, String> {
    let shown = dir.display().to_string();
    let failed = move |error: std::io::Error| format!("could not read {shown}: {error}");
    let entries = std::fs::read_dir(dir).map_err(&failed)?;
    Ok(entries.map(move |entry| entry.map_err(&failed)))
}

/// The modules at the top of the crate in the folder `krate` of
/// `workspace`, but its `lib.rs` and the tests of that, which
/// `check-test-layout` has declared as such.
fn modules_of(workspace: &Path, krate: &str) -> Result<Vec<Module>, String> {
    let src = workspace.join(krate).join("src");
    let ident = krate.rsplit('/').next().unwrap_or(krate).replace('-', "_");
    let mut modules = Vec::new();
    for entry in read(&src)? {
        let path = entry?.path();
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        if stem == "tests" {
            continue;
        }
        let folder = src.join(stem);
        let mut files = Vec::new();
        if path.extension().is_some_and(|ext| ext == "rs") {
            if stem == "lib" {
                continue;
            }
            files.push(path.clone());
        } else if !folder.join("mod.rs").is_file() {
            // The folder of a `src/<module>.rs`, read with it.
            continue;
        }
        if folder.is_dir() {
            files.extend(crate::support::files_under(&folder, Some("rs"))?);
        }
        modules.push(Module {
            name: format!("{krate}/src/{stem}"),
            path: format!("{ident}::{stem}::"),
            files,
        });
    }
    Ok(modules)
}

/// Whether a test of a plugin of these files, each with whether it is
/// test-only, checks the order of its stage systems; `None` when it ships no
/// stage systems.
fn tests_its_stages<'a>(files: impl IntoIterator<Item = (&'a syn::File, bool)>) -> Option<bool> {
    let mut shipped = Calls::default();
    let mut tests = Calls::default();
    for (file, test_only) in files {
        let calls = if test_only { &mut tests } else { &mut shipped };
        calls.visit_file(file);
    }
    shipped.add_stage_systems.then_some(tests.check_stage_order)
}

/// The two calls the check looks for, seen in some files.
#[derive(Default)]
struct Calls {
    /// `.add_systems(AgentPass, …)`.
    add_stage_systems: bool,
    /// `assert_stages_ordered(…)`, `assert_stages_ordered_replacing(…)` or
    /// `stages_ordered_test!(…)`.
    check_stage_order: bool,
}

impl<'ast> Visit<'ast> for Calls {
    fn visit_expr_method_call(&mut self, call: &'ast ExprMethodCall) {
        if call.method == "add_systems" && call.args.first().is_some_and(names("AgentPass")) {
            self.add_stage_systems = true;
        }
        visit::visit_expr_method_call(self, call);
    }

    fn visit_expr_call(&mut self, call: &'ast ExprCall) {
        if names("assert_stages_ordered")(&call.func)
            || names("assert_stages_ordered_replacing")(&call.func)
        {
            self.check_stage_order = true;
        }
        visit::visit_expr_call(self, call);
    }

    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if mac
            .path
            .segments
            .last()
            .is_some_and(|segment| segment.ident == "stages_ordered_test")
        {
            self.check_stage_order = true;
        }
        visit::visit_macro(self, mac);
    }
}

/// Whether an expression is a path ending in `name`.
fn names(name: &str) -> impl Fn(&Expr) -> bool + '_ {
    move |expr| {
        matches!(expr, Expr::Path(path)
            if path.path.segments.last().is_some_and(|segment| segment.ident == name))
    }
}

#[cfg(test)]
mod tests;
