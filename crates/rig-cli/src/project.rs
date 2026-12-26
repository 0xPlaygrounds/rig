//! The generated agent project: `Cargo.toml`, `src/main.rs` and
//! `.cargo/config.toml` under `$RIG_HOME/project` (or `$RIG_HOME/safe-project`
//! for `rig --safe`). It holds exactly the
//! plugins `RIG_HOME/settings.toml` turns on, added as one `PluginGroup`,
//! so turning a plugin on or off rewrites it and the next start rebuilds
//! the agent: only this crate compiles again, and a plugin's own crate the
//! first time it is on. Each file is written
//! only when its contents change, so cargo's fingerprints stay valid, and
//! each names the launcher version, so a new launcher rebuilds the agent.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::path::{Path, PathBuf};

use rig_harness_protocol::Home;
use rig_harness_protocol::config::toml_edit::{Document, Item, Value};
use rig_harness_protocol::config::{BUILT_IN, Extra, Plugins, Source, built_in};
use rig_harness_protocol::fs;

use super::{LONG_VERSION, VERSION};

/// The terminal view, whose plugin alone needs rig-basics' `tui` feature.
/// The other plugins of its crate are parts of it.
const TUI: &str = "rig_tui::TuiPlugin";

/// The window view, whose plugin alone needs rig-tui's `window` feature:
/// the window, renderer and font crates build only with it.
#[cfg(all(test, target_os = "linux"))]
const WINDOW: &str = "rig_tui::WindowPlugin";

/// The generated package's name, and so its binary's.
pub const PACKAGE: &str = "rig-harness-agent";

/// The rig checkout this launcher is built in, when it is built from one:
/// `crates/rig-cli` is two folders below its root.
pub(super) const CHECKOUT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

/// One plugin the generated agent will add.
struct Selected<'a> {
    /// Its permanent settings identifier, recorded as the entity's `Name`.
    plugin: &'a str,
    /// Its Rust type path in the generated `main.rs`.
    type_path: &'a str,
    /// Its permanent logical crate label (`PluginSource.package`).
    krate: &'a str,
    /// The Cargo package providing it.
    package: &'a str,
    /// Cargo features of `package` required by this plugin.
    features: &'a [&'static str],
    /// Source for an extra plugin; `None` for a built-in.
    extra: Option<&'a Source>,
}

/// The dependencies and registrations share the same terminal-view gate.
fn built(plugins: &Plugins) -> impl Iterator<Item = Selected<'_>> {
    let view = plugins.on.iter().any(|plugin| plugin == TUI);
    plugins.on.iter().filter_map(move |plugin| {
        if let Some(it) = built_in(plugin) {
            return (view || it.krate != "rig-tui").then_some(Selected {
                plugin: it.plugin,
                type_path: it.type_path,
                krate: it.krate,
                package: it.package,
                features: it.features,
                extra: None,
            });
        }
        let extra = plugins.extra.iter().find(|extra| extra.plugin == *plugin)?;
        Some(Selected {
            plugin: plugin.as_str(),
            type_path: plugin.as_str(),
            krate: extra.krate.as_str(),
            package: extra.krate.as_str(),
            features: &[],
            extra: Some(&extra.source),
        })
    })
}

/// rig's own plugins that are on by default and build on this target, with
/// no extras: what `rig --safe` builds, whatever `[plugins]` says.
pub fn defaults() -> Plugins {
    let on: Vec<String> = (BUILT_IN.iter())
        .filter(|built_in| built_in.on && built_in.available())
        .map(|built_in| built_in.plugin.to_owned())
        .collect();
    Plugins {
        own: on.clone(),
        on,
        ..Plugins::default()
    }
}

/// Where the agent project gets the `rig-harness` crate from.
pub enum RigSource {
    /// A rig checkout, by path.
    Local(PathBuf),
    /// crates.io, at this launcher's exact version.
    Registry,
}

impl RigSource {
    /// `source`, the launch's `RIG_SOURCE`, when set; else the checkout
    /// this launcher was installed from (`cargo install --path`), when it
    /// is still there; else crates.io. A checkout in cargo's own cache
    /// (`cargo install --git`) does not count: cargo may delete it at any
    /// time.
    pub fn detect(source: Option<&Path>) -> Result<Self, Box<dyn Error>> {
        if let Some(checkout) = source.map(Path::to_path_buf) {
            if !is_checkout(&checkout) {
                return Err(format!(
                    "RIG_SOURCE={} is not a rig checkout: it has no crates/rig-harness/Cargo.toml",
                    checkout.display()
                )
                .into());
            }
            return Ok(Self::Local(checkout));
        }
        let installed_from = std::path::absolute(CHECKOUT)?;
        let cargo_home = std::env::var_os("CARGO_HOME")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::home_dir().map(|home| home.join(".cargo")));
        let in_cargo_cache = cargo_home.is_some_and(|cargo| installed_from.starts_with(cargo));
        Ok(if is_checkout(&installed_from) && !in_cargo_cache {
            Self::Local(installed_from)
        } else {
            Self::Registry
        })
    }

    /// Fails when this is crates.io and the launcher was built from
    /// `commit` (empty for none, a crates.io package): its generated agent
    /// needs that commit's crates, which crates.io's release may not be.
    pub fn check(&self, commit: &str) -> Result<(), Box<dyn Error>> {
        if matches!(self, Self::Local(_)) || commit.is_empty() {
            return Ok(());
        }
        Err(format!(
            "rig {LONG_VERSION} was built from a rig checkout that is gone or in cargo's cache \
             (`cargo install --git`), so its agent cannot build from crates.io's rig {VERSION}: \
             run `cargo install --path .` in a checkout you keep, or set \
             RIG_SOURCE to one"
        )
        .into())
    }
}

fn is_checkout(path: &Path) -> bool {
    path.join("crates/rig-harness/Cargo.toml").is_file()
}

/// The rig crates every agent has: rig-harness and the rig crates it
/// depends on. A plugin may depend on each, and the agent and its plugins
/// must share them: one copy of each in the agent's dependency graph.
pub const CORE_CRATES: [&str; 7] = [
    "rig-core",
    "rig-ecs",
    "rig-harness",
    "rig-harness-protocol",
    "rig-http",
    "rig-memory",
    "rig-tools",
];

/// The directory of the rig crate `name` in `checkout`: the checkout itself
/// for the `rig` facade, else `crates/<name>` or `plugins/<name>`.
pub fn crate_dir(checkout: &Path, name: &str) -> Option<PathBuf> {
    if name == "rig" {
        return Some(checkout.to_path_buf());
    }
    ["crates", "plugins"]
        .into_iter()
        .map(|folder| checkout.join(folder).join(name))
        .find(|directory| directory.join("Cargo.toml").is_file())
}

/// The rig crates the agent uses: [`CORE_CRATES`], the crates of rig's
/// plugins that are on, the rig crates an extra crate on by path depends
/// on, and the rig crates turned on by their active dependencies and
/// features. Without a checkout, [`CORE_CRATES`] and the crates of rig's
/// plugins on. Fails when one of those crates' `Cargo.toml` cannot be read.
fn rig_crates(
    built_ins: &BTreeMap<&str, BTreeSet<&str>>,
    plugins: &Plugins,
    source: &RigSource,
) -> Result<BTreeSet<String>, Box<dyn Error>> {
    let mut used: BTreeSet<String> = CORE_CRATES.map(str::to_owned).into();
    let RigSource::Local(checkout) = source else {
        used.extend(built_ins.keys().map(|name| (*name).to_owned()));
        return Ok(used);
    };
    let mut pending: Vec<(String, bool, BTreeSet<String>)> = built_ins
        .iter()
        .map(|(&name, feats)| {
            (
                name.to_owned(),
                name != "rig-basics",
                feats.iter().map(|feat| (*feat).to_owned()).collect(),
            )
        })
        .collect();
    for extra in plugins.extras_on() {
        if let Source::Path(directory) = &extra.source {
            pending.extend(active_dependencies(directory, true, &BTreeSet::new())?);
        }
    }
    let mut seen: BTreeMap<String, (bool, BTreeSet<String>)> = BTreeMap::new();
    while let Some((name, default_features, feats)) = pending.pop() {
        let Some(directory) = crate_dir(checkout, &name) else {
            continue;
        };
        used.insert(name.clone());
        let first = !seen.contains_key(&name);
        let entry = seen.entry(name).or_default();
        let mut changed = first;
        if default_features && !entry.0 {
            entry.0 = true;
            changed = true;
        }
        for feat in feats {
            if entry.1.insert(feat) {
                changed = true;
            }
        }
        if changed && directory.starts_with(checkout.join("plugins")) {
            pending.extend(active_dependencies(&directory, entry.0, &entry.1)?);
        }
    }
    Ok(used)
}

/// A crate's `Cargo.toml`, parsed with where each value is written.
pub struct Manifest {
    /// The file it was read from.
    pub file: PathBuf,
    /// Its text, parsed.
    pub document: Document<String>,
}

impl Manifest {
    /// The `Cargo.toml` of `directory`. The error names the file and says
    /// why: the operating system's error, or the TOML error.
    pub fn read(directory: &Path) -> Result<Self, Box<dyn Error>> {
        let file = directory.join("Cargo.toml");
        let text = fs::read_to_string(&file)?;
        let document = (Document::parse(text))
            .map_err(|error| format!("{} is not TOML: {error}", file.display()))?;
        Ok(Self { file, document })
    }

    fn item(&self, keys: &[&str]) -> Option<&Item> {
        keys.iter()
            .try_fold(self.document.as_item(), |item, key| item.get(key))
    }

    /// The string at `keys`, such as `package.name`.
    pub fn string(&self, keys: &[&str]) -> Option<String> {
        self.item(keys)?.as_str().map(str::to_owned)
    }

    /// Visits each dependency where its source and version are written.
    pub fn visit_dependencies(
        &self,
        kinds: &[&str],
        mut visit: impl FnMut(&Self, &str, &str, &Item),
    ) {
        let workspace = std::cell::LazyCell::new(|| self.workspace());
        self.dependencies(kinds, |table, key, item| {
            if item.get("workspace").and_then(Item::as_bool) != Some(true) {
                visit(self, table, key, item);
            } else if let Some(workspace) = workspace.as_ref()
                && let Some(item) = workspace.item(&["workspace", "dependencies", key])
            {
                visit(workspace, "workspace.dependencies", key, item);
            }
        });
    }

    /// Visit named path dependencies depth first. The caller decides which
    /// packages are new, by package name or directory. Cargo reports unreadable ones.
    pub fn walk(&self, kinds: &[&str], new: &mut dyn FnMut(String, PathBuf, &Manifest) -> bool) {
        self.visit_dependencies(kinds, |origin, _, _, item| {
            let Some(path) = item.get("path").and_then(Item::as_str) else {
                return;
            };
            let Some(base) = origin.file.parent() else {
                return;
            };
            let dir = lexical(&base.join(path));
            if let Ok(child) = Self::read(&dir)
                && let Some(name) = child.string(&["package", "name"])
                && new(name, dir, &child)
            {
                child.walk(kinds, new);
            }
        });
    }

    fn workspace(&self) -> Option<Self> {
        let directory = self.file.parent()?;
        if let Some(path) = self.string(&["package", "workspace"]) {
            return Self::read(&lexical(&directory.join(path))).ok();
        }
        directory
            .ancestors()
            .filter_map(|dir| Self::read(dir).ok())
            .find(|manifest| manifest.document.get("workspace").is_some())
    }

    /// Root declarations followed by target declarations, including every target.
    fn dependencies(&self, kinds: &[&str], mut visit: impl FnMut(&str, &str, &Item)) {
        let targets = self.document.get("target").and_then(Item::as_table_like);
        let targets = targets.into_iter().flat_map(|table| table.iter());
        for (target, item) in std::iter::once((None, self.document.as_item()))
            .chain(targets.map(|(name, item)| (Some(name), item)))
        {
            for &kind in kinds {
                let Some(table) = item.get(kind).and_then(Item::as_table_like) else {
                    continue;
                };
                let header = target.map(|name| format!("target.{}.{kind}", quoted_key(name)));
                for (key, value) in table.iter() {
                    visit(header.as_deref().unwrap_or(kind), key, value);
                }
            }
        }
    }
}

/// `key` as a dotted header writes it: quoted when it is not bare.
fn quoted_key(key: &str) -> String {
    let bare = key
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if bare {
        key.to_owned()
    } else {
        format!("'{key}'")
    }
}

struct DepSpec {
    package: String,
    optional: bool,
    default_features: bool,
    features: BTreeSet<String>,
}

/// Dependencies of the crate in `directory` that are active when built with
/// `default_features` and `enabled_features`, including optional dependencies
/// turned on by `[features]`.
fn active_dependencies(
    directory: &Path,
    default_features: bool,
    enabled_features: &BTreeSet<String>,
) -> Result<Vec<(String, bool, BTreeSet<String>)>, Box<dyn Error>> {
    let manifest = Manifest::read(directory)?;
    let workspace = std::cell::LazyCell::new(|| manifest.workspace());
    let mut deps: BTreeMap<String, DepSpec> = BTreeMap::new();
    manifest.dependencies(&["dependencies"], |_, key, item| {
        let ws = if item.get("workspace").and_then(Item::as_bool) == Some(true) {
            workspace
                .as_ref()
                .and_then(|ws| ws.item(&["workspace", "dependencies", key]))
        } else {
            None
        };
        let package = item
            .get("package")
            .and_then(Item::as_str)
            .or_else(|| ws.and_then(|w| w.get("package")).and_then(Item::as_str))
            .unwrap_or(key)
            .to_owned();
        let optional = item.get("optional").and_then(Item::as_bool) == Some(true);
        let ws_default = ws
            .and_then(|w| w.get("default-features"))
            .and_then(Item::as_bool)
            .unwrap_or(true);
        let dep_default = item
            .get("default-features")
            .and_then(Item::as_bool)
            .unwrap_or(ws_default);
        let mut dep_features = BTreeSet::new();
        for src in [ws, Some(item)].into_iter().flatten() {
            if let Some(arr) = src.get("features").and_then(Item::as_array) {
                dep_features.extend(arr.iter().filter_map(|v| v.as_str().map(str::to_owned)));
            }
        }
        deps.entry(key.to_owned())
            .and_modify(|existing| {
                existing.optional &= optional;
                existing.default_features |= dep_default;
                existing.features.extend(dep_features.iter().cloned());
            })
            .or_insert(DepSpec {
                package,
                optional,
                default_features: dep_default,
                features: dep_features,
            });
    });

    let mut feature_table: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if let Some(table) = manifest
        .document
        .get("features")
        .and_then(Item::as_table_like)
    {
        for (feat, value) in table.iter() {
            if let Some(arr) = value.as_array() {
                feature_table.insert(
                    feat.to_owned(),
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect(),
                );
            }
        }
    }

    let mut enabled_deps: BTreeSet<String> = deps
        .iter()
        .filter(|(_, spec)| !spec.optional)
        .map(|(key, _)| key.clone())
        .collect();
    let mut queue: Vec<String> = enabled_features.iter().cloned().collect();
    if default_features && feature_table.contains_key("default") {
        queue.push("default".to_owned());
    }
    let mut seen_features = BTreeSet::new();
    let mut forwarded: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut weak_forwarded: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    while let Some(feat) = queue.pop() {
        if !seen_features.insert(feat.clone()) {
            continue;
        }
        if let Some(entries) = feature_table.get(&feat) {
            for entry in entries {
                if let Some(dep) = entry.strip_prefix("dep:") {
                    if deps.contains_key(dep) {
                        enabled_deps.insert(dep.to_owned());
                    }
                } else if let Some((dep, sub)) = entry.split_once("?/") {
                    weak_forwarded
                        .entry(dep.to_owned())
                        .or_default()
                        .insert(sub.to_owned());
                } else if let Some((dep, sub)) = entry.split_once('/') {
                    if deps.contains_key(dep) {
                        enabled_deps.insert(dep.to_owned());
                        forwarded
                            .entry(dep.to_owned())
                            .or_default()
                            .insert(sub.to_owned());
                    }
                    if feature_table.contains_key(dep) {
                        queue.push(dep.to_owned());
                    }
                } else if feature_table.contains_key(entry) {
                    queue.push(entry.clone());
                } else if deps.contains_key(entry) {
                    enabled_deps.insert(entry.clone());
                }
            }
        }
    }

    let mut out = Vec::with_capacity(enabled_deps.len());
    for key in enabled_deps {
        let Some(spec) = deps.get(&key) else {
            continue;
        };
        let mut feats = spec.features.clone();
        if let Some(extra) = forwarded.get(&key) {
            feats.extend(extra.iter().cloned());
        }
        if let Some(extra) = weak_forwarded.get(&key) {
            feats.extend(extra.iter().cloned());
        }
        out.push((spec.package.clone(), spec.default_features, feats));
    }
    Ok(out)
}

/// The names of the dependencies the crate in `directory` always has: the
/// keys of its `[dependencies]` tables, its target-specific ones included,
/// without the optional ones.
#[cfg(test)]
fn dependencies(directory: &Path) -> Result<Vec<String>, Box<dyn Error>> {
    let manifest = Manifest::read(directory)?;
    let mut names = Vec::new();
    manifest.dependencies(&["dependencies"], |_, name, item| {
        if item.get("optional").and_then(Item::as_bool) != Some(true) {
            names.push(name.to_owned());
        }
    });
    Ok(names)
}

/// What is wrong with `extra` when it is a crate of a rig checkout listed
/// by path while the agent's rig crates come from elsewhere (`source`): it
/// would bring a second copy of each rig crate it uses.
pub fn foreign_rig_crate(extra: &Extra, source: &RigSource) -> Option<String> {
    let Source::Path(directory) = &extra.source else {
        return None;
    };
    // Through symlinks and `..`, so an alias of the directory is the same. A
    // directory that is not there is no crate of a checkout; cargo says so.
    let resolve = |path: &Path| fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let directory = fs::canonicalize(directory).ok()?;
    let checkout = directory
        .parent()
        .filter(|folder| folder.ends_with("plugins") || folder.ends_with("crates"))?
        .parent()
        .filter(|checkout| is_checkout(checkout))?;
    let agent = match source {
        RigSource::Local(own) if resolve(own) == checkout => return None,
        RigSource::Local(own) => format!("the rig checkout {}", own.display()),
        RigSource::Registry => format!("crates.io at rig {VERSION}"),
    };
    let name = &extra.krate;
    let checkout = checkout.display();
    let entry = if BUILT_IN
        .iter()
        .any(|built_in| built_in.krate == name || built_in.package == name)
    {
        "Its plugins are rig's own: name them in `[plugins] enable` instead, or build"
    } else {
        "rig ships no crate of that name; build"
    };
    Some(format!(
        "`{name}` is listed by path from the rig checkout {checkout}, but the agent's rig \
         crates come from {agent}, so it would bring a second copy of them. {entry} the agent \
         from that checkout with RIG_SOURCE={checkout}."
    ))
}

/// The `[patch.crates-io]` table that builds the rig crates `used` from
/// `checkout`, so a plugin that names their crates.io release (as `rig
/// plugin new` writes it) uses the agent's own. It names only crates the
/// agent uses, since cargo warns about a patch nothing uses.
pub fn rig_patch(checkout: &Path, used: &BTreeSet<String>) -> String {
    let mut text = String::from("[patch.crates-io]\n");
    for name in used {
        if let Some(directory) = crate_dir(checkout, name) {
            text.push_str(&format!(
                "{name} = {{ path = {} }}\n",
                quoted_path(&directory)
            ));
        }
    }
    text
}

/// The version of the rig crates the agent is built from: the checkout's
/// workspace version, else this launcher's.
pub fn rig_version(source: &RigSource) -> String {
    let RigSource::Local(checkout) = source else {
        return VERSION.to_owned();
    };
    Manifest::read(checkout)
        .ok()
        .and_then(|manifest| manifest.string(&["workspace", "package", "version"]))
        .unwrap_or_else(|| VERSION.to_owned())
}

/// The agent project `rig --safe` builds rig's default plugins in, apart
/// from [`Home::project`] so neither build changes the other's lock files.
/// Both build into [`Home::target`], so each reuses the other's dependencies.
pub fn safe_project(home: &Home) -> PathBuf {
    home.root().join("safe-project")
}

/// Writes the agent project at `project` with the plugins on of `plugins`,
/// calling `before_write` once inputs are validated and before creating
/// `project`. Returns the rig crates to check for duplicate copies.
///
/// # Errors
///
/// When the project or its target directory holds a line break, where
/// cargo cannot build (build scripts' paths pass through line-based
/// output), or a file cannot be read or written.
pub(super) fn generate(
    home: &Home,
    project: &Path,
    plugins: &Plugins,
    source: &RigSource,
    before_write: impl FnOnce(),
) -> Result<BTreeSet<String>, Box<dyn Error>> {
    let target = home.target();
    let broken = [project, target.as_path()]
        .into_iter()
        .find(|path| path.to_string_lossy().contains(['\n', '\r']));
    if let Some(path) = broken {
        return Err(format!(
            "the agent's path {path:?} holds a line break, and cargo cannot build there; \
             set RIG_HOME to a path without one"
        )
        .into());
    }
    let (manifest, used) = manifest(home, plugins, source)?;
    let checkout_lock = match source {
        RigSource::Local(checkout) => Some(fs::read(checkout.join("Cargo.lock"))?),
        RigSource::Registry => None,
    };
    before_write();
    write_if_changed(&project.join("Cargo.toml"), &manifest)?;
    write_if_changed(
        &project.join("src/main.rs"),
        &main_rs(home, plugins, source),
    )?;
    write_if_changed(&project.join(".cargo/config.toml"), &cargo_config(home))?;
    // A checkout's lock seeds the versions CI tested, again whenever it
    // changes, so a version switch builds offline with that version's lock.
    let lock = project.join("Cargo.lock");
    // The seed records the checkout lock the project's lock started from;
    // a build from crates.io resolves the lock anew, so it drops the seed.
    let seed = project.join("Cargo.lock.seed");
    match checkout_lock {
        Some(checkouts) => {
            if !lock.exists() || fs::read(&seed).ok().as_deref() != Some(checkouts.as_slice()) {
                fs::write(&lock, &checkouts)?;
                fs::write(&seed, checkouts)?;
            }
        }
        None => {
            fs::optional(fs::remove_file(&seed))?;
        }
    }
    Ok(used)
}

fn manifest(
    home: &Home,
    plugins: &Plugins,
    source: &RigSource,
) -> Result<(String, BTreeSet<String>), Box<dyn Error>> {
    // The path's `Debug` form escapes a line break, so the header, as
    // main.rs's, stays one line.
    let mut text = format!(
        "# Generated by rig {VERSION} from {:?}. `rig build` and /reload rewrite this file.\n\
         [package]\n\
         name = \"{PACKAGE}\"\n\
         version = \"0.0.0\"\n\
         edition = \"2024\"\n\
         publish = false\n\
         \n\
         # Its own workspace, so a RIG_HOME inside another workspace still builds.\n\
         [workspace]\n\
         \n\
         [dependencies]\n",
        home.settings()
    );
    let mut built_ins: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for item in built(plugins).filter(|item| item.extra.is_none()) {
        let features = built_ins.entry(item.package).or_default();
        features.extend(item.features.iter().copied());
    }
    // Only terminal builds need tool renderers.
    if built_ins.contains_key("rig-tui")
        && let Some(basics) = built_ins.get_mut("rig-basics")
    {
        basics.insert("tui");
    }
    for name in ["rig-harness"].into_iter().chain(built_ins.keys().copied()) {
        let mut from = rig_source(source, name)?;
        if name == "rig-basics" {
            from.push_str(", default-features = false");
        }
        if let Some(features) = built_ins.get(name)
            && !features.is_empty()
        {
            let list: Vec<String> = features.iter().map(|feat| quoted(feat)).collect();
            from.push_str(&format!(", features = [{}]", list.join(", ")));
        }
        text.push_str(&format!("{name} = {{ {from} }}\n"));
    }
    let mut listed: BTreeSet<String> = ["rig-harness"]
        .into_iter()
        .chain(built_ins.keys().copied())
        .map(|name| name.replace('_', "-"))
        .collect();
    for extra in plugins.extras_on() {
        let normalized = extra.krate.replace('_', "-");
        if normalized == "rig-harness"
            || built_ins
                .keys()
                .any(|name| name.replace('_', "-") == normalized)
        {
            return Err(format!(
                "extra plugin `{}` uses crate `{}`, which collides with a built-in package",
                extra.plugin, extra.krate
            )
            .into());
        }
        // A crate with several plugins is one dependency.
        if !listed.insert(normalized) {
            continue;
        }
        let from = match &extra.source {
            Source::Path(path) => {
                if let Some(problem) = foreign_rig_crate(extra, source) {
                    return Err(problem.into());
                }
                format!("path = {}", quoted_path(path))
            }
            Source::Git { url, branch, rev } => {
                let mut from = format!("git = {}", quoted(url));
                if let Some(branch) = branch {
                    from.push_str(&format!(", branch = {}", quoted(branch)));
                }
                if let Some(rev) = rev {
                    from.push_str(&format!(", rev = {}", quoted(rev)));
                }
                from
            }
            Source::Version(version) => format!("version = {}", quoted(version)),
        };
        text.push_str(&format!("{} = {{ {from} }}\n", extra.krate));
    }
    let used = rig_crates(&built_ins, plugins, source)?;
    profile(&mut text, plugins, source, &used);
    Ok((text, used))
}

/// Patch checkout packages and keep line tables for all editable dependencies.
fn profile(text: &mut String, plugins: &Plugins, source: &RigSource, used: &BTreeSet<String>) {
    let empty = BTreeSet::new();
    let patched = if let RigSource::Local(checkout) = source {
        text.push('\n');
        text.push_str(&rig_patch(checkout, used));
        used
    } else {
        &empty
    };
    let mut edited = BTreeSet::new();
    for extra in plugins.extras_on() {
        if !matches!(extra.source, Source::Version(_)) && !patched.contains(&extra.krate) {
            edited.insert(extra.krate.clone());
        }
        if let Source::Path(directory) = &extra.source
            && let Ok(root) = Manifest::read(directory)
        {
            root.walk(&["dependencies"], &mut |name, _, _| {
                !patched.contains(&name) && edited.insert(name)
            });
        }
    }
    text.push_str(
        "\n[profile.dev]\ndebug = \"line-tables-only\"\n\
         \n[profile.dev.package.\"*\"]\nopt-level = 3\ndebug = false\n\
         debug-assertions = false\noverflow-checks = false\n",
    );
    for name in patched.union(&edited) {
        text.push_str(&format!(
            "\n[profile.dev.package.{name}]\nopt-level = 1\ndebug = \"line-tables-only\"\n"
        ));
    }
}

/// `path` with each `..` taking out the component before it, as a
/// manifest's relative path reads it.
pub fn lexical(path: &Path) -> PathBuf {
    let mut clean = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::ParentDir if clean.pop() => {}
            component => clean.push(component),
        }
    }
    clean
}

/// The dependency source of the rig crate `name`: its directory in the
/// checkout, else this launcher's exact version on crates.io.
fn rig_source(source: &RigSource, name: &str) -> Result<String, Box<dyn Error>> {
    Ok(match source {
        RigSource::Local(checkout) => {
            let directory = crate_dir(checkout, name).ok_or_else(|| {
                format!(
                    "the rig checkout {} has no crates/{name} or plugins/{name}, which this \
                     launcher builds the agent with; build it with the launcher of that checkout",
                    checkout.display()
                )
            })?;
            format!("path = {}", quoted_path(&directory))
        }
        RigSource::Registry => format!("version = \"={VERSION}\""),
    })
}

/// Where the rig crate `name` comes from, as the agent's `PluginSource`
/// of a plugin names it: `path <directory>` or `version <version>`.
fn rig_origin(source: &RigSource, name: &str) -> String {
    match source {
        RigSource::Local(checkout) => crate_dir(checkout, name)
            .map(|directory| format!("path {}", directory.display()))
            .unwrap_or_default(),
        RigSource::Registry => format!("version {VERSION}"),
    }
}

/// The agent: the harness, then the plugins it builds, in their order, as the
/// `PluginGroup` `Chosen` of [`rig_harness::Loaded`] plugins;
/// `rig_harness::run` runs it, or describes what its plugins add when the
/// launcher asks.
fn main_rs(home: &Home, plugins: &Plugins, source: &RigSource) -> String {
    let mut text = format!(
        "// Generated by rig {VERSION} from {:?}. `rig build` and /reload rewrite this file.\n\
         fn main() -> rig_harness::AppExit {{\n    \
             let mut app = rig_harness::App::new();\n    \
             // A failing system, observer or command from a plugin is logged.\n    \
             app.set_error_handler(rig_harness::error::warn);\n    \
             // Bevy's base and the headless loop come first, so the agent runs on\n    \
             // their clock and a windowing plugin added later can replace the loop.\n    \
             app.add_plugins((rig_harness::HeadlessPlugins, rig_harness::RigHarnessPlugins, Chosen));\n    \
             // A debug build warns at start of agent-loop systems left unordered.\n    \
             #[cfg(debug_assertions)]\n    \
             rig_harness::check_stages_at_start(&mut app);\n    \
             // Runs the app, or describes it when the launcher asks.\n    \
             rig_harness::run(app)\n\
         }}\n\
         \n\
         /// The plugins settings.toml turns on, in the order the agent adds them.\n\
         struct Chosen;\n\
         \n\
         impl rig_harness::PluginGroup for Chosen {{\n    \
             fn build(self) -> rig_harness::PluginGroupBuilder {{\n        \
                 rig_harness::PluginGroupBuilder::start::<Self>()\n",
        home.settings(),
    );
    for item in built(plugins) {
        let from = item
            .extra
            .map_or_else(|| rig_origin(source, item.package), Source::to_string);
        let named = if item.type_path == item.plugin {
            String::new()
        } else {
            format!(".named({:?})", item.plugin)
        };
        text.push_str(&format!(
            "            .add(rig_harness::Loaded::<{}>::new({:?}, {:?}){named})\n",
            item.type_path, item.krate, from
        ));
    }
    text.push_str("    }\n}\n");
    text
}

/// cargo's settings: the target directory. `CARGO_BUILD_JOBS` sets the
/// jobs, as for any cargo build.
fn cargo_config(home: &Home) -> String {
    format!(
        "# Generated by rig {VERSION}.\n[build]\ntarget-dir = {}\n",
        quoted_path(&home.target())
    )
}

/// Writes `contents` to `path` unless it already holds them.
pub fn write_if_changed(path: &Path, contents: &str) -> Result<(), Box<dyn Error>> {
    if fs::read_to_string(path).is_ok_and(|current| current == contents) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, contents)?;
    Ok(())
}

/// `path` as a TOML string.
pub fn quoted_path(path: &Path) -> String {
    quoted(&path.to_string_lossy())
}

/// `text` as a TOML string.
pub fn quoted(text: &str) -> String {
    Value::from(text).to_string()
}

#[cfg(test)]
mod tests;
