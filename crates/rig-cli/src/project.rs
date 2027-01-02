//! The generated agent project: `Cargo.toml`, `src/main.rs` and
//! `.cargo/config.toml` under `$RIG_HOME/project` (or `$RIG_HOME/safe-project`
//! for `rig --safe`). It holds exactly the
//! plugins `RIG_HOME/settings.toml` turns on, added as one `PluginGroup`,
//! so turning a plugin on or off rewrites it and the next start rebuilds
//! the agent and any packages whose features changed. Each file is written
//! only when its contents change, so cargo's fingerprints stay valid, and
//! each names the launcher version, so a new launcher rebuilds the agent.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::path::{Path, PathBuf};

use rig_harness_protocol::Home;
use rig_harness_protocol::config::toml_edit::{Document, Item, Value};
use rig_harness_protocol::config::{BUILT_IN, BuiltIn, Extra, Plugins, Source, area, built_in};
use rig_harness_protocol::fs;

use super::{LONG_VERSION, VERSION};

/// The terminal view, whose plugin alone needs rig-basics' `tui` feature.
/// The other plugins of its crate are parts of it.
const TUI: &str = "rig_tui::TuiPlugin";

/// The plugins of rig-basics that its `tui` feature gates: without the
/// terminal view they are not there to add.
const IN_VIEW: [&str; 2] = [
    "rig_basics::multiplexer::MultiplexerPlugin",
    "rig_basics::orchestrator::OrchestratorPlugin",
];

/// The window view requests rig-tui's `window` feature directly. Both desktop
/// plugins enable it through rig-computer-use's dependency on rig-tui.
const WINDOW: &str = "rig_tui::WindowPlugin";

/// Bundled plugins use their module's feature. The window view is the
/// one feature-gated plugin at a crate root.
fn feature(plugin: &BuiltIn) -> Option<String> {
    match (plugin.krate, area(plugin.plugin)) {
        ("rig-plugins" | "rig-linear", Some(module)) => Some(module.replace('_', "-")),
        ("rig-mcp-client", Some("acp")) => Some("acp".to_owned()),
        _ if plugin.plugin == WINDOW => Some("window".to_owned()),
        _ => None,
    }
}

/// The generated package's name, and so its binary's.
pub const PACKAGE: &str = "rig-harness-agent";

/// The rig checkout this launcher is built in, when it is built from one:
/// `crates/rig-cli` is two folders below its root.
pub(super) const CHECKOUT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

/// The dependencies and registrations share the same terminal-view gate.
pub(super) fn built(plugins: &Plugins) -> impl Iterator<Item = &'static BuiltIn> + '_ {
    let view = plugins.on.iter().any(|plugin| plugin == TUI);
    plugins
        .on
        .iter()
        .filter_map(|name| built_in(name))
        .filter(move |it| view || (it.krate != "rig-tui" && !IN_VIEW.contains(&it.plugin)))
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
/// on, and what each of those that is a plugin crate depends on in turn.
/// Without a checkout, [`CORE_CRATES`] and the crates of rig's plugins on.
/// Fails when one of those crates' `Cargo.toml` cannot be read.
fn rig_crates(
    built_ins: BTreeMap<String, BTreeSet<String>>,
    plugins: &Plugins,
    source: &RigSource,
) -> Result<BTreeSet<String>, Box<dyn Error>> {
    let mut used: BTreeSet<String> = CORE_CRATES.map(str::to_owned).into();
    let RigSource::Local(checkout) = source else {
        used.extend(built_ins.into_keys());
        return Ok(used);
    };
    let mut pending: Vec<_> = built_ins.into_iter().collect();
    for extra in plugins.extras_on() {
        if let Source::Path(directory) = &extra.source {
            pending.extend(dependencies(directory, ["default".to_owned()].into())?);
        }
    }
    let mut seen = BTreeMap::<String, BTreeSet<String>>::new();
    while let Some((name, features)) = pending.pop() {
        let Some(directory) = crate_dir(checkout, &name) else {
            continue;
        };
        let enabled = seen.entry(name.clone()).or_default();
        if !used.insert(name) && features.is_subset(enabled) {
            continue;
        }
        enabled.extend(features);
        if directory.starts_with(checkout.join("plugins")) {
            pending.extend(dependencies(&directory, enabled.clone())?);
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

    /// Visits each dependency where its source and version are written,
    /// together with the member's declaration when it inherits the dependency.
    pub fn visit_dependencies(
        &self,
        kinds: &[&str],
        mut visit: impl FnMut(&Self, &str, &str, &Item, Option<&Item>),
    ) {
        let workspace = std::cell::LazyCell::new(|| self.workspace());
        self.dependencies(kinds, |table, key, item| {
            if item.get("workspace").and_then(Item::as_bool) != Some(true) {
                visit(self, table, key, item, None);
            } else if let Some(workspace) = workspace.as_ref()
                && let Some(base) = workspace.item(&["workspace", "dependencies", key])
            {
                visit(workspace, "workspace.dependencies", key, base, Some(item));
            }
        });
    }

    /// Visit named path dependencies depth first. The caller decides which
    /// packages are new, by package name or directory. Cargo reports unreadable ones.
    pub fn walk(&self, kinds: &[&str], new: &mut dyn FnMut(String, PathBuf, &Manifest) -> bool) {
        self.visit_dependencies(kinds, |origin, _, _, item, _| {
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

/// Follow the plugin's feature edges before Cargo sees the patch table.
/// A weak `dep?/feature` forwards a feature but never pulls in the dependency.
fn dependencies(
    directory: &Path,
    mut enabled: BTreeSet<String>,
) -> Result<BTreeMap<String, BTreeSet<String>>, Box<dyn Error>> {
    let manifest = Manifest::read(directory)?;
    let mut pending: Vec<_> = enabled.iter().cloned().collect();
    while let Some(feature) = pending.pop() {
        if let Some(edges) = manifest
            .item(&["features", &feature])
            .and_then(Item::as_array)
        {
            for edge in edges.iter().filter_map(Value::as_str) {
                if enabled.insert(edge.to_owned()) {
                    pending.push(edge.to_owned());
                }
            }
        }
    }
    let mut packages = BTreeMap::<String, BTreeSet<String>>::new();
    manifest.visit_dependencies(&["dependencies"], |_, _, key, item, member| {
        let name = item.get("package").and_then(Item::as_str).unwrap_or(key);
        if name != "rig" && !name.starts_with("rig-") {
            return;
        }
        let local = member.unwrap_or(item);
        let mut active = local.get("optional").and_then(Item::as_bool) != Some(true)
            || enabled.contains(key)
            || enabled.contains(&format!("dep:{key}"));
        let mut features = BTreeSet::new();
        for (dep, feature) in enabled.iter().filter_map(|edge| edge.split_once('/')) {
            if dep.trim_end_matches('?') == key {
                active |= dep == key;
                features.insert(feature.to_owned());
            }
        }
        if active {
            if item.get("default-features").and_then(Item::as_bool) != Some(false)
                || local.get("default-features").and_then(Item::as_bool) == Some(true)
            {
                features.insert("default".to_owned());
            }
            for declaration in std::iter::once(item).chain(member) {
                if let Some(list) = declaration.get("features").and_then(Item::as_array) {
                    features.extend(list.iter().filter_map(Value::as_str).map(str::to_owned));
                }
            }
            packages
                .entry(name.to_owned())
                .or_default()
                .extend(features);
        }
    });
    Ok(packages)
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
    let entry = if BUILT_IN.iter().any(|built_in| built_in.krate == name) {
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
        &program(
            home,
            plugins,
            source,
            cfg!(feature = "prebuilt-agent") && project == home.project(),
        ),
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

pub(super) fn manifest(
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
    let mut built_ins = BTreeMap::<String, BTreeSet<String>>::new();
    for plugin in built(plugins) {
        built_ins
            .entry(plugin.krate.to_owned())
            .or_default()
            .extend(feature(plugin));
    }
    // Fold can depend on rig-tui without registering the terminal view.
    if built_ins.contains_key("rig-tui")
        && let Some(basics) = built_ins.get_mut("rig-basics")
    {
        basics.insert("tui".to_owned());
    }
    let harness = rig_source(source, "rig-harness")?;
    text.push_str(&format!("rig-harness = {{ {harness} }}\n"));
    for (name, features) in &mut built_ins {
        let mut from = rig_source(source, name)?;
        if name == "rig-basics" {
            from.push_str(", default-features = false");
        }
        if !features.is_empty() {
            let list: Vec<_> = features.iter().collect();
            from.push_str(&format!(", features = {list:?}"));
        }
        if name != "rig-basics" {
            features.insert("default".to_owned());
        }
        text.push_str(&format!("{name} = {{ {from} }}\n"));
    }
    let mut listed = BTreeSet::new();
    for extra in plugins.extras_on() {
        // A crate with several plugins is one dependency.
        if !listed.insert(extra.krate.as_str()) {
            continue;
        }
        let name = extra.krate.replace('_', "-");
        if name == "rig-harness" || built_ins.contains_key(&name) {
            return Err(format!(
                "Rename extra crate `{}` because the agent already uses `{name}`.",
                extra.krate
            )
            .into());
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
    let used = rig_crates(built_ins, plugins, source)?;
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
fn program(home: &Home, plugins: &Plugins, source: &RigSource, packed: bool) -> String {
    let mut inventory = String::new();
    let mut binding = "";
    if packed {
        let names: Vec<_> = built(plugins).map(|it| it.plugin).collect();
        inventory = format!("app.insert_resource(rig_harness::PackagedPlugins(&{names:?}));\n    ");
        binding = "let mut group = ";
    }
    let mut text = format!(
        "// Generated by rig {VERSION} from {:?}. `rig build` and /reload rewrite this file.\n\
         fn main() -> rig_harness::AppExit {{\n    \
             let mut app = rig_harness::App::new();\n    \
             // A failing system, observer or command from a plugin is logged.\n    \
             app.set_error_handler(rig_harness::error::warn);\n    \
             // Bevy's base and the headless loop come first, so the agent runs on\n    \
             // their clock and a windowing plugin added later can replace the loop.\n    \
             {inventory}app.add_plugins((rig_harness::HeadlessPlugins, rig_harness::RigHarnessPlugins, Chosen));\n    \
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
                 {binding}rig_harness::PluginGroupBuilder::start::<Self>()\n",
        home.settings(),
    );
    let mut register = |plugin: &str, krate: &str, from: String| {
        text.push_str(&format!(
            "            .add(rig_harness::Loaded::<{plugin}>::new({krate:?}, {from:?}))\n"
        ));
    };
    for it in built(plugins) {
        register(it.plugin, it.krate, rig_origin(source, it.krate));
    }
    for extra in plugins.extras_on() {
        register(&extra.plugin, &extra.krate, extra.source.to_string());
    }
    if packed {
        text.push_str("        ;\n        let selected = std::env::var(rig_harness::harness_protocol::env::BUILT_INS).unwrap_or_default();\n");
        for it in built(plugins) {
            let name = it.plugin;
            text.push_str(&format!("        if !selected.split_whitespace().any(|p| p == {name:?}) {{ group = group.disable::<rig_harness::Loaded<{name}>>(); }}\n"));
        }
        text.push_str("        group\n");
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
