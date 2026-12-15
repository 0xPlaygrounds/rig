//! Probes and stages trusted native workflow revisions without activating them.

use std::error::Error;
use std::ffi::OsStr;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use rig_harness_protocol::config::{self, toml_edit::DocumentMut};
use rig_harness_protocol::launch::{Launch, Purpose};
use rig_harness_protocol::{Home, RunDir, SessionId, fs, workflow};
use workflow::{Sources, trial};

use crate::build::{self, BuildOutput};
use crate::project::{self, RigSource};
use crate::run::workflow_trial::settings_stamp;

/// Runs the workflow's standalone probe, with inherited streams. This runs
/// trusted Rust, not a sandbox. Only the scratch copy gets Cargo metadata.
pub(super) fn probe(launch: &Launch, name: &str, revision: &str) -> Result<(), Box<dyn Error>> {
    let home = launch.home();
    workflow::directory(&home, name, &revision.parse::<SessionId>()?)?;
    let (input, [examples]) = Sources::decode(io::stdin().lock())?;
    let manifest = manifest(&input.manifest, name)?;
    let source = RigSource::detect(launch.source.as_deref())?;
    source.check(crate::COMMIT)?;
    let scratch = Scratch::for_probe(&home, RunDir::from_env().as_ref())?;
    let global = cargo_home();
    no_project_config(&scratch.0, global.as_deref())?;
    let project = scratch.0.join("probe");
    fs::create_dir_all(&project)?;
    prepare_probe(&input, &project, manifest, &source, &home.project())?;
    let fixtures = scratch.0.join("fixtures.json");
    fs::write(&fixtures, examples)?;
    let mut command = probe_command(launch, &project, &home.target());
    command.stdin(Stdio::from(fs::open(
        std::fs::File::options().read(true),
        fixtures,
    )?));
    let status = build::run_inherited(command)?;
    if !status.success() {
        return Err(format!(
            "workflow probe failed ({status}); Cargo runs offline and needs cached dependencies"
        )
        .into());
    }
    Ok(())
}

/// Builds the complete agent into the caller's private, unpublished attempt.
pub(super) fn stage(
    launch: &Launch,
    name: &str,
    revision: &str,
    attempt: &str,
) -> Result<(), Box<dyn Error>> {
    let session = launch
        .carry
        .session
        .as_ref()
        .ok_or("`rig plugin stage-workflow` requires a calling session")?;
    let home = launch.home();
    let revision = revision.parse::<SessionId>()?;
    workflow::directory(&home, name, &revision)?;
    let run = RunDir::from_env().ok_or("`rig plugin stage-workflow` requires a launcher run")?;
    let attempt = workflow::attempt_dir(&run, &attempt.parse::<SessionId>()?);
    if !fs::symlink_metadata(&attempt)?.is_dir() {
        return Err("Missing private workflow attempt directory".into());
    }
    let (input, [settings]) = Sources::decode(io::stdin().lock())?;
    let scratch = Scratch::new(&attempt)?;
    let source = scratch.0.join("workflow");
    input.write(&source)?;
    fs::write(source.join("Cargo.toml"), manifest(&input.manifest, name)?)?;
    let _lock = crate::locks::hold_build_lock(&home, BuildOutput::Live)?;
    let mut file = config::SettingsFile::parse(home.settings(), &settings)
        .map_err(|_| "Cannot read settings for workflow activation")?;
    let mut plugins = workflow::select(&mut file, &home, name, &revision)
        .map_err(|_| "Settings cannot select the workflow")?;
    require_writer(&plugins)?;
    let plugin = workflow::plugin(name);
    let selected = plugins
        .extra
        .iter_mut()
        .find(|extra| extra.plugin == plugin)
        .ok_or("Missing candidate workflow")?;
    selected.source = config::Source::Path(source);
    build::stage_workflow(
        launch,
        &scratch.0.join("agent"),
        &plugins,
        &attempt.join(trial::BINARY),
    )?;
    fs::replace(
        &attempt.join(trial::INPUT),
        &input.encode(&[
            session.as_str(),
            name,
            revision.as_str(),
            &settings_stamp(&settings),
        ]),
    )?;
    Ok(())
}

// The trial must contain the plugin that gates the agent loop until acknowledgement.
fn require_writer(plugins: &config::Plugins) -> Result<(), &'static str> {
    if plugins
        .on
        .iter()
        .any(|p| p == "rig_basics::workflow_writer::WorkflowWriterPlugin")
    {
        Ok(())
    } else {
        Err("Workflow writer is disabled in the trial settings. Reload before authoring.")
    }
}

fn manifest(text: &str, name: &str) -> Result<String, Box<dyn Error>> {
    let parsed = text.parse::<DocumentMut>()?;
    let expected = format!("rig-workflow-{name}");
    if parsed
        .get("package")
        .and_then(|p| p.get("name"))
        .and_then(|n| n.as_str())
        != Some(expected.as_str())
    {
        return Err(format!("Workflow manifest must name package `{expected}`").into());
    }
    if parsed.get("patch").is_some() || parsed.get("profile").is_some() {
        return Err("Workflow manifest must omit [patch] and [profile]".into());
    }
    Ok(if parsed.get("workspace").is_none() {
        format!("{text}\n[workspace]\n")
    } else {
        text.to_owned()
    })
}

fn prepare_probe(
    input: &Sources,
    scratch: &Path,
    mut manifest: String,
    source: &RigSource,
    agent_project: &Path,
) -> Result<(), Box<dyn Error>> {
    let mut plugins = project::defaults();
    plugins
        .on
        .retain(|name| config::built_in(name).is_some_and(|it| it.krate == "rig-basics"));
    let lock = scratch.join("Cargo.lock");
    let edited = match source {
        RigSource::Local(checkout) => {
            fs::copy(checkout.join("Cargo.lock"), &lock)?;
            let used = project::rig_crates(["rig-basics"].into(), &plugins, source)?;
            manifest.push('\n');
            manifest.push_str(&project::rig_patch(checkout, &used));
            used
        }
        RigSource::Registry => {
            fs::optional(fs::copy(agent_project.join("Cargo.lock"), &lock))?;
            Default::default()
        }
    };
    manifest.push_str(&project::profile(&plugins, edited));
    input.write(scratch)?;
    fs::write(scratch.join("Cargo.toml"), manifest)?;
    Ok(())
}

fn cargo_home() -> Option<PathBuf> {
    std::env::var_os("CARGO_HOME")
        .filter(|path| !path.is_empty())
        .and_then(|path| std::path::absolute(path).ok())
        .or_else(|| std::env::home_dir().map(|home| home.join(".cargo")))
}

/// Cargo discovers config from its working directory toward the root. Do not
/// accidentally run project wrappers or inherit project environment settings.
fn no_project_config(dir: &Path, global: Option<&Path>) -> Result<(), Box<dyn Error>> {
    let physical = fs::canonicalize(dir)?;
    let global = global.and_then(|path| fs::canonicalize(path).ok());
    for root in physical.ancestors() {
        let dot_cargo = root.join(".cargo");
        if global.as_ref().is_some_and(|global| global == &dot_cargo) {
            continue;
        }
        for name in ["config", "config.toml"] {
            let config = dot_cargo.join(name);
            if fs::optional(fs::symlink_metadata(&config))?.is_some() {
                return Err(format!(
                    "workflow probe would inherit Cargo config {}",
                    config.display()
                )
                .into());
            }
        }
    }
    Ok(())
}

fn probe_command(launch: &Launch, dir: &Path, target: &Path) -> Command {
    let mut command = launch.build_child(Purpose::Cargo);
    command
        .current_dir(dir)
        .args(["run", "--offline", "--quiet", "--target-dir"])
        .arg(target);
    // Keep just the runtime and cache locations, not ambient API or Cargo tokens.
    command.env_clear();
    for key in [
        "PATH",
        "HOME",
        "USERPROFILE",
        "CARGO_HOME",
        "CARGO_BUILD_JOBS",
        "RUSTUP_HOME",
        "RUSTUP_TOOLCHAIN",
        "SYSTEMROOT",
        "TMPDIR",
        "TMP",
        "TEMP",
    ] {
        if !launch.secrets.contains_key(OsStr::new(key))
            && let Some(value) = std::env::var_os(key)
        {
            if key == "CARGO_HOME" || key == "RUSTUP_HOME" {
                if !value.is_empty()
                    && let Ok(path) = std::path::absolute(&value)
                {
                    command.env(key, path);
                }
            } else {
                command.env(key, value);
            }
        }
    }
    command.env("RUSTUP_AUTO_INSTALL", "0");
    command
}

#[derive(Debug)]
struct Scratch(PathBuf);

impl Scratch {
    // A stopped build may not run destructors. Keep the copy inside the
    // launcher's cleanup boundary, even for a run that retains its log.
    fn for_probe(home: &Home, run: Option<&RunDir>) -> io::Result<Self> {
        let builds = run.map(crate::locks::builds);
        Self::new(builds.as_deref().unwrap_or_else(|| home.root()))
    }

    fn new(parent: &Path) -> io::Result<Self> {
        fs::create_dir_all(parent)?;
        let path = parent.join(format!(".workflow-{}", SessionId::generate()));
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.recursive(false);
        fs::create_dir(&builder, &path)?;
        Ok(Self(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(error) = fs::optional(fs::remove_dir_all(&self.0)) {
            eprintln!("warning: could not clean up workflow scratch directory: {error}");
        }
    }
}

#[cfg(test)]
mod tests;
