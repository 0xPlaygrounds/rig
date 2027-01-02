//! The `rig` launcher. It generates a Cargo project for the rig-harness agent
//! with the plugins `$RIG_HOME/settings.toml` turns on, builds it, and runs
//! it.
//! When the agent ends asking to reload it starts the new build, and a
//! build that crashes during startup is rolled back to the last one that
//! worked. It uses std, and libc on unix (ctrlc elsewhere) to stop its build
//! and to pass a signal on to its agent and wait for it, when told to end.
//!
//! Its own first words (`build`, `update`, `plugin`, `help`, `help-agents`,
//! `--version`) are read before the build; the rest of the command line,
//! `--resume` included, once the agent is built, against the commands and
//! options its plugins add (`rig help` lists them). A first word `--safe`
//! starts rig's default plugins alone (`run::safe_flag`).
//!
//! [`main`] is the whole command. The `rig` crate's binary, which `cargo
//! install rig` installs, is only a call to it:
//!
//! ```no_run
//! fn main() -> std::process::ExitCode {
//!     rig_cli::main()
//! }
//! ```

mod build;
mod locks;
#[cfg(unix)]
mod node;
mod plugin;
mod project;
mod run;
#[cfg(test)]
mod test_support;
mod update;

use std::process::ExitCode;

use plugin::USAGE as PLUGIN_USAGE;
use rig_harness_protocol::launch::Launch;
use rig_harness_protocol::{
    AgentDescription, Home, INVOCATION_USAGE, REFUSED_EXIT_CODE, RESERVED_COMMANDS, text_words,
};
use run::last_report;

pub(crate) use rig_harness_protocol::{BEVY_VERSION, VERSION};

/// The Bevy requirement a plugin writes, such as `0.20`: [`BEVY_VERSION`]'s
/// major and minor, which cargo unifies with the agent's exact Bevy, so a
/// Bevy patch release does not break the plugin.
pub(crate) fn bevy_range() -> &'static str {
    BEVY_VERSION
        .rsplit_once('.')
        .map_or(BEVY_VERSION, |(range, _)| range)
}

/// What `rig --version` prints after `rig`: [`VERSION`], with the commit
/// when the launcher is built in a rig checkout (`build.rs`). The agent
/// gets it as [`env::VERSION`](rig_harness_protocol::env::VERSION).
pub(crate) const LONG_VERSION: &str = env!("RIG_LONG_VERSION");

/// The commit the launcher was built from, when built in a rig checkout;
/// else empty (`build.rs`).
pub(crate) const COMMIT: &str = env!("RIG_COMMIT");

const USAGE: &str = "\
Usage: rig [-r <id|name>] [options] [-p prompt…] | rig [options] <command> [args…]
       | rig build | rig update [main|rc] | rig plugin <command>
       | rig node <command> | rig help [command]

Headless, for scripts and agents: `rig -p \"task\"` answers and exits,
`rig -p --json \"task\"` writes JSON lines, `rig --json` takes requests on
stdin; `rig help-agents` says how.

  rig                    Build the agent if needed and run it in a new session.
  rig <command> [args…]  Build the agent if needed and run a plugin's command.
  rig build              Regenerate the agent project, build it, and stage the
                         new binary for the next start. The agent holds only
                         the plugins [plugins] in RIG_HOME/settings.toml turns
                         on. Turning a plugin on or off rebuilds the agent.
                         Plugins sharing a crate rebuild together when its
                         features change.
  rig update             Reinstall rig with `cargo install --force`, from
                         crates.io, or from the checkout it was installed
                         from as it is now, then build the agent with it.
                         It says the command first. In the agent, /update.
                         `main` gets the repository's main first, and `rc` the
                         newest release, candidates among them.
  rig node <command>     Keep rig running with no window open, and reach it from
                         your other machines. `rig help node` says more.
  rig help [command]     This text, or what a command does.
  rig help-agents        How a script or another agent drives rig headless,
                         over its stdin and stdout (-p, --json).
  rig --version          The launcher's version, with the commit when it was
                         built in a rig checkout.
  rig --window           With the window view on (rig_tui::WindowPlugin, off by
                         default): the same view in a window, with or
                         without a terminal. Without the node plugin, a bare `rig`
                         on a graphical desktop opens it too.
  rig --terminal         Keep the view in the terminal, whatever is built;
                         it goes wherever an option goes.
  rig --safe [options…]  Start with rig's default plugins alone, ignoring
                         [plugins] in settings.toml, from a build kept apart
                         (its log: RIG_HOME/safe-build.log). /reload or
                         /plugins goes back to your own plugins. `--safe`
                         counts only as the first word.
";

const SESSION: &str = "
Session:
  -r, --resume <id|name>
                         Resume the session with that id, or the one /name
                         gave that name, in the directory it ran in; it goes
                         wherever an option goes. In the agent, /resume
                         lists the sessions.

Mode:
";

const ENVIRONMENT: &str = "
Environment:
  RIG_HOME    Root of every rig directory (default: ~/.rig); its settings.toml
              is the one file to edit.
  RIG_SOURCE  A rig checkout to build the agent from instead of crates.io.

Exit codes:
  0           Success.
  1           A launcher error, or a build that failed or was rejected.
  2           A command line the launcher or the agent refuses.
  other       The agent's own: a plugin's failure (it may also be 1 or 2).
";

/// `rig help-agents`: the page a driver reads once.
const AGENTS: &str = include_str!("help-agents.txt");

/// Runs the `rig` command on this process's arguments and environment, and
/// returns its exit code; every failure is printed to stderr first.
pub fn main() -> ExitCode {
    let mut launch = match Launch::from_process() {
        Ok(launch) => launch,
        Err(failure) => {
            eprintln!("error: {failure}");
            return ExitCode::FAILURE;
        }
    };
    #[cfg(unix)]
    if launch
        .args
        .first()
        .is_some_and(|word| word == rig_workspaces::hold::holder::READY_FLAG)
    {
        #[cfg(target_os = "linux")]
        if let Err(why) = node::scope(&launch, "session") {
            eprintln!("cannot start session scope: {why}");
            return ExitCode::FAILURE;
        }
        return rig_workspaces::hold::cli::launcher();
    }
    let words = std::mem::take(&mut launch.args);
    let args = match text_words(&words) {
        Ok(words) => words,
        Err(word) => {
            return run::refused(format_args!("`{}` is not UTF-8", word.to_string_lossy()));
        }
    };
    let home = launch.home();
    let (safe, args) = run::safe_flag(args);
    if safe
        && let Some(&first) = args.first()
        && (RESERVED_COMMANDS.contains(&first)
            || matches!(first, "--help" | "-h" | "--version" | "-V"))
    {
        return run::refused("`--safe` only goes with a start of the agent");
    }
    let result = match args.as_slice() {
        ["build"] => build::build(&launch).map(|()| ExitCode::SUCCESS),
        ["update", channel @ ..] => match update::Channel::named(channel) {
            Some(channel) => Ok(update::update(&launch, channel)),
            None => return run::refused("`rig update` takes `main`, `rc` or nothing"),
        },
        ["plugin", command @ ..] => plugin::run(&launch, command),
        #[cfg(unix)]
        [node::UNATTENDED, rest @ ..] => {
            launch.args.push(node::UNATTENDED.into());
            node::ended(&home, run::run(launch, rest, safe))
        }
        #[cfg(unix)]
        ["node", command @ ..] => node::run(&launch, command),
        #[cfg(not(unix))]
        ["node", ..] => return run::refused("`rig node` needs Linux or macOS"),
        ["help" | "--help" | "-h"] => {
            print!(
                "{USAGE}{PLUGIN_USAGE}{SESSION}{INVOCATION_USAGE}{}{ENVIRONMENT}",
                plugin_usage(&home)
            );
            Ok(ExitCode::SUCCESS)
        }
        ["help-agents"] => {
            print!("{AGENTS}");
            Ok(ExitCode::SUCCESS)
        }
        ["--version" | "-V"] => {
            println!("rig {LONG_VERSION}");
            Ok(ExitCode::SUCCESS)
        }
        ["help", command] => Ok(help(&home, command)),
        #[cfg(unix)]
        _ if !safe
            && launch.carry.reason.is_none()
            && (launch.terminal || args.contains(&"--window"))
            && args.first().is_none_or(|word| {
                word.starts_with('-') && !matches!(*word, "-p" | "--print" | "--json")
            }) =>
        {
            match node::enabled(&home) {
                Ok(true) => node::launch(launch, &args),
                Ok(false) => run::run(launch, &args, safe),
                Err(error) => Err(error),
            }
        }
        _ => run::run(launch, &args, safe),
    };
    result.unwrap_or_else(|failure| {
        eprintln!("error: {failure}");
        ExitCode::FAILURE
    })
}

/// The launch of the launcher at `launcher` on `home`, with nobody at its
/// terminal, as tests run one.
#[cfg(test)]
fn test_launch(
    home: &Home,
    launcher: &std::path::Path,
) -> Result<Launch, Box<dyn std::error::Error>> {
    let root = home.root().as_os_str();
    let envs = [(
        std::ffi::OsStr::new(rig_harness_protocol::env::HOME),
        Some(root),
    )];
    Ok(Launch::from_parts(launcher, false, envs, None, [])?)
}

/// The plugins' commands, options and secrets for `rig help`.
fn plugin_usage(home: &Home) -> String {
    last_report(home).map_or_else(
        || "\nRun `rig build` to list plugin commands.\n".to_owned(),
        |report| report.usage(),
    )
}

/// `rig help <command>`: its usage and what it does; exit code 2 for a
/// command the last build has not.
fn help(home: &Home, command: &str) -> ExitCode {
    match command {
        "build" | "help" | "update" => print!("{USAGE}"),
        "help-agents" => print!("{AGENTS}"),
        "plugin" => print!("{PLUGIN_USAGE}"),
        #[cfg(unix)]
        "node" => print!("{}", node::USAGE),
        command => {
            let report = last_report(home).unwrap_or_default();
            let Some(info) = report.command(command) else {
                eprintln!(
                    "rig: unknown command `{command}`; commands: {}{}",
                    report.command_names().join(", "),
                    if report == AgentDescription::default() {
                        " (run `rig build` to list plugin commands)"
                    } else {
                        ""
                    }
                );
                return ExitCode::from(REFUSED_EXIT_CODE);
            };
            println!("Usage: rig {} {}\n\n  {}", info.name, info.usage, info.help);
        }
    }
    ExitCode::SUCCESS
}
