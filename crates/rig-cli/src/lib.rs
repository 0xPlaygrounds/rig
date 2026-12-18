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
#[cfg(target_os = "linux")]
mod client;
mod legacy;
mod locks;
mod mux;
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
       | rig build | rig update | rig plugin <command> | rig help [command]

Headless, for scripts and agents: `rig -p \"task\"` answers and exits,
`rig -p --json \"task\"` writes JSON lines, `rig --json` takes requests on
stdin; `rig help-agents` says how.

  rig                    Build the agent if needed and run it in a new session.
  rig --window           Run the native client of supervised sessions (Linux).
  rig --terminal         Stay in the terminal even on a graphical desktop.
  rig mux list           List running and saved sessions and environment id.
  rig <command> [args…]  Build the agent if needed and run a plugin's command.
  rig build              Regenerate the agent project, build it, and stage the
                         new binary for the next start. The agent holds only
                         the plugins [plugins] in RIG_HOME/settings.toml turns
                         on, so turning one on or off rebuilds it: only the
                         generated crate compiles again, and a plugin's own
                         crate the first time it is on.
  rig update             Reinstall rig with `cargo install --force`, from
                         crates.io, or from the checkout it was installed
                         from as it is now, then build the agent with it.
                         It says the command first. In the agent, /update.
  rig help [command]     This text, or what a command does.
  rig help-agents        How a script or another agent drives rig headless,
                         over its stdin and stdout (-p, --json).
  rig --version          The launcher's version, with the commit when it was
                         built in a rig checkout.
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
    let words = std::mem::take(&mut launch.args);
    let args = match text_words(&words) {
        Ok(words) => words,
        Err(word) => {
            return run::refused(&format!("`{}` is not UTF-8", word.to_string_lossy()));
        }
    };
    let home = launch.home();
    let (safe, args) = run::safe_flag(args);
    let terminal = args.strip_prefix(&["--terminal"]);
    let args = terminal.unwrap_or(&args);
    if safe
        && let Some(&first) = args.first()
        && (RESERVED_COMMANDS.contains(&first)
            || matches!(first, "--help" | "-h" | "--version" | "-V"))
    {
        return run::refused("`--safe` only goes with a start of the agent");
    }
    #[cfg(target_os = "linux")]
    if !safe
        && terminal.is_none()
        && (args.is_empty() && launch.terminal
            || matches!(args.first(), Some(&"--window" | &"client")))
    {
        let explicit = !args.is_empty();
        let enabled = rig_harness_protocol::config::chosen(&home)
            .is_ok_and(|p| p.on.iter().any(|name| name == "rig_mux::OwnerPlugin"));
        if explicit && !enabled {
            return run::refused(
                "enable the session owner first: rig plugin enable rig_mux::OwnerPlugin",
            );
        }
        if enabled && launch.display.as_ref().is_some_and(display_available) {
            let rest = args.get(1..).unwrap_or_default();
            if !matches!(rest, [] | ["--resume" | "-r", _]) {
                return run::refused(
                    "use rig --window [--resume ID] without a print, command or other front",
                );
            }
            return client::run(&launch, rest).unwrap_or_else(|failure| {
                eprintln!("rig: {failure}");
                ExitCode::FAILURE
            });
        }
        if explicit {
            return run::refused(
                "cannot reach the display. Check WAYLAND_DISPLAY or DISPLAY, or run rig --terminal",
            );
        }
    }
    let result = match args {
        ["mux", action @ ..] => mux::run(&launch, action),
        ["build"] => build::build(&launch).map(|()| ExitCode::SUCCESS),
        ["update"] => Ok(update::update(&launch)),
        ["plugin", command @ ..] => plugin::run(&launch, command),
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
        _ => run::run(launch, args, safe),
    };
    result.unwrap_or_else(|failure| {
        eprintln!("error: {failure}");
        ExitCode::FAILURE
    })
}

#[cfg(target_os = "linux")]
fn display_available(display: &rig_harness_protocol::launch::Display) -> bool {
    use rig_harness_protocol::launch::Display;
    use socket2::{Domain, SockAddr, Socket, Type};
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
    use std::path::Path;
    use std::time::Duration;

    let local = |path: &Path| {
        SockAddr::unix(path)
            .and_then(|address| {
                let socket = Socket::new(Domain::UNIX, Type::STREAM, None)?;
                socket.set_nonblocking(true)?;
                socket.connect(&address)
            })
            .is_ok()
    };
    match display {
        Display::Wayland(path) => path.is_absolute() && local(path),
        Display::X11(name) => {
            let Some((host, screen)) = name.rsplit_once(':') else {
                return false;
            };
            let number = screen.split_once('.').map_or(screen, |(number, _)| number);
            let Ok(number) = number.parse::<u16>() else {
                return false;
            };
            match host {
                "" | "unix" => {
                    let path = format!("/tmp/.X11-unix/X{number}");
                    local(Path::new(&format!("\0{path}"))) || local(Path::new(&path))
                }
                "localhost" | "127.0.0.1" | "[::1]" => {
                    let Some(port) = 6000u16.checked_add(number) else {
                        return false;
                    };
                    let listening = |ip| {
                        TcpStream::connect_timeout(
                            &SocketAddr::new(ip, port),
                            Duration::from_millis(100),
                        )
                        .is_ok()
                    };
                    (host != "[::1]" && listening(Ipv4Addr::LOCALHOST.into()))
                        || (host != "127.0.0.1" && listening(Ipv6Addr::LOCALHOST.into()))
                }
                // Never make an extra connection to a remote X server.
                _ => true,
            }
        }
    }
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
