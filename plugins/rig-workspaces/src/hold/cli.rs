//! Command-line interface for the `rig-hold` binary.

use std::ffi::OsString;
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::hold::HoldError;
use crate::hold::attach::{AttachOutcome, attach};
use crate::hold::holder::{HolderConfig, run_holder, start_detached};
use crate::hold::paths::{HoldLayout, validate_name};
use crate::hold::state::{DEFAULT_STOP_WAIT, list_sessions, stop_session};

const USAGE: &str = "\
Usage:
  rig-hold start NAME [--cwd DIR] -- PROGRAM [ARGS...]
  rig-hold run NAME [--cwd DIR] -- PROGRAM [ARGS...]
  rig-hold list
  rig-hold attach NAME
  rig-hold stop NAME

Commands:
  start   Start a detached holder in its own session and return once ready.
  run     Run the holder in the foreground (what `start` execs).
  list    List held sessions in RIG_HOME with pid and attach status.
  attach  Attach this terminal (detach with Ctrl+\\ twice within 1 second).
  stop    Ask the held program to end (SIGHUP, then SIGKILL) and remove socket.

Environment:
  RIG_HOME  Root directory (default: ~/.rig). Sockets live at
            $RIG_HOME/hold/term-<name>.sock.
";

/// Parsed `rig-hold` command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// Start a detached holder.
    Start {
        /// Session name.
        name: String,
        /// Optional working directory.
        cwd: Option<PathBuf>,
        /// Program to execute.
        program: OsString,
        /// Arguments passed to `program`.
        args: Vec<OsString>,
    },
    /// Run a holder in the foreground.
    Run {
        /// Session name.
        name: String,
        /// Optional working directory.
        cwd: Option<PathBuf>,
        /// Program to execute.
        program: OsString,
        /// Arguments passed to `program`.
        args: Vec<OsString>,
    },
    /// List live held sessions.
    List,
    /// Attach this terminal to a held session.
    Attach {
        /// Session name.
        name: String,
    },
    /// Stop a held session.
    Stop {
        /// Session name.
        name: String,
    },
    /// Print help text.
    Help,
}

/// Parse command-line arguments (excluding `argv[0]`).
///
/// # Errors
///
/// Returns a human-readable usage error when arguments are malformed.
pub fn parse_args(args: &[OsString]) -> Result<Command, String> {
    let Some((first, rest)) = args.split_first() else {
        return Err(format!("missing subcommand\n\n{USAGE}"));
    };
    let Some(sub) = first.to_str() else {
        return Err("subcommand is not valid UTF-8".to_owned());
    };
    match (sub, rest) {
        ("help" | "-h" | "--help", _) => Ok(Command::Help),
        ("list", []) => Ok(Command::List),
        ("list", _) => Err("`rig-hold list` takes no arguments".into()),
        ("attach", [name]) => Ok(Command::Attach {
            name: session_name(name)?,
        }),
        ("stop", [name]) => Ok(Command::Stop {
            name: session_name(name)?,
        }),
        ("attach" | "stop", _) => Err(format!("usage: rig-hold {sub} NAME")),
        ("start" | "run", _) => parse_launch(sub, rest),
        _ => Err(format!("unknown subcommand `{sub}`\n\n{USAGE}")),
    }
}

fn session_name(raw: &std::ffi::OsStr) -> Result<String, String> {
    let name = raw.to_str().ok_or("session name must be UTF-8")?;
    validate_name(name).map_err(|e| e.to_string())?;
    Ok(name.to_owned())
}

fn parse_launch(sub: &str, rest: &[OsString]) -> Result<Command, String> {
    let usage = || format!("usage: rig-hold {sub} NAME [--cwd DIR] -- PROGRAM [ARGS...]");
    let (raw, tail) = rest.split_first().ok_or_else(usage)?;
    let name = session_name(raw)?;
    let mut tail = tail.iter();
    let mut cwd = None;
    loop {
        let flag = tail
            .next()
            .ok_or_else(|| format!("missing `-- PROGRAM [ARGS...]`\n{}", usage()))?;
        if flag == "--" {
            break;
        }
        let path = if flag == "--cwd" {
            PathBuf::from(tail.next().ok_or("`--cwd` requires a directory argument")?)
        } else if let Some(dir) = flag.to_str().and_then(|s| s.strip_prefix("--cwd=")) {
            if dir.is_empty() {
                return Err("`--cwd=` requires a directory argument".into());
            }
            PathBuf::from(dir)
        } else {
            return Err(format!(
                "unexpected option `{}` before `--`",
                flag.to_string_lossy()
            ));
        };
        cwd = Some(path);
    }
    let program = tail
        .next()
        .ok_or_else(|| format!("missing PROGRAM after `--`\n{}", usage()))?
        .clone();
    let args = tail.cloned().collect();
    Ok(if sub == "start" {
        Command::Start {
            name,
            cwd,
            program,
            args,
        }
    } else {
        Command::Run {
            name,
            cwd,
            program,
            args,
        }
    })
}

/// Run the `rig-hold` binary using the current process's arguments and environment.
pub fn main() -> ExitCode {
    run(false)
}

/// Run the holder embedded in the Rig launcher, using [`HoldLayout::launcher`].
pub fn launcher() -> ExitCode {
    run(true)
}

fn run(launcher: bool) -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let (launch, args) = match args.as_slice() {
        [flag, limit, grace, bounce, rest @ ..] if flag == crate::hold::holder::READY_FLAG => {
            (Some([limit, grace, bounce]), rest)
        }
        args => (None, args),
    };
    let command = match parse_args(args) {
        Ok(cmd) => cmd,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::from(2);
        }
    };

    match execute(command, launch, launcher) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn execute(
    command: Command,
    launch: Option<[&OsString; 3]>,
    launcher: bool,
) -> Result<ExitCode, HoldError> {
    let detached = matches!(command, Command::Start { .. });
    match command {
        Command::Help => {
            print!("{USAGE}");
            Ok(ExitCode::SUCCESS)
        }
        Command::Start {
            name,
            cwd,
            program,
            args,
        }
        | Command::Run {
            name,
            cwd,
            program,
            args,
        } => {
            let layout = HoldLayout::from_env()?;
            let layout = &if launcher { layout.launcher() } else { layout };
            let mut config = HolderConfig::new(name, program, args);
            config.cwd = cwd;
            if detached {
                start_detached(layout, &config, &std::env::current_exe()?)?;
                return Ok(ExitCode::SUCCESS);
            }
            let Some([limit, grace, bounce]) = launch else {
                return run_holder(layout, &config, None).map(exit_code_from_i32);
            };
            let parse = |arg: &OsString| {
                arg.to_string_lossy()
                    .parse::<u64>()
                    .map_err(io::Error::other)
            };
            config.client_queue_limit = usize::try_from(parse(limit)?).map_err(io::Error::other)?;
            config.stop_grace = std::time::Duration::from_nanos(parse(grace)?);
            config.bounce_delay = std::time::Duration::from_nanos(parse(bounce)?);
            #[cfg(not(unix))]
            return Err(HoldError::UnsupportedPlatform);
            #[cfg(unix)]
            crate::hold::holder::run_launched(layout, &config).map(exit_code_from_i32)
        }
        Command::List => {
            let sessions = list_sessions(&HoldLayout::from_env()?)?;
            for s in sessions {
                let state = if s.attached { "attached" } else { "detached" };
                println!("{}\t{}\t{}", s.name, s.pid, state);
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Attach { name } => match attach(&HoldLayout::from_env()?, &name)? {
            AttachOutcome::Detached | AttachOutcome::Moved => Ok(ExitCode::SUCCESS),
            AttachOutcome::Exited(code) => Ok(exit_code_from_i32(code)),
        },
        Command::Stop { name } => {
            stop_session(&HoldLayout::from_env()?, &name, DEFAULT_STOP_WAIT)?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn exit_code_from_i32(code: i32) -> ExitCode {
    u8::try_from(code).map_or(ExitCode::FAILURE, ExitCode::from)
}

#[cfg(test)]
mod tests;
