//! Command-line interface for the `rig-hold` binary.

use std::ffi::OsString;
use std::io::{self, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;

use crate::attach::{AttachOutcome, attach};
use crate::holder::{HolderConfig, run_holder, start_detached};
use crate::paths::{HoldLayout, validate_name};
use crate::state::{DEFAULT_STOP_WAIT, list_sessions, stop_session};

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
            $RIG_HOME/link/services/term-<name>.sock.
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
    match sub {
        "help" | "-h" | "--help" => Ok(Command::Help),
        "list" => {
            if !rest.is_empty() {
                return Err("`rig-hold list` takes no arguments".to_owned());
            }
            Ok(Command::List)
        }
        "attach" => {
            let name = parse_single_name("attach", rest)?;
            Ok(Command::Attach { name })
        }
        "stop" => {
            let name = parse_single_name("stop", rest)?;
            Ok(Command::Stop { name })
        }
        "start" => {
            let (name, cwd, program, prog_args) = parse_launch_args("start", rest)?;
            Ok(Command::Start {
                name,
                cwd,
                program,
                args: prog_args,
            })
        }
        "run" => {
            let (name, cwd, program, prog_args) = parse_launch_args("run", rest)?;
            Ok(Command::Run {
                name,
                cwd,
                program,
                args: prog_args,
            })
        }
        other => Err(format!("unknown subcommand `{other}`\n\n{USAGE}")),
    }
}

fn parse_single_name(sub: &str, rest: &[OsString]) -> Result<String, String> {
    let [raw] = rest else {
        return Err(format!("usage: rig-hold {sub} NAME"));
    };
    let name = raw
        .to_str()
        .ok_or_else(|| "session name must be UTF-8".to_owned())?;
    validate_name(name).map_err(|e| e.to_string())?;
    Ok(name.to_owned())
}

fn parse_launch_args(
    sub: &str,
    rest: &[OsString],
) -> Result<(String, Option<PathBuf>, OsString, Vec<OsString>), String> {
    let Some((raw_name, mut tail)) = rest.split_first() else {
        return Err(format!(
            "usage: rig-hold {sub} NAME [--cwd DIR] -- PROGRAM [ARGS...]"
        ));
    };
    let name = raw_name
        .to_str()
        .ok_or_else(|| "session name must be UTF-8".to_owned())?;
    validate_name(name).map_err(|e| e.to_string())?;

    let mut cwd: Option<PathBuf> = None;
    loop {
        let Some((flag, after)) = tail.split_first() else {
            return Err(format!(
                "missing `-- PROGRAM [ARGS...]`\nusage: rig-hold {sub} NAME [--cwd DIR] -- PROGRAM [ARGS...]"
            ));
        };
        if flag == "--" {
            tail = after;
            break;
        }
        if flag == "--cwd" {
            let Some((dir, after_dir)) = after.split_first() else {
                return Err("`--cwd` requires a directory argument".to_owned());
            };
            cwd = Some(PathBuf::from(dir));
            tail = after_dir;
            continue;
        }
        if let Some(s) = flag.to_str()
            && let Some(dir) = s.strip_prefix("--cwd=")
        {
            if dir.is_empty() {
                return Err("`--cwd=` requires a directory argument".to_owned());
            }
            cwd = Some(PathBuf::from(dir));
            tail = after;
            continue;
        }
        return Err(format!(
            "unexpected option `{}` before `--`",
            flag.to_string_lossy()
        ));
    }

    let Some((program, prog_args)) = tail.split_first() else {
        return Err(format!(
            "missing PROGRAM after `--`\nusage: rig-hold {sub} NAME [--cwd DIR] -- PROGRAM [ARGS...]"
        ));
    };

    Ok((name.to_owned(), cwd, program.clone(), prog_args.to_vec()))
}

/// Run the `rig-hold` binary using the current process's arguments and environment.
pub fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let (launch, args) = match args.as_slice() {
        [flag, limit, grace, bounce, rest @ ..] if flag == crate::holder::READY_FLAG => {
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

    if matches!(command, Command::Help) {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    let layout = match HoldLayout::from_env() {
        Ok(layout) => layout,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    match execute(&layout, command, launch) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn execute(
    layout: &HoldLayout,
    command: Command,
    launch: Option<[&OsString; 3]>,
) -> Result<ExitCode, crate::HoldError> {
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
        } => {
            let mut config = HolderConfig::new(name, program, args);
            if let Some(dir) = cwd {
                config = config.with_cwd(dir);
            }
            start_detached(layout, &config, &std::env::current_exe()?)?;
            Ok(ExitCode::SUCCESS)
        }
        Command::Run {
            name,
            cwd,
            program,
            args,
        } => {
            let mut config = HolderConfig::new(name, program, args);
            if let Some(dir) = cwd {
                config = config.with_cwd(dir);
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
            let ready = Box::new(|| {
                let _ = writeln!(io::stdout(), "OK");
            });
            run_holder(layout, &config, Some(ready))
                .map(exit_code_from_i32)
                .inspect_err(|err| {
                    let detail = match err {
                        crate::HoldError::AlreadyHeld(_) => "ALREADY_HELD".to_owned(),
                        other => other.to_string(),
                    };
                    let _ = writeln!(io::stdout(), "ERR:{detail}");
                })
        }
        Command::List => {
            let sessions = list_sessions(layout)?;
            for s in sessions {
                let state = if s.attached { "attached" } else { "detached" };
                println!("{}\t{}\t{}", s.name, s.pid, state);
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Attach { name } => match attach(layout, &name)? {
            AttachOutcome::Detached => Ok(ExitCode::SUCCESS),
            AttachOutcome::Exited(code) => Ok(exit_code_from_i32(code)),
        },
        Command::Stop { name } => {
            stop_session(layout, &name, DEFAULT_STOP_WAIT)?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn exit_code_from_i32(code: i32) -> ExitCode {
    u8::try_from(code).map_or(ExitCode::FAILURE, ExitCode::from)
}

#[cfg(test)]
mod tests;
