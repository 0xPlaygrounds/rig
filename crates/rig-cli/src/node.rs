//! Runs this launcher in a held terminal and connects terminal views to it.

use std::error::Error;
use std::io::{IsTerminal, Write};
use std::process::ExitCode;
use std::time::Duration;

use rig_harness_protocol::TERMINAL_OPTION;
use rig_harness_protocol::launch::Launch;
use rig_workspaces::hold::{
    AttachOutcome, HoldError, HoldLayout, HolderConfig, attach, list_sessions, start_detached,
    stop_session,
};

use crate::run::refused;

pub(crate) const USAGE: &str = "\
Usage: rig node start [-r <id|name>]
       rig node attach | stop [--yes] | status

  start     Start Rig here or resume a session. Attach if on a terminal.
  attach    Show it here. Ctrl+\\ twice closes the view, not the agents.
  stop      End it, even if agents are working. --yes skips confirmation.
  status    Show the state of the held Rig.
";

const HELD: &str = "node";
const GRACE: Duration = Duration::from_secs(20);

pub(crate) fn run(launch: &Launch, words: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    let home = launch.home();
    let layout = HoldLayout::new(home.root());
    match words {
        ["start"] | ["start", "-r", _] => {
            let mut args = vec![TERMINAL_OPTION.into()];
            if let [_, _, named] = words {
                args.extend(["--resume".into(), home.find(named)?.to_string().into()]);
            }
            let program = std::env::current_exe()?;
            let mut config = HolderConfig::new(HELD, &program, args);
            config.stop_grace = GRACE;
            start_detached(&layout, &config, &program)?;
            if launch.terminal && std::io::stdout().is_terminal() {
                return show(&layout);
            }
            println!("running");
        }
        ["attach"] => return show(&layout),
        ["status"] => {
            if list_sessions(&layout)?.iter().any(|it| it.name == HELD) {
                println!("running");
            } else {
                println!("none");
            }
        }
        ["stop"] | ["stop", "--yes"] => {
            if words == ["stop"] && launch.terminal && !confirmed("Stop Rig?")? {
                return Ok(ExitCode::SUCCESS);
            }
            stop_session(&layout, HELD, GRACE + Duration::from_secs(10))?;
        }
        _ => return Ok(refused(USAGE)),
    }
    Ok(ExitCode::SUCCESS)
}

fn show(layout: &HoldLayout) -> Result<ExitCode, Box<dyn Error>> {
    eprintln!("Ctrl+\\ twice closes this view. The agents go on.");
    match attach(layout, HELD) {
        Ok(AttachOutcome::Detached) => {
            eprintln!("The agents go on. `rig node attach` shows them again.");
            Ok(ExitCode::SUCCESS)
        }
        Ok(AttachOutcome::Exited(code)) => {
            Ok(u8::try_from(code).map_or(ExitCode::FAILURE, ExitCode::from))
        }
        Err(HoldError::NotFound(_)) => {
            Err("no rig is held here; `rig node start` starts one".into())
        }
        Err(why) => Err(why.into()),
    }
}

fn confirmed(question: &str) -> std::io::Result<bool> {
    let mut stderr = std::io::stderr();
    write!(stderr, "{question} [y/N] ")?;
    stderr.flush()?;
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    Ok(answer.trim().eq_ignore_ascii_case("y"))
}
