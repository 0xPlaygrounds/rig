//! Runs this launcher in a held terminal and connects terminal views to it.

use std::error::Error;
use std::io::{IsTerminal, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use rig_harness_protocol::launch::Launch;
use rig_harness_protocol::{Home, TERMINAL_OPTION, is_free};
use rig_workspaces::hold::state::Held;
use rig_workspaces::hold::{
    AttachOutcome, HoldError, HoldLayout, HolderConfig, attach, start_detached,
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
    let layout = HoldLayout::new(home.root()).launcher();
    match words {
        ["start"] | ["start", "-r", _] => {
            let mut args = vec![TERMINAL_OPTION.into()];
            if let [_, _, named] = words {
                args.push("--resume".into());
                args.push(home.find(named)?.to_string().into());
            }
            let program = std::env::current_exe()?;
            let mut config = HolderConfig::new(HELD, &program, args);
            config.stop_grace = GRACE;
            eprintln!("rig: starting; the first build can take minutes");
            let mut holder = start_detached(&layout, &config, &program)?;
            if launch.terminal && std::io::stdout().is_terminal() {
                return show(&layout);
            }
            let began = Instant::now();
            loop {
                let state = status(&home, &layout);
                if let Some(exit) = holder.try_wait()? {
                    return Err(format!(
                        "Rig ended before it was ready ({exit}). Run `rig node start` at a terminal to see why"
                    ).into());
                }
                if state == "running" {
                    println!("running");
                    break;
                }
                if began.elapsed() > Duration::from_secs(45 * 60) {
                    return Err(format!("Rig is {state}. Use `rig node attach` to see why").into());
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
        ["attach"] => return show(&layout),
        ["status"] => println!("{}", status(&home, &layout)),
        ["stop"] | ["stop", "--yes"] => {
            let ask = words == ["stop"];
            if ask && !launch.terminal {
                return Ok(refused("stopping Rig without a terminal requires --yes"));
            }
            let held = Held::contact(&layout, HELD)?.ok_or("no Rig is held here")?;
            if ask && !confirmed("Agents may be working. Stop Rig?")? {
                return Ok(ExitCode::SUCCESS);
            }
            held.stop(GRACE + Duration::from_secs(10))
                .map_err(|why| format!("could not confirm that this Rig stopped: {why}"))?;
            println!("stopped");
        }
        _ => return Ok(refused(USAGE)),
    }
    Ok(ExitCode::SUCCESS)
}

fn status(home: &Home, layout: &HoldLayout) -> &'static str {
    match Held::contact(layout, HELD) {
        Ok(None) => "none",
        Err(_) => "not answering",
        Ok(Some(held)) if held.stopping => "stopping",
        Ok(Some(held)) => {
            let run = home.run(held.leader);
            if run.heard_ready() && run.took_screen() && !is_free(&run.lock()) {
                "running"
            } else {
                "starting"
            }
        }
    }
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
