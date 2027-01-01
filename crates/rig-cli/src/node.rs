//! `rig node`: a Rig that keeps running with no window open, and this
//! machine's links to the user's others. The Rig is an ordinary one in a held
//! terminal (`rig_workspaces::hold`). All else is asked of the Rig that holds
//! the links, which has them from its node plugin.

use std::error::Error;
use std::io::{ErrorKind, IsTerminal, Write};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use rig_harness_protocol::launch::Launch;
use rig_harness_protocol::node::{HELD, HELD_FLAG, Kind, Line};
use rig_harness_protocol::{DescribedSecret, Home, TERMINAL_OPTION, config};
use rig_workspaces::hold::{
    AttachOutcome, HoldError, HoldLayout, HolderConfig, attach, list_sessions, start_detached,
    stop_session,
};

use crate::run::{self, ask_secret, refused};

pub(crate) const USAGE: &str = "\
Usage: rig node start [-r <id|name>] [--detached]
       rig node attach | stop [--yes] | status
       rig node open [--built-in] | invite | pair | unpair <name>

  start     Run rig so that its agents go on with no window open, and show it.
            With -r it goes on with that session, which no other rig may have
            open. With --detached, or without a terminal, it is not shown.
  attach    Show it in this terminal. Ctrl+\\ twice closes the view, and the
            agents go on.
  open      Show the agents in a tab of your browser. A tab that was open
            before ends. With --built-in it has the page that comes with rig,
            for when an edited one is no good.
  stop      End it. It asks first if agents are working; --yes does not ask.
  status    Which process has this machine's links, and the paired machines.
  invite    Let another machine in: it gets the code that this one shows.
  pair      Enter that code on the other machine.
  unpair    Take a machine out again, with all that it has waiting.
";

/// The plugin that has the links.
const PLUGIN: &str = "rig_node::RigNodePlugin";
/// How long the Rig has to stop its turns and save, before it is killed.
const GRACE: Duration = Duration::from_secs(20);
/// How often a Rig that starts is asked whether it is there, and how long. The
/// first start builds it.
const BEAT: Duration = Duration::from_millis(300);
const START: Duration = Duration::from_secs(45 * 60);

pub(crate) fn run(launch: &Launch, words: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    let home = launch.home();
    let layout = HoldLayout::new(home.root());
    match words {
        ["start", options @ ..] => start(launch, &home, &layout, options),
        ["attach"] => show(&layout),
        ["stop"] => stop(launch, &home, &layout, false),
        ["stop", "--yes"] => stop(launch, &home, &layout, true),
        ["status"] => ask(launch, &home, "status", &["machines"]),
        ["invite" | "pair"] if !launch.terminal => {
            Ok(refused("machines are paired at a terminal, by a person"))
        }
        ["open"] => open(&home, "open"),
        ["open", "--built-in"] => open(&home, "open built-in"),
        [request @ ("invite" | "pair")] => ask(launch, &home, request, &[]),
        ["unpair", name] => {
            let offline = ["machines", "unpair", name];
            ask(launch, &home, &format!("unpair {name}"), &offline)
        }
        _ => {
            eprint!("{USAGE}");
            Ok(ExitCode::from(rig_harness_protocol::REFUSED_EXIT_CODE))
        }
    }
}

/// The process that holds the Rig, if one does.
fn holder(layout: &HoldLayout) -> Result<Option<u32>, Box<dyn Error>> {
    let held = list_sessions(layout)?.into_iter();
    let mut held = held.filter(|session| session.name == HELD);
    Ok(held.next().map(|session| session.pid))
}

fn is_held(layout: &HoldLayout) -> Result<bool, Box<dyn Error>> {
    Ok(holder(layout)?.is_some())
}

/// Stops the Rig that the process `own` holds, and no other that has come since. Whether
/// it still held it.
fn stop_own(layout: &HoldLayout, own: u32) -> Result<bool, Box<dyn Error>> {
    let holds = holder(layout)? == Some(own);
    if holds {
        stop_session(layout, HELD, GRACE + Duration::from_secs(10))?;
    }
    Ok(holds)
}

fn start(
    launch: &Launch,
    home: &Home,
    layout: &HoldLayout,
    options: &[&str],
) -> Result<ExitCode, Box<dyn Error>> {
    let (resume, detached) = match options {
        [] => (None, false),
        ["--detached"] => (None, true),
        ["-r" | "--resume", session] => (Some(*session), false),
        ["-r" | "--resume", session, "--detached"] | ["--detached", "-r" | "--resume", session] => {
            (Some(*session), true)
        }
        _ => {
            return Ok(refused(
                "`rig node start` takes -r <id|name> and --detached",
            ));
        }
    };
    if is_held(layout)? {
        return Err("it runs already; `rig node attach` shows it".into());
    }
    if !config::chosen(home)?
        .on
        .iter()
        .any(|plugin| plugin == PLUGIN)
    {
        return Err(none().into());
    }
    // It would start without them, and only look as if it could be reached.
    match held(home) {
        Ok(_) => return Err("it runs already; `rig node attach` shows it".into()),
        Err(why) if is_absent(&why) => {}
        Err(why) => return Err(format!("{why}. Quit that one first, then run this again").into()),
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
    let by = format!("{}-{}", std::process::id(), now.as_nanos());
    let mut args = vec![TERMINAL_OPTION.to_owned(), format!("--{HELD_FLAG}={by}")];
    if let Some(named) = resume {
        let id = home.find(named)?;
        let session = home.session(&id);
        if session.runs_elsewhere() {
            let called = match session.name()? {
                Some(name) => format!("`{name}` ({id})"),
                None => id.to_string(),
            };
            return Err(format!(
                "session {called} is open in another rig. Quit that one first, with Ctrl+D on \
                 an empty line or /quit, and wait until it is closed. Then run this again"
            )
            .into());
        }
        args.extend(["--resume".to_owned(), id.to_string()]);
    }
    let program = std::env::current_exe()?;
    let args = args.into_iter().map(Into::into).collect();
    let mut config = HolderConfig::new(HELD, &program, args);
    config.stop_grace = GRACE;
    let own = start_detached(layout, &config, &program)?.id();
    if launch.terminal && std::io::stdout().is_terminal() && !detached {
        return show(layout);
    }
    eprintln!("rig: starting; the first start can take minutes");
    let began = Instant::now();
    loop {
        match is_ready(home, &by) {
            Ok(true) => break,
            Ok(false) if holder(layout)? != Some(own) => {
                let why = "it ended before it was ready; `rig node start` at a terminal shows why";
                return Err(why.into());
            }
            Ok(false) if began.elapsed() < START => std::thread::sleep(BEAT),
            Ok(false) => return Err("it is still not ready; `rig node attach` shows why".into()),
            Err(why) => {
                stop_own(layout, own)?;
                return Err(format!("{why}, so what was started is stopped again").into());
            }
        }
    }
    println!("It runs. `rig node attach` shows it.");
    Ok(ExitCode::SUCCESS)
}

/// The start that holds the Rig with the links, and how many of its agents work.
/// Fails for another Rig, with which one it is, and [`is_absent`] for none.
fn held(home: &Home) -> std::io::Result<(String, usize)> {
    let said = converse(home, "held", None)?;
    let (by, working) = said.split_once(' ').unwrap_or_default();
    let working = working.parse().map_err(std::io::Error::other)?;
    Ok((by.to_owned(), working))
}

/// Whether the Rig of the start `by` has the links. Fails once another has.
fn is_ready(home: &Home, by: &str) -> std::io::Result<bool> {
    match held(home) {
        Ok((it, _)) if it == by => Ok(true),
        Ok(_) => Err(std::io::Error::other(
            "another start of `rig node` came first",
        )),
        Err(why) if is_absent(&why) => Ok(false),
        Err(why) => Err(why),
    }
}

/// Whether no Rig has the links.
fn is_absent(why: &std::io::Error) -> bool {
    matches!(
        why.kind(),
        ErrorKind::NotFound | ErrorKind::ConnectionRefused
    )
}

/// Opens the tab by a private file, so that no command line has its code.
#[allow(
    clippy::disallowed_methods,
    reason = "the browser is the person's, and outlives this command"
)]
fn open(home: &Home, request: &str) -> Result<ExitCode, Box<dyn Error>> {
    let file = converse(home, request, None).map_err(|why| match is_absent(&why) {
        true => none(),
        false => why.to_string(),
    })?;
    let opener = if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let opened = std::process::Command::new(opener).arg(&file).status();
    if !opened.is_ok_and(|status| status.success()) {
        println!("Open this file in your browser within a minute:\n{file}");
    }
    Ok(ExitCode::SUCCESS)
}

/// What to do when no Rig answers.
fn none() -> String {
    format!(
        "no rig on this machine has the links to your others. `rig plugin enable {PLUGIN}` turns \
         them on, if that is not done. Then start rig as usual, or with `rig node start`"
    )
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

fn stop(
    launch: &Launch,
    home: &Home,
    layout: &HoldLayout,
    yes: bool,
) -> Result<ExitCode, Box<dyn Error>> {
    let own = holder(layout)?.ok_or("no rig is held here")?;
    // Another Rig that has the links says nothing of this one.
    let working = held(home).ok().map(|(_, working)| working);
    let what = match working {
        Some(0) => None,
        Some(1) => Some("1 agent is working".to_owned()),
        Some(count) => Some(format!("{count} agents are working")),
        None => Some("It does not say whether agents are working".to_owned()),
    };
    if let Some(what) = what.filter(|_| !yes) {
        if !launch.terminal {
            return Ok(refused(format_args!("{what}. --yes stops it all the same")));
        }
        if !confirmed(&format!("{what}. Stop it all the same?"))? {
            println!("It goes on.");
            return Ok(ExitCode::SUCCESS);
        }
    }
    if !stop_own(layout, own)? {
        return Err(
            "it ended by itself meanwhile. What `rig node status` shows now came later".into(),
        );
    }
    println!("It is stopped.");
    Ok(ExitCode::SUCCESS)
}

fn confirmed(question: &str) -> std::io::Result<bool> {
    let mut stderr = std::io::stderr();
    write!(stderr, "{question} [y/N] ")?;
    stderr.flush()?;
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    Ok(answer.trim().eq_ignore_ascii_case("y"))
}

/// Has the Rig that has the links do `request`, and the person answer what it
/// wants to know. Where there is none, `offline` is a command of the plugin that
/// does without one.
fn ask(
    launch: &Launch,
    home: &Home,
    request: &str,
    offline: &[&str],
) -> Result<ExitCode, Box<dyn Error>> {
    match converse(home, request, Some(launch)) {
        Ok(text) => {
            println!("{text}");
            Ok(ExitCode::SUCCESS)
        }
        Err(why) if !is_absent(&why) => Err(why.into()),
        Err(_) if offline.is_empty() => Err(none().into()),
        Err(_) if !config::chosen(home)?.on.iter().any(|it| it == PLUGIN) => Err(none().into()),
        Err(_) => {
            eprintln!("rig: no rig has the links now, so this is read from the disk");
            run::run(launch.clone(), offline, false)
        }
    }
}

/// Says `request` to the Rig that has the links, and gives what it says in the
/// end. What it asks meanwhile is for a person, if there is one at `launch`.
fn converse(home: &Home, request: &str, launch: Option<&Launch>) -> std::io::Result<String> {
    let other = |why: Box<dyn Error>| std::io::Error::other(why.to_string());
    let mut line = Line::connect(home)?;
    line.say(Kind::Ask, request)?;
    loop {
        match (line.hear()?, launch) {
            ((Kind::Done, text), _) => return Ok(text),
            ((Kind::Failed, text), _) => return Err(std::io::Error::other(text)),
            ((Kind::Say, text), _) => println!("{text}"),
            ((Kind::Secret, help), Some(launch)) => {
                let name = "not shown as you type".to_owned();
                let secret = DescribedSecret { name, help };
                let answer = ask_secret(launch, &secret).map_err(other)?;
                let answer = answer.ok_or_else(|| std::io::Error::other("stopped"))?;
                line.say(Kind::Answer, &answer)?;
            }
            ((Kind::Confirm, text), Some(_)) => {
                let answer = if confirmed(&text)? { "y" } else { "n" };
                line.say(Kind::Answer, answer)?;
            }
            _ => return Err(std::io::Error::other("the rig was not understood")),
        }
    }
}

#[cfg(test)]
mod tests;
