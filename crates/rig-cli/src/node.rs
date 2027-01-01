//! `rig node`: a Rig that keeps running with no window open, and this
//! machine's links to the user's others. The Rig is an ordinary one in a held
//! terminal (`rig_workspaces::hold`). All else is asked of the Rig that holds
//! the links, which has them from its node plugin.

use std::error::Error;
use std::io::{ErrorKind, IsTerminal, Write};
use std::process::ExitCode;
use std::time::Duration;

use rig_harness_protocol::launch::Launch;
use rig_harness_protocol::node::{HELD, HELD_FLAG, Kind, Line};
use rig_harness_protocol::{DescribedSecret, Home, TERMINAL_OPTION, config};
use rig_workspaces::hold::{
    AttachOutcome, HoldError, HoldLayout, HolderConfig, attach, list_sessions, start_detached,
    stop_session,
};

use crate::run::{ask_secret, refused};

pub(crate) const USAGE: &str = "\
Usage: rig node start [-r <id|name>] [--detached]
       rig node attach | stop [--yes] | status
       rig node open | invite | pair | unpair <name>

  start     Run rig so that its agents go on with no window open, and show it.
            With -r it goes on with that session, which no other rig may have
            open. With --detached, or without a terminal, it is not shown.
  attach    Show it in this terminal. Ctrl+\\ twice closes the view, and the
            agents go on.
  open      Show the agents in a tab of your browser. A tab that was open
            before ends.
  stop      End it. It asks first if agents are working; --yes does not ask.
  status    Which process holds this machine's links, and the paired machines.
  invite    Let another machine in: it gets the code that this one shows.
  pair      Enter that code on the other machine.
  unpair    Take a machine out again, with all that it has waiting.
";

/// How to turn the plugin on.
const PLUGIN: &str = "this needs the node plugin. Turn it on with `rig plugin add \
     rig_node::RigNodePlugin --crate rig-node`, then run this again";
/// How long the Rig has to stop its turns and save, before it is killed.
const GRACE: Duration = Duration::from_secs(20);
/// How often a Rig that starts is asked whether it is there.
const BEAT: Duration = Duration::from_millis(300);

type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub(crate) fn run(launch: &Launch, words: &[&str]) -> Result<ExitCode> {
    let home = launch.home();
    let layout = HoldLayout::new(home.root());
    match words {
        ["start", options @ ..] => start(launch, &home, &layout, options),
        ["attach"] => show(&layout),
        ["stop"] => stop(launch, &home, &layout, false),
        ["stop", "--yes"] => stop(launch, &home, &layout, true),
        ["status"] => ask(launch, &home, "status"),
        ["invite" | "pair"] if !launch.terminal => {
            Ok(refused("machines are paired at a terminal, by a person"))
        }
        ["open"] => open(&home),
        [request @ ("invite" | "pair")] => ask(launch, &home, request),
        ["unpair", name] => ask(launch, &home, &format!("unpair {name}")),
        _ => {
            eprint!("{USAGE}");
            Ok(ExitCode::from(rig_harness_protocol::REFUSED_EXIT_CODE))
        }
    }
}

fn is_held(layout: &HoldLayout) -> Result<bool> {
    let held = list_sessions(layout)?;
    Ok(held.iter().any(|session| session.name == HELD))
}

fn start(launch: &Launch, home: &Home, layout: &HoldLayout, options: &[&str]) -> Result<ExitCode> {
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
    let plugins = config::chosen(home)?;
    if !plugins.extra.iter().any(|extra| extra.krate == "rig-node") {
        return Err(PLUGIN.into());
    }
    let mut args = vec![TERMINAL_OPTION.to_owned(), format!("--{HELD_FLAG}")];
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
    start_detached(layout, &config, &program)?;
    if launch.terminal && std::io::stdout().is_terminal() && !detached {
        return show(layout);
    }
    eprintln!("rig: starting; the first start can take minutes");
    while status(home).is_err() {
        if !is_held(layout)? {
            return Err(
                "it ended before it was ready; `rig node start` at a terminal shows why".into(),
            );
        }
        std::thread::sleep(BEAT);
    }
    println!("It runs. `rig node attach` shows it.");
    Ok(ExitCode::SUCCESS)
}

/// Opens the tab by a private file, so that no command line has its code.
#[allow(
    clippy::disallowed_methods,
    reason = "the browser is the person's, and outlives this command"
)]
fn open(home: &Home) -> Result<ExitCode> {
    let file = answer(home, "open").map_err(|why| match why.kind() {
        ErrorKind::NotFound | ErrorKind::ConnectionRefused => none(),
        _ => why.to_string(),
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
        "no rig on this machine holds its links. `rig node start` starts one, or start rig as \
         usual; {PLUGIN}"
    )
}

fn show(layout: &HoldLayout) -> Result<ExitCode> {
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

/// What the Rig that holds the links answers to one question.
fn answer(home: &Home, request: &str) -> std::io::Result<String> {
    let mut line = Line::connect(home)?;
    line.say(Kind::Ask, request)?;
    match line.hear()? {
        (Kind::Done, text) => Ok(text),
        (_, text) => Err(std::io::Error::other(text)),
    }
}

fn status(home: &Home) -> std::io::Result<String> {
    answer(home, "status")
}

fn stop(launch: &Launch, home: &Home, layout: &HoldLayout, yes: bool) -> Result<ExitCode> {
    if !is_held(layout)? {
        return Err("no rig is held here".into());
    }
    let working = answer(home, "working").ok();
    let working = working.and_then(|count| count.parse::<usize>().ok());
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
    stop_session(layout, HELD, GRACE + Duration::from_secs(10))?;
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

/// Has the Rig that holds the links do `request`, and the person answer what it
/// wants to know.
fn ask(launch: &Launch, home: &Home, request: &str) -> Result<ExitCode> {
    let mut line = match Line::connect(home) {
        Ok(line) => line,
        Err(why)
            if matches!(
                why.kind(),
                ErrorKind::NotFound | ErrorKind::ConnectionRefused
            ) =>
        {
            return Err(none().into());
        }
        Err(why) => return Err(why.into()),
    };
    line.say(Kind::Ask, request)?;
    loop {
        match line.hear()? {
            (Kind::Say, text) => println!("{text}"),
            (Kind::Secret, text) => {
                let secret = DescribedSecret {
                    name: "not shown as you type".to_owned(),
                    help: text,
                };
                let Some(answer) = ask_secret(launch, &secret)? else {
                    return Ok(ExitCode::from(rig_harness_protocol::SIGNAL_EXIT_CODE));
                };
                line.say(Kind::Answer, &answer)?;
            }
            (Kind::Confirm, text) => {
                let answer = if confirmed(&text)? { "y" } else { "n" };
                line.say(Kind::Answer, answer)?;
            }
            (Kind::Done, text) => {
                println!("{text}");
                return Ok(ExitCode::SUCCESS);
            }
            (Kind::Failed, text) => return Err(text.into()),
            (Kind::Ask | Kind::Answer, _) => return Err("the rig was not understood".into()),
        }
    }
}
