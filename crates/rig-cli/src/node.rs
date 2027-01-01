//! Runs this launcher in a held terminal and connects terminal views to it.

use std::error::Error;
use std::io::{IsTerminal, Read, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use rig_harness_protocol::launch::Launch;
use rig_harness_protocol::{Home, RunDir, TERMINAL_OPTION, is_free};
use rig_workspaces::hold::state::Held;
use rig_workspaces::hold::{
    AttachOutcome, HoldError, HoldLayout, HolderConfig, attach, holder::start_linked,
};

use crate::run::refused;

pub(crate) const USAGE: &str = "\
Usage: rig node start [-r <id|name>]
       rig node [--window] attach | stop [--yes] | status

  start     Build here. Keep this window open until Rig says it is held.
  attach    Move the view here. Ctrl+\\ twice leaves the agents running.
  stop      End it, even if agents are working. --yes skips confirmation.
  status    Show the state of the held Rig.
";

pub(crate) const UNATTENDED: &str = "--held-unattended";
const HELD: &str = "node";
const GRACE: Duration = Duration::from_secs(20);

// Also discard type-ahead when the start fails before entering a raw view.
struct Caller;

impl Drop for Caller {
    fn drop(&mut self) {
        // SAFETY: this only discards pending input on this command's own terminal.
        unsafe {
            libc::tcflush(libc::STDIN_FILENO, libc::TCIFLUSH);
        }
    }
}

#[cfg(target_os = "macos")]
fn desktop(_: &Launch) -> Result<String, Box<dyn Error>> {
    let session =
        rig_harness_protocol::launch::desktop_session().ok_or("not at the Mac's screen")?;
    Ok(format!("window-{session}"))
}

#[cfg(not(target_os = "macos"))]
fn desktop(launch: &Launch) -> Result<String, Box<dyn Error>> {
    use rig_harness_protocol::launch::Display;
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::os::unix::fs::MetadataExt;
    let mut key = DefaultHasher::new();
    match launch
        .display
        .as_ref()
        .ok_or("--window needs a graphical display")?
    {
        Display::Wayland(path) => {
            let socket = path.metadata()?;
            (socket.dev(), socket.ino()).hash(&mut key);
        }
        Display::X11(display) => (display, std::env::var_os("XDG_SESSION_ID")).hash(&mut key),
    }
    Ok(format!("window-{:x}", key.finish()))
}

pub(crate) fn channel(launch: &Launch) -> Result<UnixStream, Box<dyn Error>> {
    let layout = HoldLayout::new(launch.home().root()).launcher();
    Ok(Held::contact(&layout, &desktop(launch)?)?
        .ok_or("window holder gone")?
        .window()?)
}

pub(crate) fn run(launch: &Launch, words: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    let home = launch.home();
    let layout = HoldLayout::new(home.root()).launcher();
    let (name, words) = match words {
        ["--window", rest @ ..] => (desktop(launch)?, rest),
        _ => (HELD.to_owned(), words),
    };
    let window = name != HELD;
    let reveal = || -> Result<ExitCode, Box<dyn Error>> {
        Held::contact(&layout, &name)?
            .ok_or("no running window")?
            .show(GRACE)?;
        Ok(ExitCode::SUCCESS)
    };
    match words {
        ["start"] | ["start", "-r", _] => {
            if window && words.len() != 1 {
                return Ok(refused(USAGE));
            }
            let option = if window { "--window" } else { TERMINAL_OPTION };
            let _caller = Caller;
            let mut args = vec![UNATTENDED.into(), option.into()];
            let view = !window && launch.terminal && std::io::stdout().is_terminal();
            if let [_, _, named] = words {
                args.push("--resume".into());
                args.push(home.find(named)?.to_string().into());
            }
            if Held::contact(&layout, &name)?.is_some() {
                if window {
                    return reveal();
                }
                return Err("already running: rig node attach".into());
            }
            let mut command = launch.reexec();
            if !crate::run::before_hold(launch, &mut command)? {
                return Ok(ExitCode::FAILURE);
            }
            let mut config = HolderConfig::new(name.as_str(), command.get_program(), args);
            config.stop_grace = GRACE;
            let (mut holder, mut link) = match start_linked(&layout, &config, command) {
                Err(HoldError::AlreadyHeld(_)) if window => return reveal(),
                Err(HoldError::AlreadyHeld(_)) => {
                    return Err("already running: rig node attach".into());
                }
                result => result?,
            };
            let mut leader = [0; 4];
            link.read_exact(&mut leader)?;
            eprintln!("Rig is now held in the background.");
            let run = home.run(u32::from_le_bytes(leader));
            if view {
                return show(&layout, Some((link, run)));
            }
            let began = Instant::now();
            // A non-interactive start observes this exact holder, not a terminal view.
            drop(link);
            loop {
                if let Some(status) = holder.try_wait()? {
                    return Err(format!("Rig ended before it was ready ({status}). Run `rig node start` at a terminal to see why").into());
                }
                if run.heard_ready()
                    && (window || run.took_screen())
                    && !is_free(&run.lock())
                    && holder.try_wait()?.is_none()
                {
                    println!("running");
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
                if began.elapsed() > Duration::from_secs(45 * 60) {
                    return Err("Rig is still starting. Use `rig node attach` to see why".into());
                }
            }
        }
        ["attach"] if window => return reveal(),
        ["attach"] => return show(&layout, None),
        ["status"] => println!("{}", status(&home, &layout, &name)),
        ["stop"] | ["stop", "--yes"] => {
            let ask = words == ["stop"];
            if ask && !launch.terminal {
                return Ok(refused("stopping Rig without a terminal requires --yes"));
            }
            let Some(held) = Held::contact(&layout, &name)? else {
                if !is_free(&home.build_lock()) {
                    println!(
                        "Nothing is held yet. A foreground build must be stopped where it started."
                    );
                    return Ok(ExitCode::SUCCESS);
                }
                return Err("no Rig is held here".into());
            };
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

pub(crate) fn enable_input(home: &Home) -> bool {
    let layout = HoldLayout::new(home.root()).launcher();
    let Ok(Some(held)) = Held::contact(&layout, HELD) else {
        return false;
    };
    held.enable_input().is_ok()
}

fn status(home: &Home, layout: &HoldLayout, name: &str) -> &'static str {
    match Held::contact(layout, name) {
        Ok(None) => "none",
        Err(_) => "not answering",
        Ok(Some(held)) if held.stopping => "stopping",
        Ok(Some(held)) => {
            let run = home.run(held.leader);
            if run.heard_ready() && (name != HELD || run.took_screen()) && !is_free(&run.lock()) {
                "running"
            } else {
                "starting"
            }
        }
    }
}

fn show(
    layout: &HoldLayout,
    initial: Option<(UnixStream, RunDir)>,
) -> Result<ExitCode, Box<dyn Error>> {
    eprintln!("Ctrl+\\ twice closes this view. The agents go on.");
    match initial.map_or_else(
        || attach(layout, HELD),
        |(link, run)| attach::initial(link, || run.heard_ready()),
    ) {
        Ok(AttachOutcome::Moved) => {
            eprintln!("moved to another window; your agents go on");
            Ok(ExitCode::SUCCESS)
        }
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
        Err(HoldError::Disconnected)
            if status(&Home::at(layout.rig_home()), layout, HELD) == "running" =>
        {
            Err("disconnected, your agents go on. Use `rig node attach` to return".into())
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
