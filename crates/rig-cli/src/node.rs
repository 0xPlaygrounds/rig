//! Runs this launcher in a held terminal and connects terminal views to it.

use std::error::Error;
use std::io::{IsTerminal, Read, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use rig_harness_protocol::launch::Launch;
use rig_harness_protocol::{Home, TERMINAL_OPTION, is_free};
use rig_workspaces::hold::state::Held;
use rig_workspaces::hold::{
    AttachOutcome, FrameDecoder, HoldError, HoldLayout, HolderConfig, ServerFrame, attach,
    holder::start_linked,
};

use crate::run::refused;

pub(crate) const USAGE: &str = "\
Usage: rig node start [-r <id|name>]
       rig node [--window] attach | stop [--yes] | status

  start     Start Rig here or resume a session. Attach if on a terminal.
  attach    Show it here. Ctrl+\\ twice closes the view, not the agents.
  stop      End it, even if agents are working. --yes skips confirmation.
  status    Show the state of the held Rig.
";

pub(crate) const UNATTENDED: &str = "--held-unattended";
const HELD: &str = "node";
const GRACE: Duration = Duration::from_secs(20);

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
            let mut args = vec![option.into()];
            let view = !window && launch.terminal && std::io::stdout().is_terminal();
            if !view {
                args.insert(0, UNATTENDED.into());
            }
            if let [_, _, named] = words {
                args.push("--resume".into());
                args.push(home.find(named)?.to_string().into());
            }
            let program = std::env::current_exe()?;
            let mut config = HolderConfig::new(name.as_str(), &program, args);
            config.stop_grace = GRACE;
            eprintln!("rig: starting; the first build can take minutes");
            let (mut holder, mut link) = match start_linked(&layout, &config, &program) {
                Err(HoldError::AlreadyHeld(_)) if window => return reveal(),
                Err(HoldError::AlreadyHeld(_)) => {
                    return Err("already running: rig node attach".into());
                }
                result => result?,
            };
            let mut leader = [0; 4];
            link.read_exact(&mut leader)?;
            if view {
                return show(&layout, Some(link));
            }
            let run = home.run(u32::from_le_bytes(leader));
            let began = Instant::now();
            let mut decoder = FrameDecoder::new();
            let mut tail = Vec::new();
            link.set_read_timeout(Some(Duration::from_millis(200)))?;
            loop {
                let mut buf = [0; 8192];
                match link.read(&mut buf) {
                    Ok(0) => return Err("Rig ended before it was ready".into()),
                    Ok(n) => decoder.push(buf.get(..n).unwrap_or_default()),
                    Err(e)
                        if matches!(
                            e.kind(),
                            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                        ) => {}
                    Err(e) => return Err(e.into()),
                }
                while let Some(frame) = decoder.next_server_frame()? {
                    match frame {
                        ServerFrame::Output(bytes) => {
                            tail.extend(bytes);
                            tail.drain(..tail.len().saturating_sub(1024));
                        }
                        ServerFrame::Exit(code) => {
                            let output = String::from_utf8_lossy(&tail);
                            if let Some(name) =
                                output.trim_end().lines().next_back().and_then(|line| {
                                    line.strip_prefix("error: missing RIG_SECRET_")
                                })
                            {
                                return Err(format!(
                                    "missing RIG_SECRET_{name}; set it or start at a terminal"
                                )
                                .into());
                            }
                            return Err(format!("Rig ended before it was ready ({code}). Run `rig node start` at a terminal to see why").into());
                        }
                    }
                }
                if run.heard_ready()
                    && (window || run.took_screen())
                    && !is_free(&run.lock())
                    && holder.try_wait()?.is_none()
                {
                    println!("running");
                    break;
                }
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
            let held = Held::contact(&layout, &name)?.ok_or("no Rig is held here")?;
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

fn show(layout: &HoldLayout, initial: Option<UnixStream>) -> Result<ExitCode, Box<dyn Error>> {
    eprintln!("Ctrl+\\ twice closes this view. The agents go on.");
    match initial.map_or_else(|| attach(layout, HELD), attach::initial) {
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
