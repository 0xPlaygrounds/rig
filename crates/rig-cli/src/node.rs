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
    AttachOutcome, HoldError, HoldLayout, HolderConfig, attach,
    holder::{DESKTOP, start_linked},
};

use crate::run::refused;

pub(crate) const USAGE: &str = "\
Usage: rig node start [-r <id|name>]
       rig node attach | stop [--yes] | status

  start     Build here. Keep this window open until Rig says it is held.
  attach    Show the window or move the terminal view here. Ctrl+\\ twice detaches.
  stop      End it, even if agents are working. --yes skips confirmation.
  status    Show the state of the held Rig and where its window runs.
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
    Ok(format!("Mac login {session}"))
}

#[cfg(not(target_os = "macos"))]
fn desktop(launch: &Launch) -> Result<String, Box<dyn Error>> {
    use rig_harness_protocol::launch::Display;
    match &launch.display {
        Some(Display::Wayland(path)) => Ok(format!(
            "Wayland {}",
            rig_harness_protocol::fs::canonicalize(path)?.display()
        )),
        Some(Display::X11(display)) => Ok(format!("X11 {display}")),
        None => Err("--window needs a graphical display".into()),
    }
}

fn reveal(launch: &Launch, held: Held) -> Result<ExitCode, Box<dyn Error>> {
    let Some(display) = &held.desktop else {
        return Err("Rig is held in a terminal. Use `rig node attach`".into());
    };
    if desktop(launch).as_ref().ok() != Some(display) {
        return Err(format!(
            "Rig is running on {display:?}. Use `rig --window` there or `rig node stop` here"
        )
        .into());
    }
    held.show(GRACE)?;
    Ok(ExitCode::SUCCESS)
}

pub(crate) fn view_control(home: &Home) -> Result<std::path::PathBuf, HoldError> {
    HoldLayout::new(home.root()).launcher().control_path(HELD)
}

pub(crate) fn channel(launch: &Launch) -> Result<UnixStream, Box<dyn Error>> {
    let layout = HoldLayout::new(launch.home().root()).launcher();
    Ok(Held::contact(&layout, HELD)?
        .ok_or("window holder gone")?
        .window()?)
}

pub(crate) fn run(launch: &Launch, words: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    let home = launch.home();
    let layout = HoldLayout::new(home.root()).launcher();
    let window = words == ["--window"];
    match words {
        ["--window"] | ["start"] | ["start", "-r", _] => {
            let option = if window { "--window" } else { TERMINAL_OPTION };
            let _caller = Caller;
            let mut args = vec![UNATTENDED.into(), option.into()];
            let view = !window && launch.terminal && std::io::stdout().is_terminal();
            if let [_, _, named] = words {
                args.push("--resume".into());
                args.push(home.find(named)?.to_string().into());
            }
            if let Some(held) = Held::contact(&layout, HELD)? {
                if window {
                    return reveal(launch, held);
                }
                return Err("already running: rig node attach".into());
            }
            let mut command = launch.reexec();
            command.env_remove(DESKTOP);
            if window {
                command.env(DESKTOP, desktop(launch)?);
            }
            if !crate::run::before_hold(launch, &mut command, window)? {
                return Ok(ExitCode::FAILURE);
            }
            let mut config = HolderConfig::new(HELD, command.get_program(), args);
            config.stop_grace = GRACE;
            let (mut holder, mut link) = match start_linked(&layout, &config, command) {
                Err(HoldError::AlreadyHeld(_)) if window => {
                    let held =
                        Held::contact(&layout, HELD)?.ok_or("Rig is starting. Try again.")?;
                    return reveal(launch, held);
                }
                Err(HoldError::AlreadyHeld(_)) => {
                    return Err("already running: rig node attach".into());
                }
                result => result?,
            };
            let mut leader = [0; 4];
            link.read_exact(&mut leader)?;
            eprintln!("Rig is now held in the background.");
            let leader = u32::from_le_bytes(leader);
            let run = home.run(leader);
            if view {
                return show(&layout, Some((link, run)));
            }
            let began = Instant::now();
            // Keep the handshake across the build even if the socket name moves.
            drop(link);
            let input = if window {
                None
            } else {
                Some(Held::contact(&layout, HELD)?.ok_or(HoldError::Disconnected)?)
            };
            loop {
                if let Some(status) = holder.try_wait()? {
                    return Err(format!("Rig ended before it was ready ({status}). Run `rig node start` at a terminal to see why").into());
                }
                if ready(&run, window) && holder.try_wait()?.is_none() {
                    if let Some(held) = input {
                        held.enable_input(leader)?;
                    }
                    println!("running");
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
                if began.elapsed() > Duration::from_secs(45 * 60) {
                    return Err("Rig is still starting. Use `rig node attach` to see why".into());
                }
            }
        }
        ["attach"] => {
            if let Some(held) = Held::contact(&layout, HELD)?
                && held.desktop.is_some()
            {
                return reveal(launch, held);
            }
            return show(&layout, None);
        }
        ["status"] => println!("{}", status(&home, &layout)),
        ["stop"] | ["stop", "--yes"] => {
            let ask = words == ["stop"];
            if ask && !launch.terminal {
                return Ok(refused("stopping Rig without a terminal requires --yes"));
            }
            let Some(held) = Held::contact(&layout, HELD)? else {
                if !is_free(&home.build_lock()) {
                    println!(
                        "Nothing is held yet. A foreground build must be stopped where it started."
                    );
                    return Ok(ExitCode::SUCCESS);
                }
                return Err("no Rig is held here".into());
            };
            if let Some(display) = &held.desktop {
                eprintln!("Stopping the window Rig on {display:?}");
            }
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
    held.enable_input(std::process::id()).is_ok()
}

fn ready(run: &RunDir, window: bool) -> bool {
    run.heard_ready() && (window || run.took_screen()) && !is_free(&run.lock())
}

fn status(home: &Home, layout: &HoldLayout) -> &'static str {
    match Held::contact(layout, HELD) {
        Ok(None) => "none",
        Err(_) => "not answering",
        Ok(Some(held)) if held.stopping => "stopping",
        Ok(Some(held)) => {
            if let Some(display) = &held.desktop {
                eprintln!("Window Rig on {display:?}. End with `rig node stop`.");
            }
            let window = held.desktop.is_some();
            if (window || held.input_enabled) && ready(&home.run(held.leader), window) {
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
            if status(&Home::at(layout.rig_home()), layout) == "running" =>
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
