//! Runs this launcher in a held terminal and connects terminal views to it.

use std::error::Error;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use rig_harness_protocol::launch::Launch;
use rig_harness_protocol::{Home, RunDir, TERMINAL_OPTION};
use rig_workspaces::hold::state::Held;
use rig_workspaces::hold::{
    AttachOutcome, HoldError, HoldLayout, HolderConfig, attach,
    holder::{DESKTOP, start_linked},
};

pub(crate) const UNATTENDED: &str = "--held-unattended";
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

fn current() -> String {
    std::env::var("RIG_NODE_RUN").unwrap_or_else(|_| std::process::id().to_string())
}

pub(crate) fn view_control(home: &Home) -> Result<std::path::PathBuf, HoldError> {
    HoldLayout::new(home.root())
        .launcher()
        .control_path(&current())
}

pub(crate) fn channel(launch: &Launch) -> Result<UnixStream, Box<dyn Error>> {
    let layout = HoldLayout::new(launch.home().root()).launcher();
    Ok(Held::contact(&layout, &current())?
        .ok_or("window holder gone")?
        .window()?)
}

pub(crate) fn enable_input(home: &Home) -> bool {
    let layout = HoldLayout::new(home.root()).launcher();
    let Ok(Some(held)) = Held::contact(&layout, &current()) else {
        return false;
    };
    held.enable_input(std::process::id()).is_ok()
}

pub(super) fn start(
    home: &Home,
    key: &str,
    mut command: std::process::Command,
    window: bool,
    extra: Vec<std::ffi::OsString>,
) -> Result<(std::process::Child, UnixStream, RunDir), HoldError> {
    let layout = HoldLayout::new(home.root()).launcher();
    let option = if window { "--window" } else { TERMINAL_OPTION };
    let mut args = vec![UNATTENDED.into(), option.into()];
    args.extend(extra);
    command.env("RIG_NODE_RUN", key);
    let mut config = HolderConfig::new(key, command.get_program(), args);
    config.stop_grace = GRACE;
    let (holder, mut link) = start_linked(&layout, &config, command)?;
    let mut leader = [0; 4];
    link.read_exact(&mut leader)?;
    Ok((holder, link, home.run(u32::from_le_bytes(leader))))
}

pub(crate) fn launch(launch: Launch, args: &[&str]) -> Result<ExitCode, Box<dyn Error>> {
    let home = launch.home();
    let report = crate::run::before_hold(&launch)?;
    let mut invocation = match report.invocation(args) {
        Ok(invocation) => invocation,
        Err(why) => return Ok(crate::run::refused(why)),
    };
    let window = invocation.has_flag("window");
    if invocation.is_headless()
        || invocation.has_flag("json")
        || invocation.command.is_some()
        || (!launch.terminal && !window)
        || (window && report.keeps_terminal(args))
    {
        return crate::run::run(launch, args, false);
    }
    let _caller = Caller;
    // The holder adds the front. Canonical option values cannot become launcher switches.
    invocation.flags.retain(|(name, _)| name != "window");
    let mut extra = invocation.to_args();
    if let Some(saved) = report.resume(args) {
        extra.push("--resume".into());
        extra.push(home.find(&saved)?.to_string().into());
    }
    let mut command = launch.reexec();
    command.env_remove(DESKTOP).env_remove("RIG_NODE_START");
    if window {
        command.env(DESKTOP, desktop(&launch)?);
    }
    if !crate::run::held_secrets(&launch, &mut command, &report)? {
        return Ok(ExitCode::FAILURE);
    }
    super::ensure(&launch)?;
    let key = uuid::Uuid::new_v4().to_string();
    let (mut holder, link, run) = start(&home, &key, command, window, extra)?;
    eprintln!("Rig is now held in the background.");
    if !window {
        return show(
            &HoldLayout::new(home.root()).launcher(),
            &key,
            Some((link, run)),
        );
    }
    drop(link);
    let began = Instant::now();
    while !run.heard_ready() {
        if holder.try_wait()?.is_some() {
            return Err("window closed before startup".into());
        }
        if began.elapsed() > Duration::from_secs(2700) {
            return Err("window still starting".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Ok(ExitCode::SUCCESS)
}

pub(super) fn choose(launch: &Launch, name: Option<&str>) -> Result<ExitCode, Box<dyn Error>> {
    super::ensure(launch)?;
    let home = launch.home();
    let rows = super::sessions(&home)?;
    let row = select(&rows, name)?;
    let layout = HoldLayout::new(home.root()).launcher();
    let held = Held::contact(&layout, &row.incarnation)?.ok_or("session has no held view")?;
    if let Some(display) = &held.desktop {
        if desktop(launch).as_ref().ok() != Some(display) {
            return Err(format!("window running on {display:?}").into());
        }
        held.show(GRACE)?;
        return Ok(ExitCode::SUCCESS);
    }
    show(&layout, &row.incarnation, None)
}

fn show(
    layout: &HoldLayout,
    key: &str,
    initial: Option<(UnixStream, RunDir)>,
) -> Result<ExitCode, Box<dyn Error>> {
    eprintln!("Ctrl+\\ twice closes this view. The agents go on.");
    let mut initial = initial;
    loop {
        let outcome = initial.take().map_or_else(
            || attach(layout, key),
            |(link, run)| attach::initial(link, || run.heard_ready()),
        )?;
        match outcome {
            AttachOutcome::Moved => {
                eprintln!(
                    "Shown in another terminal. Press Enter to take it back, or Ctrl+D to leave."
                );
                let mut line = String::new();
                if std::io::stdin().read_line(&mut line)? == 0 || !line.trim().is_empty() {
                    return Ok(ExitCode::SUCCESS);
                }
            }
            AttachOutcome::Detached => {
                eprintln!("The agents go on. `rig node attach` shows them again.");
                return Ok(ExitCode::SUCCESS);
            }
            AttachOutcome::Exited(code) => {
                return Ok(u8::try_from(code).map_or(ExitCode::FAILURE, ExitCode::from));
            }
        }
    }
}

pub(super) fn select<'a>(
    rows: &'a [rig_nodes::SessionRow],
    name: Option<&str>,
) -> Result<&'a rig_nodes::SessionRow, Box<dyn Error>> {
    if rows.is_empty() {
        return Err("no live sessions; run rig to start one".into());
    }
    let row = if let Some(name) = name {
        super::find(rows, name).ok_or("no unique session by that name; use an ID")?
    } else {
        for (i, name) in rig_nodes::SessionRow::names(rows).iter().enumerate() {
            eprintln!("{}: {name}", i + 1);
        }
        eprint!("Session number: ");
        std::io::stderr().flush()?;
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        rows.get(line.trim().parse::<usize>()?.wrapping_sub(1))
            .ok_or("no such session")?
    };
    Ok(row)
}
