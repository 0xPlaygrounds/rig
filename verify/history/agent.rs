// CI appends this script to the launcher unit target. The process is the PTY child.
#[cfg(target_os = "linux")]
#[test]
fn scripted_history_terminal() -> std::io::Result<()> {
    use crate::host::cli::{AppCliExt, Front};
    use std::fs::{self, OpenOptions};
    use std::io::{Read, Write};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    let Some(dir) = std::env::var_os("HISTORY") else {
        return Ok(());
    };
    let lab = std::path::PathBuf::from(dir);
    let home = Home::at(lab.join("home"));
    let pid = std::process::id();
    let session = std::env::var("RIG_SESSION").unwrap_or_default();
    let run = std::env::var("RIG_RUN").unwrap_or_default();
    let cwd = std::env::current_dir()?;
    let event = |name: &str| -> std::io::Result<()> {
        let mut out = OpenOptions::new()
            .append(true)
            .create(true)
            .open(lab.join("events"))?;
        let line = format!("{name}\t{pid}\t{session}\t{run}\t{}\n", cwd.display());
        out.write_all(line.as_bytes())
    };
    // An older build neither marks itself ready nor asks for the mouse.
    let old = lab.join("old").exists();
    let emit = || -> std::io::Result<()> {
        let mut out = std::io::stdout().lock();
        let mouse = if old || lab.join("no-mouse").exists() {
            ""
        } else {
            "\x1b[?1006h"
        };
        write!(out, "\x1b[?2004h{mouse}VIEW:{pid}\n")?;
        out.flush()
    };
    let tick = Duration::from_millis(5);
    let resized = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(libc::SIGWINCH, resized.clone())?;
    let status = std::process::Command::new("stty")
        .args(["raw", "-echo"])
        .status()?;
    if !status.success() {
        return Err(std::io::Error::other("missing PTY"));
    }
    let mut ledger = OpenOptions::new()
        .create(true)
        .append(true)
        .open(lab.join(format!("input-{pid}")))?;
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let mut buf = [0; 8192];
        while let Ok(n) = stdin.read(&mut buf) {
            if n == 0 || ledger.write_all(buf.get(..n).unwrap_or_default()).is_err() {
                break;
            }
        }
    });
    let mut app = App::new();
    app.add_message::<AppExit>()
        .insert_resource(Invoked {
            args: Invocation::default(),
            terminal: true,
        })
        .add_plugins((TaskPoolPlugin::default(), AgentPlugin))
        .add_plugins((LauncherPlugin, ExitPlugin))
        .add_front(Front::new("view").on_terminal());
    app.finish();
    fs::write(
        home.root().join("sessions").join(&session).join("saved"),
        [],
    )?;
    event("enter")?;
    while lab.join("before-screen").exists() {
        std::thread::sleep(tick);
    }
    if !old {
        app.cleanup();
    }
    event("screen")?;
    if lab.join("early-mode").exists() {
        emit()?;
    }
    while lab.join("before-ready").exists() {
        std::thread::sleep(tick);
    }
    if !old {
        app.update();
    }
    event("ready")?;
    emit()?;
    loop {
        if resized.swap(false, Ordering::SeqCst) {
            emit()?;
        }
        if let Ok(action) = fs::read_to_string(lab.join("action")) {
            fs::remove_file(lab.join("action"))?;
            let mut out = std::io::stdout().lock();
            out.write_all(b"\x1b[?1006l\x1b[?2004l")?;
            out.flush()?;
            if action == "program" {
                // Another program has the terminal; its input lands in the same ledger.
                write!(out, "PROGRAM\n")?;
                out.flush()?;
                drop(out);
                while !lab.join("program-done").exists() {
                    std::thread::sleep(tick);
                }
                fs::remove_file(lab.join("program-done"))?;
                emit()?;
                event("back")?;
                continue;
            }
            if action == "reload" || action.starts_with("switch ") {
                fs::write(std::path::Path::new(&run).join("end"), action)?;
                std::process::exit(75);
            }
            std::process::exit(0);
        }
        if !old {
            app.update();
        }
        if app.should_exit().is_some() {
            std::process::exit(1);
        }
        std::thread::sleep(tick);
    }
}
