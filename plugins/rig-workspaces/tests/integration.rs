//! End-to-end integration tests for the holder and the `rig-hold` binary.
//!
//! Runs real programs inside PTYs, including a real `ratatui` + `crossterm`
//! full-screen program to verify same-size reattach repaints.

#![cfg(unix)]
#![allow(clippy::disallowed_methods, reason = "test fixtures")]

use std::fs;
use std::io::{self, Read as _, Write as _};
use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _, PermissionsExt as _};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use rig_workspaces::hold::state::Held;
use rig_workspaces::hold::{
    ClientFrame, FrameDecoder, HoldError, HoldLayout, HolderConfig, MAX_FRAME_LEN, RIG_HOME_ENV,
    ServerFrame, list_sessions, read_server_frame, run_holder, start_detached, stop_session,
    write_client_frame,
};

mod common;
use common::{Process, drain, until};

const BIN: &str = env!("CARGO_BIN_EXE_rig-hold");
const IO_TIMEOUT: Duration = Duration::from_secs(10);
const RAT_HELPER_ENV: &str = "RIG_HOLD_TEST_RATATUI_HELPER";

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

/// Private temporary `RIG_HOME` removed on drop. Kept short under `/tmp`
/// (or `TMPDIR`) so Unix socket paths always fit well within `sun_path`.
struct TempRigHome {
    dir: PathBuf,
}

impl TempRigHome {
    fn new(tag: &str) -> Self {
        let id = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let base = std::env::temp_dir();
        let dir = base.join(format!("rh-{tag}-{pid}-{id}"));
        checked(fs::DirBuilder::new().mode(0o700).create(&dir));
        Self { dir }
    }

    fn layout(&self) -> HoldLayout {
        HoldLayout::new(&self.dir)
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(BIN);
        cmd.env(RIG_HOME_ENV, self.path());
        cmd
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempRigHome {
    fn drop(&mut self) {
        let layout = self.layout();
        if let Ok(sessions) = list_sessions(&layout) {
            for session in sessions {
                let _ = stop_session(&layout, &session.name, IO_TIMEOUT);
            }
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn connect_client(layout: &HoldLayout, name: &str, cols: u16, rows: u16) -> UnixStream {
    let sock = checked(layout.socket_path(name));
    let mut stream = checked(UnixStream::connect(sock));
    checked(stream.set_read_timeout(Some(IO_TIMEOUT)));
    checked(stream.set_write_timeout(Some(IO_TIMEOUT)));
    checked(write_client_frame(
        &mut stream,
        &ClientFrame::Resize { cols, rows },
    ));
    stream
}

#[track_caller]
fn read_until_contains(stream: &mut UnixStream, needle: &str) -> String {
    let mut collected = String::new();
    let deadline = Instant::now() + IO_TIMEOUT;
    while Instant::now() < deadline {
        match read_server_frame(stream) {
            Ok(Some(ServerFrame::Output(bytes))) => {
                collected.push_str(&String::from_utf8_lossy(&bytes));
                if collected.contains(needle) {
                    return collected;
                }
            }
            other => {
                assert!(
                    collected.contains(needle),
                    "expected {needle:?}, got {other:?} after {collected:?}"
                );
                return collected;
            }
        }
    }
    assert!(
        collected.contains(needle),
        "timed out waiting for {needle:?}; output so far: {collected:?}"
    );
    collected
}

#[track_caller]
fn read_until_exit(stream: &mut UnixStream) -> (String, i32) {
    let mut collected = String::new();
    let deadline = Instant::now() + IO_TIMEOUT;
    loop {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for Exit after {collected:?}"
        );
        let frame = checked(read_server_frame(stream));
        match checked(frame.ok_or("EOF before Exit")) {
            ServerFrame::Output(bytes) => collected.push_str(&String::from_utf8_lossy(&bytes)),
            ServerFrame::Exit(code) => {
                let next = read_server_frame(stream);
                assert!(
                    matches!(next, Ok(None)),
                    "expected EOF after Exit({code}), got {next:?}"
                );
                return (collected, code);
            }
        }
    }
}

fn spawn_holder_thread(
    layout: HoldLayout,
    config: HolderConfig,
) -> thread::JoinHandle<Result<i32, HoldError>> {
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        run_holder(
            &layout,
            &config,
            Some(Box::new(move || {
                let _ = tx.send(());
            })),
        )
    });
    assert!(
        rx.recv_timeout(IO_TIMEOUT).is_ok(),
        "holder did not signal readiness"
    );
    handle
}

#[track_caller]
fn checked<T>(result: Result<T, impl std::fmt::Debug>) -> T {
    assert!(
        result.is_ok(),
        "unexpected error: {:?}",
        result.as_ref().err()
    );
    let Ok(value) = result else {
        std::process::abort()
    };
    value
}

fn shell(name: &str, script: &str) -> HolderConfig {
    HolderConfig::new(name, "sh", vec!["-c".into(), script.into()])
}

#[track_caller]
fn input(stream: &mut UnixStream, bytes: impl Into<Vec<u8>>) {
    checked(write_client_frame(
        stream,
        &ClientFrame::Input(bytes.into()),
    ));
}

#[test]
fn output_and_input_reach_client_and_program() {
    let home = TempRigHome::new("io");
    let layout = home.layout();
    let config = shell(
        "io-test",
        "printf 'READY\\n'; IFS= read -r line; printf 'ECHO:%s\\n' \"$line\"",
    );
    let handle = spawn_holder_thread(layout.clone(), config);

    let mut client = connect_client(&layout, "io-test", 80, 24);
    input(&mut client, b"hello-pty\n");
    let (out, exit) = read_until_exit(&mut client);
    assert!(out.contains("ECHO:hello-pty"), "output was: {out:?}");
    assert_eq!(exit, 0);

    let joined = handle.join();
    assert!(matches!(joined, Ok(Ok(0))), "holder result: {joined:?}");
}

#[test]
fn backpressured_input_reaches_raw_pty_in_order() {
    let home = TempRigHome::new("paste");
    let layout = home.layout();
    let mut bytes = vec![b'x'; MAX_FRAME_LEN];
    bytes.extend_from_slice(b"tail");
    let expected = home.path().join("expected");
    assert!(fs::write(&expected, &bytes).is_ok());
    let config = shell("paste", "read -r _; stty raw -echo; printf READY; sleep 1; head -c $(wc -c <expected) | cmp - expected").with_cwd(home.path());
    let handle = spawn_holder_thread(layout.clone(), config);
    let mut client = connect_client(&layout, "paste", 80, 24);
    input(&mut client, b"\n");
    read_until_contains(&mut client, "READY");
    input(&mut client, bytes);
    assert_eq!(read_until_exit(&mut client).1, 0);
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn resize_is_seen_by_program_via_stty_size() {
    let home = TempRigHome::new("resize");
    let layout = home.layout();
    let script = "\
while IFS= read -r cmd; do
  if [ \"$cmd\" = quit ]; then exit 0; fi
  printf 'SIZE:%s\\n' \"$(stty size)\"
done";
    let config = shell("resize-test", script);
    let handle = spawn_holder_thread(layout.clone(), config);

    let mut client = connect_client(&layout, "resize-test", 103, 37);
    input(&mut client, b"check\n");
    read_until_contains(&mut client, "SIZE:37 103");

    assert!(write_client_frame(&mut client, &ClientFrame::Resize { cols: 71, rows: 19 }).is_ok());
    input(&mut client, b"check\n");
    read_until_contains(&mut client, "SIZE:19 71");

    input(&mut client, b"quit\n");
    let (_, exit) = read_until_exit(&mut client);
    assert_eq!(exit, 0);
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn program_survives_disconnect_and_second_client_triggers_same_size_repaint() {
    let home = TempRigHome::new("reattach");
    let layout = home.layout();
    // POSIX `wait` is immediately interrupted by trapped signals (unlike `read` in dash).
    let script = "\
read -r ready
trap 'printf \"WINCH:%s\\n\" \"$(stty size)\"' WINCH
stty isig intr '^C'
sleep 30 &
sleeper=$!
trap 'kill $sleeper; wait $sleeper; exit 0' INT TERM
printf 'BOOT\\n'
until wait $sleeper; do :; done";
    let config = shell("reattach", script);
    let handle = spawn_holder_thread(layout.clone(), config);

    // First client attaches at 90x30 and waits until `sh` has installed its WINCH trap.
    let mut c1 = connect_client(&layout, "reattach", 90, 30);
    // A detached holder discards output. Release the script only after attaching.
    input(&mut c1, b"\n");
    read_until_contains(&mut c1, "BOOT");
    drop(c1);

    // Second client attaches with the EXACT SAME size (90x30).
    // Holder must bounce 90x29 -> 90x30 so WINCH reaches the program with a size toggle.
    let mut c2 = connect_client(&layout, "reattach", 90, 30);
    let out2 = read_until_contains(&mut c2, "WINCH:30 90");
    assert!(
        out2.contains("WINCH:29 90") && out2.contains("WINCH:30 90"),
        "expected size toggle 29x90 -> 30x90 on same-size reattach, got: {out2:?}"
    );

    // Send Ctrl+C (0x03) to end the program cleanly.
    input(&mut c2, [0x03]);
    assert_eq!(read_until_exit(&mut c2).1, 0);
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn ratatui_crossterm_full_screen_program_repaints_on_same_size_reattach() {
    if std::env::var_os(RAT_HELPER_ENV).is_some() {
        run_ratatui_helper();
        return;
    }

    let home = TempRigHome::new("ratatui");
    let layout = home.layout();
    let exe = checked(std::env::current_exe());

    // Spawn ourselves as the held program running the real ratatui+crossterm loop.
    let mut cmd = home.command();
    cmd.args(["start", "tui", "--"])
        .arg(&exe)
        .args([
            "--exact",
            "ratatui_crossterm_full_screen_program_repaints_on_same_size_reattach",
            "--nocapture",
        ])
        .env(RAT_HELPER_ENV, "1");
    let status = cmd.status();
    assert!(
        status.as_ref().is_ok_and(|s| s.success()),
        "start failed: {status:?}"
    );

    // Client 1 attaches at 80x24 and waits for the initial ratatui frame.
    let mut c1 = connect_client(&layout, "tui", 80, 24);
    read_until_contains(&mut c1, "RATATUI_OK:80x24");
    drop(c1);

    // Client 2 attaches at the EXACT SAME size (80x24).
    // Ratatui's buffer diffing only emits the whole screen if autoresize observes
    // an intermediate size (80x23) and then returns to 80x24.
    let mut c2 = connect_client(&layout, "tui", 80, 24);
    read_until_contains(&mut c2, "RATATUI_OK:80x24");

    input(&mut c2, b"q");
    let (_, exit) = read_until_exit(&mut c2);
    assert_eq!(exit, 0);
}

fn run_ratatui_helper() {
    use crossterm::event::{self, Event, KeyCode};
    use crossterm::execute;
    use crossterm::terminal::{
        EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
    };
    use ratatui::Terminal;
    use ratatui::backend::CrosstermBackend;
    use ratatui::widgets::Paragraph;

    let _ = enable_raw_mode();
    let mut stdout = io::stdout();
    let _ = execute!(stdout, EnterAlternateScreen);
    let backend = CrosstermBackend::new(stdout);
    let Ok(mut terminal) = Terminal::new(backend) else {
        let _ = disable_raw_mode();
        return;
    };

    let draw_screen = |term: &mut Terminal<CrosstermBackend<io::Stdout>>| {
        let _ = term.draw(|frame| {
            let area = frame.area();
            let text = format!("RATATUI_OK:{}x{}", area.width, area.height);
            frame.render_widget(Paragraph::new(text), area);
        });
    };

    draw_screen(&mut terminal);
    loop {
        match event::read() {
            Ok(Event::Resize(_, _)) => {
                draw_screen(&mut terminal);
            }
            Ok(Event::Key(key)) if key.code == KeyCode::Char('q') => break,
            Ok(_) => {}
            Err(_) => break,
        }
    }

    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();
}

#[test]
fn two_clients_receive_output_and_last_resize_wins() {
    let home = TempRigHome::new("two");
    let layout = home.layout();
    let script = "\
while IFS= read -r line; do
  if [ \"$line\" = end ]; then exit 0; fi
  printf 'MSG:%s:%s\\n' \"$line\" \"$(stty size)\"
done";
    let config = shell("two", script);
    let handle = spawn_holder_thread(layout.clone(), config);

    let mut c1 = connect_client(&layout, "two", 80, 24);
    let mut c2 = connect_client(&layout, "two", 111, 33);

    input(&mut c1, b"ping\n");
    read_until_contains(&mut c1, "MSG:ping:33 111");
    read_until_contains(&mut c2, "MSG:ping:33 111");

    input(&mut c2, b"end\n");
    assert_eq!(read_until_exit(&mut c1).1, 0);
    assert_eq!(read_until_exit(&mut c2).1, 0);
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn slow_client_is_dropped_without_stalling_fast_client() {
    let home = TempRigHome::new("slow");
    let layout = home.layout();
    // Request a full MiB in bounded bursts. The fast reader acknowledges each
    // burst before the next, so descheduling it cannot make it a second slow client.
    let script = r#"
read -r _
stty -echo
printf READY
while read -r cmd && [ "$cmd" = go ]; do
    printf '%8192s:END' ''
done
printf DONE_BURST"#;
    let mut config = shell("slow", script);
    config.client_queue_limit = 16 * 1024;
    let handle = spawn_holder_thread(layout.clone(), config);

    let mut slow = connect_client(&layout, "slow", 80, 24);
    input(&mut slow, b"ready\n");
    read_until_contains(&mut slow, "READY");
    // The slow client is now attached and stops reading for the entire burst.
    let mut fast = connect_client(&layout, "slow", 80, 24);
    let burst = format!("{}:END", " ".repeat(8192));
    for _ in 0..128 {
        input(&mut fast, b"go\n");
        assert_eq!(read_until_contains(&mut fast, ":END"), burst);
    }

    // Observe eviction while the program is still waiting for input. Otherwise
    // the exit flush timeout could close an unbounded queue and mask the bug.
    let mut slow_bytes = 0;
    let termination = loop {
        match read_server_frame(&mut slow) {
            Ok(Some(ServerFrame::Output(bytes))) => slow_bytes += bytes.len(),
            other => break other,
        }
    };
    input(&mut fast, b"end\n");
    let (fast_out, fast_exit) = read_until_exit(&mut fast);
    assert!(
        fast_out.contains("DONE_BURST"),
        "fast client missed burst marker"
    );
    assert_eq!(fast_exit, 0);
    assert!(matches!(handle.join(), Ok(Ok(0))));

    // Eviction may interrupt a frame, but must close the slow client without Exit.
    assert!(
        matches!(termination, Ok(None))
            || matches!(&termination, Err(err) if err.kind() == io::ErrorKind::UnexpectedEof),
        "expected eviction before program exit, got {termination:?} after {slow_bytes} bytes"
    );
    assert!((1..128 * burst.len()).contains(&slow_bytes));
}

#[test]
fn exit_code_is_delivered_and_socket_is_removed() {
    let home = TempRigHome::new("exitcode");
    let layout = home.layout();
    let config = shell("exiter", "IFS= read -r _; printf 'FINAL\\n'; exit 42");
    let handle = spawn_holder_thread(layout.clone(), config);

    let sock = checked(layout.socket_path("exiter"));
    assert!(sock.exists());

    let mut client = connect_client(&layout, "exiter", 80, 24);
    input(&mut client, b"go\n");
    let (out, exit) = read_until_exit(&mut client);
    assert!(out.contains("FINAL"), "output was: {out:?}");
    assert_eq!(exit, 42);

    let joined = handle.join();
    assert!(matches!(joined, Ok(Ok(42))), "holder result: {joined:?}");
    assert!(!sock.exists(), "socket should be removed after exit");
}

#[test]
fn stale_socket_is_reclaimed_and_live_socket_is_refused() {
    let home = TempRigHome::new("stale");
    let layout = home.layout();
    assert!(layout.ensure_dirs().is_ok());
    let sock = checked(layout.socket_path("reclaim"));

    // Create a stale socket by binding and immediately dropping the listener.
    let stale_listener = UnixListener::bind(&sock);
    assert!(stale_listener.is_ok());
    drop(stale_listener);
    assert!(sock.exists());

    let config = shell("reclaim", "IFS= read -r _; exit 0");
    let handle = spawn_holder_thread(layout.clone(), config);

    // A second holder for the same live name must be refused.
    let second = run_holder(&layout, &shell("reclaim", "exit 0"), None);
    assert!(
        matches!(second, Err(HoldError::AlreadyHeld(ref n)) if n == "reclaim"),
        "expected AlreadyHeld, got {second:?}"
    );

    // Original holder is still live and responsive.
    let mut client = connect_client(&layout, "reclaim", 80, 24);
    input(&mut client, b"done\n");
    assert_eq!(read_until_exit(&mut client).1, 0);
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn first_frame_must_be_resize() {
    let home = TempRigHome::new("firstframe");
    let layout = home.layout();
    let config = shell("strict", "IFS= read -r line; printf 'GOT:%s\\n' \"$line\"");
    let handle = spawn_holder_thread(layout.clone(), config);

    let sock = checked(layout.socket_path("strict"));
    let mut bad = checked(UnixStream::connect(&sock));
    assert!(bad.set_read_timeout(Some(IO_TIMEOUT)).is_ok());
    input(&mut bad, b"bad\n");
    // Holder must close the misbehaving client without sending frames.
    assert!(matches!(read_server_frame(&mut bad), Ok(None)));

    // Control commands must not work over terminal sockets.
    let mut control = checked(UnixStream::connect(&sock));
    assert!(control.set_read_timeout(Some(IO_TIMEOUT)).is_ok());
    assert!(control.write_all(b"!").is_ok());
    assert!(matches!(read_server_frame(&mut control), Ok(None)));

    // Good client still gets clean input/output.
    let mut good = connect_client(&layout, "strict", 80, 24);
    input(&mut good, b"good\n");
    let (out, exit) = read_until_exit(&mut good);
    assert!(out.contains("GOT:good"), "output was: {out:?}");
    assert!(!out.contains("GOT:bad"), "bad input should not reach PTY");
    assert_eq!(exit, 0);
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn hold_directory_cannot_be_a_symlink() {
    let home = TempRigHome::new("symlink");
    let layout = home.layout();
    checked(std::os::unix::fs::symlink(home.path(), layout.hold_dir()));
    assert!(layout.ensure_dirs().is_err());
}

#[test]
fn an_overlong_socket_path_is_rejected_before_launch() {
    let home = TempRigHome::new("long");
    let layout = HoldLayout::new(home.path().join("a".repeat(128)));
    let result = run_holder(&layout, &shell("dev", "exit 0"), None);
    assert!(matches!(result, Err(HoldError::Io(_))));
    assert!(!checked(layout.lock_path("dev")).exists());
}

#[test]
fn permissions_and_term_and_cwd_match_contract() {
    let home = TempRigHome::new("perms");
    let workdir = home.path().join("workdir");
    assert!(fs::create_dir_all(&workdir).is_ok());
    let layout = home.layout();

    let status = home
        .command()
        .args(["start", "envcheck", "--cwd"])
        .arg(&workdir)
        .args([
            "--",
            "sh",
            "-c",
            "IFS= read -r _; printf 'TERM=%s PWD=%s\\n' \"$TERM\" \"$PWD\"",
        ])
        .env_remove("TERM")
        .status();
    assert!(status.is_ok_and(|s| s.success()));

    let mode = |path: &Path| checked(fs::metadata(path)).permissions().mode() & 0o777;
    assert_eq!(mode(&layout.hold_dir()), 0o700);
    assert_eq!(mode(&checked(layout.control_path("envcheck"))), 0o600);
    assert_eq!(mode(&checked(layout.socket_path("envcheck"))), 0o600);

    let mut client = connect_client(&layout, "envcheck", 80, 24);
    input(&mut client, b"go\n");
    let (out, exit) = read_until_exit(&mut client);
    assert_eq!(exit, 0);
    assert!(
        out.contains("TERM=xterm-256color"),
        "expected default TERM=xterm-256color, got: {out:?}"
    );
    let canonical_workdir = fs::canonicalize(&workdir).unwrap_or(workdir);
    let expected_pwd = format!("PWD={}", canonical_workdir.display());
    assert!(
        out.contains(&expected_pwd),
        "expected {expected_pwd:?} in {out:?}"
    );

    // When TERM is set in the holder's environment, the held program inherits it.
    let status2 = home
        .command()
        .args([
            "start",
            "termcheck",
            "--",
            "sh",
            "-c",
            "IFS= read -r _; printf 'TERM=%s\\n' \"$TERM\"",
        ])
        .env("TERM", "screen-256color")
        .status();
    assert!(status2.is_ok_and(|s| s.success()));
    let mut client2 = connect_client(&layout, "termcheck", 80, 24);
    input(&mut client2, b"go\n");
    let (out2, exit2) = read_until_exit(&mut client2);
    assert_eq!(exit2, 0);
    assert!(
        out2.contains("TERM=screen-256color"),
        "expected inherited TERM=screen-256color, got: {out2:?}"
    );
}

#[test]
fn a_full_input_queue_does_not_hide_a_detach() {
    let home = TempRigHome::new("pressure");
    let layout = home.layout();
    let config = shell(
        "full",
        "read -r _; stty raw -echo; printf READY; exec sleep 10",
    );
    let handle = spawn_holder_thread(layout.clone(), config);
    let mut client = connect_client(&layout, "full", 80, 24);
    input(&mut client, b"\n");
    read_until_contains(&mut client, "READY");
    input(&mut client, vec![b'p'; MAX_FRAME_LEN]);
    assert!(list_sessions(&layout).is_ok_and(|s| matches!(s.as_slice(), [info] if info.attached)));
    drop(client);
    let deadline = Instant::now() + Duration::from_secs(1);
    let detached = loop {
        if list_sessions(&layout).is_ok_and(|s| matches!(s.as_slice(), [info] if !info.attached)) {
            break true;
        }
        if Instant::now() >= deadline {
            break false;
        }
        thread::sleep(Duration::from_millis(5));
    };
    assert!(stop_session(&layout, "full", IO_TIMEOUT).is_ok());
    assert!(handle.join().is_ok());
    assert!(
        detached,
        "disconnected client still listed under PTY pressure"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn stop_escalates_after_the_session_leader_exits() {
    let home = TempRigHome::new("jobs");
    let layout = home.layout();
    let script = r#"read -r _; set -m; sh -c 'trap "" HUP; echo READY; sleep 1; touch escaped'; :"#;
    let mut config = shell("jobs", script).with_cwd(home.path());
    config.stop_grace = Duration::from_millis(150);
    let mut holder = Process(checked(start_detached(&layout, &config, Path::new(BIN))));
    let mut client = connect_client(&layout, "jobs", 80, 24);
    input(&mut client, b"\n");
    read_until_contains(&mut client, "READY");
    let result = stop_session(&layout, "jobs", Duration::from_millis(900));
    assert!(
        holder
            .wait(IO_TIMEOUT)
            .is_ok_and(|status| status.code() == Some(128 + libc::SIGHUP))
    );
    assert!(
        result.is_ok(),
        "launcher must preserve the configured grace: {result:?}"
    );
    thread::sleep(Duration::from_millis(1100));
    assert!(
        !home.path().join("escaped").exists(),
        "foreground job survived stop"
    );
}

#[test]
fn detached_delays_must_fit_the_launcher_wire_format() {
    let home = TempRigHome::new("delays");
    let layout = home.layout();
    let mut config = HolderConfig::new("delays", "true", Vec::new());
    for (stop, bounce) in [
        (Duration::MAX, Duration::ZERO),
        (Duration::ZERO, Duration::MAX),
    ] {
        config.stop_grace = stop;
        config.bounce_delay = bounce;
        let invalid =
            |error| matches!(error, HoldError::Io(e) if e.kind() == io::ErrorKind::InvalidInput);
        assert!(start_detached(&layout, &config, Path::new("missing-holder")).is_err_and(invalid));
        assert!(!layout.hold_dir().exists());
    }
}

#[test]
fn foreground_bounce_does_not_require_an_absolute_deadline() {
    let home = TempRigHome::new("bounce");
    let layout = home.layout();
    let mut config = shell("bounce", "read -r _");
    config.bounce_delay = Duration::MAX;
    let handle = spawn_holder_thread(layout.clone(), config);
    // The initial PTY is already 80x24, so this schedules a repaint bounce.
    let mut client = connect_client(&layout, "bounce", 80, 24);
    input(&mut client, b"\n");
    assert_eq!(read_until_exit(&mut client).1, 0);
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn holder_exit_does_not_unlink_a_rebound_socket() -> io::Result<()> {
    let home = TempRigHome::new("rebind");
    let layout = home.layout();
    let config = shell("rebind", "read -r _");
    let handle = spawn_holder_thread(layout.clone(), config);
    let mut client = connect_client(&layout, "rebind", 80, 24);
    let path = layout.socket_path("rebind").map_err(io::Error::other)?;
    fs::rename(&path, home.path().join("old.sock"))?;
    let _replacement = UnixListener::bind(&path)?;
    write_client_frame(&mut client, &ClientFrame::Input(vec![b'\n']))?;
    handle
        .join()
        .map_err(|_| io::Error::other("holder panicked"))?
        .map_err(io::Error::other)?;
    UnixStream::connect(path)?;
    Ok(())
}

#[test]
fn stop_timeout_leaves_the_owner_in_charge_of_cleanup() -> io::Result<()> {
    let home = TempRigHome::new("timeout");
    let layout = home.layout();
    layout.ensure_dirs().map_err(io::Error::other)?;
    let terminal = layout.socket_path("wedged").map_err(io::Error::other)?;
    let control = layout.control_path("wedged").map_err(io::Error::other)?;
    let lock = layout.lock_path("wedged").map_err(io::Error::other)?;
    let owner = fs::File::create(&lock)?;
    owner.lock()?;
    let service = UnixListener::bind(&terminal)?;
    let admin = UnixListener::bind(&control)?;
    let identity = |path: &Path| fs::symlink_metadata(path).map(|m| (m.dev(), m.ino()));
    let identities =
        || -> io::Result<_> { Ok([identity(&terminal)?, identity(&control)?, identity(&lock)?]) };
    let original = identities()?;
    let result = stop_session(&layout, "wedged", Duration::from_millis(30));
    if !matches!(result, Err(HoldError::Io(ref err)) if matches!(err.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock))
    {
        return Err(io::Error::other(format!(
            "expected timeout, got {result:?}"
        )));
    }
    let probes = [
        UnixStream::connect(&terminal)?,
        UnixStream::connect(&control)?,
    ];
    // Darwin rejects setsockopt after the listener closes its queued peers.
    for probe in &probes {
        probe.set_read_timeout(Some(IO_TIMEOUT))?;
    }
    drop((service, admin));
    // A parallel fork can keep a listener alive until exec. Its queued connection
    // closes only when the last listener copy is gone, leaving a stale socket.
    for mut probe in probes {
        match probe.read(&mut [0]) {
            Ok(0) => {}
            Err(err) if err.kind() == io::ErrorKind::ConnectionReset => {}
            Err(err) => return Err(err),
            Ok(_) => return Err(io::Error::other("unexpected data on listener probe")),
        }
    }
    let result = stop_session(&layout, "wedged", IO_TIMEOUT);
    if !matches!(&result, Err(HoldError::AlreadyHeld(name)) if name == "wedged")
        || identities()? != original
        || !matches!(
            fs::File::open(&lock)?.try_lock(),
            Err(fs::TryLockError::WouldBlock)
        )
    {
        return Err(io::Error::other(format!(
            "expected intact locked session, got {result:?}"
        )));
    }
    owner.unlock()?;
    stop_session(&layout, "wedged", IO_TIMEOUT).map_err(io::Error::other)?;
    if terminal.exists() || control.exists() || lock.exists() {
        return Err(io::Error::other("stale session was not reclaimed"));
    }
    Ok(())
}

#[test]
fn a_delayed_stop_uses_the_contact_it_confirmed() {
    let home = TempRigHome::new("late");
    let layout = home.layout();
    assert!(matches!(Held::contact(&layout, "late"), Ok(None)));
    let config = shell("late", r#"trap '' HUP; read -r _; echo READY; read -r _"#);
    let mut first = Process(checked(start_detached(&layout, &config, Path::new(BIN))));
    let mut client = connect_client(&layout, "late", 80, 24);
    input(&mut client, b"\n");
    read_until_contains(&mut client, "READY");
    let asked = checked(checked(Held::contact(&layout, "late")).ok_or("holder missing"));
    assert!(!asked.stopping);
    let other = layout.clone();
    let stop = thread::spawn(move || stop_session(&other, "late", IO_TIMEOUT));
    checked(until(IO_TIMEOUT, || {
        Ok(checked(Held::contact(&layout, "late")).filter(|it| it.stopping))
    }));
    assert!(matches!(stop.join(), Ok(Ok(()))));
    assert!(first.wait(IO_TIMEOUT).is_ok());
    let mut second = Process(checked(start_detached(&layout, &config, Path::new(BIN))));
    assert!(asked.stop(IO_TIMEOUT).is_err());
    let mut client = connect_client(&layout, "late", 80, 24);
    input(&mut client, b"\n");
    read_until_contains(&mut client, "READY");
    input(&mut client, b"\n");
    assert!(second.wait(IO_TIMEOUT).is_ok_and(|status| status.success()));
}

#[test]
fn stop_cannot_remove_a_replacement_while_the_old_holder_is_unreaped() {
    let home = TempRigHome::new("reuse");
    let layout = home.layout();
    let lock = checked(layout.lock_path("reuse"));
    let sock = checked(layout.socket_path("reuse"));
    let config = shell("reuse", "read -r _; echo READY; read -r _");
    let mut first = Process(checked(start_detached(&layout, &config, Path::new(BIN))));
    let deadline = Instant::now() + IO_TIMEOUT;
    let mut client = connect_client(&layout, "reuse", 80, 24);
    input(&mut client, b"\n");
    read_until_contains(&mut client, "READY");
    let old_layout = layout.clone();
    let stop = thread::spawn(move || stop_session(&old_layout, "reuse", Duration::from_secs(2)));
    while lock.exists() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    let config = shell("reuse", "read -r _");
    let second = spawn_holder_thread(layout.clone(), config);
    let mut replacement = connect_client(&layout, "reuse", 80, 24);
    let result = stop.join();
    let still_serving = sock.exists();
    assert!(first.wait(IO_TIMEOUT).is_ok());
    input(&mut replacement, b"\n");
    assert!(matches!(second.join(), Ok(Ok(0))));
    assert!(matches!(result, Ok(Ok(()))), "stop: {result:?}");
    assert!(still_serving, "stop unlinked the replacement's socket");
}

#[test]
fn cli_start_survives_sighup_list_reports_state_and_stop_cleans_up() {
    let home = TempRigHome::new("cli");
    let layout = home.layout();

    // Start a program that ignores SIGHUP so `stop` must escalate to SIGKILL after grace.
    let start = home
        .command()
        .args([
            "start",
            "demo",
            "--",
            "sh",
            "-c",
            "trap '' HUP; while IFS= read -r line; do printf 'OK:%s\\n' \"$line\"; done",
        ])
        .output();
    assert!(
        start.as_ref().is_ok_and(|o| o.status.success()),
        "start failed: {start:?}"
    );

    // Duplicate `start` on a live session must fail.
    let dup = home.command().args(["start", "demo", "--", "sh"]).output();
    assert!(dup.as_ref().is_ok_and(|o| !o.status.success()));

    // `list` reports name, holder pid, and detached.
    let sessions = checked(list_sessions(&layout));
    assert_eq!(sessions.len(), 1);
    let Some(info) = sessions.first() else {
        return;
    };
    assert_eq!(info.name, "demo");
    assert!(info.pid > 0);
    assert!(!info.attached);

    // Send SIGHUP directly to the holder: it must survive.
    if let Ok(raw_pid) = i32::try_from(info.pid) {
        // SAFETY: sending SIGHUP to our own test-spawned holder process.
        unsafe {
            libc::kill(raw_pid, libc::SIGHUP);
        }
    }

    // Attach a client and prove the holder & program survived SIGHUP.
    let mut client = connect_client(&layout, "demo", 80, 24);
    input(&mut client, b"hi\n");
    read_until_contains(&mut client, "OK:hi");

    // `rig-hold list` CLI must now show `attached`.
    let list_cli = checked(home.command().arg("list").output());
    assert!(list_cli.status.success());
    let stdout = String::from_utf8_lossy(&list_cli.stdout);
    assert!(
        stdout.contains(&format!("demo\t{}\tattached", info.pid)),
        "unexpected list output: {stdout:?}"
    );

    // `stop` must terminate the SIGHUP-ignoring program (via SIGKILL after grace)
    // and remove the socket.
    let stop_res = stop_session(&layout, "demo", Duration::from_secs(6));
    assert!(stop_res.is_ok(), "stop failed: {stop_res:?}");

    let (_, exit_code) = read_until_exit(&mut client);
    assert_eq!(exit_code, 128 + libc::SIGKILL);

    let sock = layout.socket_path("demo");
    assert!(sock.is_ok_and(|p| !p.exists()));
    assert!(list_sessions(&layout).is_ok_and(|s| s.is_empty()));
}

#[test]
fn cli_attach_flushes_a_backpressured_paste_before_detaching() {
    let home = TempRigHome::new("prefix");
    let layout = home.layout();
    assert!(layout.ensure_dirs().is_ok());
    let path = checked(layout.socket_path("prefix"));
    let listener = checked(UnixListener::bind(path));
    let mut attach = Process(checked(
        home.command()
            .args(["attach", "prefix"])
            .stdin(Stdio::piped())
            .spawn(),
    ));
    let mut stdin = checked(attach.0.stdin.take().ok_or("missing stdin pipe"));
    let mut stream = checked(attach.accept(listener, IO_TIMEOUT));
    let paste_len = 4 * MAX_FRAME_LEN;
    let writer = thread::spawn(move || {
        stdin.write_all(&vec![b'p'; paste_len])?;
        stdin.write_all(&[0x1c, 0x1c])
    });
    thread::sleep(Duration::from_millis(250));
    let mut wire = Vec::new();
    // Don't sleep after a successful read: a small Darwin socket buffer can
    // require thousands of reads to drain this paste.
    let deadline = Instant::now() + IO_TIMEOUT;
    loop {
        assert!(
            Instant::now() < deadline,
            "paste stalled at {} wire bytes",
            wire.len()
        );
        let before = wire.len();
        if checked(drain(&mut stream, &mut wire)) {
            break;
        }
        if wire.len() == before {
            thread::sleep(Duration::from_micros(100));
        }
        assert!(
            wire.len() <= 6 * paste_len + 5,
            "more than one frame per input byte"
        );
    }
    assert!(attach.wait(IO_TIMEOUT).is_ok_and(|status| status.success()));
    assert!(matches!(writer.join(), Ok(Ok(()))));
    let mut decoder = FrameDecoder::new();
    decoder.push(&wire);
    assert!(matches!(
        decoder.next_client_frame(),
        Ok(Some(ClientFrame::Resize { .. }))
    ));
    let mut received = 0;
    while let Ok(Some(ClientFrame::Input(bytes))) = decoder.next_client_frame() {
        received += bytes.len();
        assert!(bytes.iter().all(|&byte| byte == b'p'));
    }
    assert_eq!(received, paste_len);
    assert!(!decoder.has_buffered_bytes());
}

#[test]
fn cli_attach_detaches_on_double_ctrl_backslash_leaving_program_running() {
    let home = TempRigHome::new("attach");
    let layout = home.layout();

    let start = home.command()
        .args([
            "start",
            "att",
            "--",
            "sh",
            "-c",
            "while IFS= read -r line; do if [ \"$line\" = quit ]; then exit 0; fi; printf 'R:%s\\n' \"$line\"; done",
        ])
        .status();
    assert!(start.is_ok_and(|s| s.success()));

    let mut child = Process(checked(
        home.command()
            .args(["attach", "att"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn(),
    ));
    let mut stdin = checked(child.0.stdin.take().ok_or("missing stdin pipe"));
    let mut stdout = checked(child.0.stdout.take().ok_or("missing stdout pipe"));

    // Send input, wait for echoed reply, then send double Ctrl+\ (0x1c, 0x1c).
    assert!(stdin.write_all(b"ping\n").is_ok());
    assert!(stdin.flush().is_ok());

    let mut seen = Vec::new();
    checked(until(IO_TIMEOUT, || {
        let eof = drain(&mut stdout, &mut seen)?;
        if seen.len() > 64 * 1024 {
            return Err(io::Error::other("excessive output waiting for ping"));
        }
        Ok((eof || seen.windows(6).any(|w| w == b"R:ping")).then_some(()))
    }));
    let text = String::from_utf8_lossy(&seen);
    assert!(text.contains("R:ping"), "attach stdout was: {text:?}");

    assert!(stdin.write_all(&[0x1c, 0x1c]).is_ok());
    assert!(stdin.flush().is_ok());
    drop(stdin);

    let status = child.wait(IO_TIMEOUT);
    assert!(
        status.as_ref().is_ok_and(|s| s.success()),
        "attach exit: {status:?}"
    );

    // Held program must still be running after detach!
    let mut c2 = connect_client(&layout, "att", 80, 24);
    input(&mut c2, b"still-here\n");
    read_until_contains(&mut c2, "R:still-here");

    input(&mut c2, b"quit\n");
    assert_eq!(read_until_exit(&mut c2).1, 0);
}

fn reject_reply(tag: &str, script: &str) -> io::Result<()> {
    use rustix::process::{Pid, WaitOptions, waitpid};
    let home = TempRigHome::new(tag);
    let executable = home.path().join("holder");
    fs::write(
        &executable,
        format!("#!/bin/sh\necho $$ > \"$RIG_HOME/pid\"\n{script}\n"),
    )?;
    fs::set_permissions(&executable, fs::Permissions::from_mode(0o700))?;
    let config = HolderConfig::new("p", "unused", Vec::new());
    let started = start_detached(&home.layout(), &config, &executable);
    if let Ok(mut child) = started {
        child.wait()?;
        return Err(io::Error::other("accepted malformed readiness reply"));
    }
    let pid = fs::read_to_string(home.path().join("pid"))?;
    let pid = Pid::from_raw(pid.trim().parse().map_err(io::Error::other)?)
        .ok_or_else(|| io::Error::other("missing fixture PID"))?;
    // On regression this also reaps the fixture, which exits immediately.
    match waitpid(Some(pid), WaitOptions::empty()) {
        Err(rustix::io::Errno::CHILD) => Ok(()),
        Err(e) => Err(e.into()),
        Ok(_) => Err(io::Error::other("launcher left the holder unreaped")),
    }
}

#[test]
fn unterminated_ok_is_not_ready() -> io::Result<()> {
    reject_reply("eof", "printf OK")
}

#[test]
fn invalid_utf8_reply_still_reaps_the_holder() -> io::Result<()> {
    reject_reply("utf", r"printf '\377\n'")
}

#[test]
fn an_acknowledgement_is_not_a_launch_confirmation() -> io::Result<()> {
    reject_reply(
        "unconfirmed",
        r"printf 'OK\n'; dd bs=1 count=1 >/dev/null 2>&1",
    )
}

#[test]
fn launcher_eof_after_ready_cancels_the_pty_and_releases_the_name() -> io::Result<()> {
    use rustix::process::{Pid, test_kill_process};
    let home = TempRigHome::new("ack");
    let path = home.path();
    let layout = home.layout();
    // Closing the terminal alone must not suffice. The finite fallback also
    // distinguishes cancellation from simply waiting for natural exit.
    let script = "trap '' HUP TERM; echo $$ > pid; sleep 4; : > survived";
    let mut holder = Process(
        home.command()
            .args(["--notify-ready-v2", "262144", "2000000000", "50000000"])
            .args(["run", "p", "--", "sh", "-c", script])
            .current_dir(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?,
    );
    let mut stdout = holder
        .0
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("missing readiness pipe"))?;
    let mut reply = Vec::new();
    until(IO_TIMEOUT, || {
        let eof = drain(&mut stdout, &mut reply)?;
        Ok((eof || reply.contains(&b'\n')).then_some(()))
    })?;
    if reply != b"OK\n" {
        return Err(io::Error::other(format!("unexpected readiness: {reply:?}")));
    }
    let pid = until(IO_TIMEOUT, || match fs::read_to_string(path.join("pid")) {
        Ok(text) if text.ends_with('\n') => Ok(Pid::from_raw(
            text.trim().parse().map_err(io::Error::other)?,
        )),
        Ok(_) => Ok(None),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    })?;
    test_kill_process(pid)?;
    // No ACK: the launcher's write end disappears after OK was delivered.
    drop(holder.0.stdin.take());
    let status = holder.wait(IO_TIMEOUT)?;
    if status.success() {
        return Err(io::Error::other("holder committed without ACK"));
    }
    if path.join("survived").try_exists()? || test_kill_process(pid) != Err(rustix::io::Errno::SRCH)
    {
        return Err(io::Error::other("PTY child survived launcher cancellation"));
    }
    for entry in [
        layout.socket_path("p"),
        layout.control_path("p"),
        layout.lock_path("p"),
    ] {
        let entry = entry.map_err(io::Error::other)?;
        if entry.try_exists()? {
            return Err(io::Error::other(format!(
                "left behind: {}",
                entry.display()
            )));
        }
    }
    Ok(())
}
