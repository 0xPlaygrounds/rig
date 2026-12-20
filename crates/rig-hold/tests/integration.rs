//! End-to-end integration tests for `rig-hold` library and binary.
//!
//! Runs real programs inside PTYs, including a real `ratatui` + `crossterm`
//! full-screen program to verify same-size reattach repaints.

#![cfg(unix)]

use std::ffi::OsString;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use rig_hold::{
    ClientFrame, HoldError, HoldLayout, HolderConfig, RIG_HOME_ENV, ServerFrame, list_sessions,
    read_server_frame, run_holder, stop_session, write_client_frame,
};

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
        let _ = fs::remove_dir_all(&dir);
        assert!(fs::create_dir_all(&dir).is_ok());
        Self { dir }
    }

    fn layout(&self) -> HoldLayout {
        HoldLayout::new(&self.dir)
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempRigHome {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn connect_client(layout: &HoldLayout, name: &str, cols: u16, rows: u16) -> UnixStream {
    let sock = layout.socket_path(name);
    assert!(sock.is_ok(), "socket_path failed: {sock:?}");
    let Ok(sock) = sock else {
        std::process::abort();
    };
    let stream = UnixStream::connect(&sock);
    assert!(
        stream.is_ok(),
        "connect to {} failed: {stream:?}",
        sock.display()
    );
    let Ok(mut stream) = stream else {
        std::process::abort();
    };
    assert!(stream.set_read_timeout(Some(IO_TIMEOUT)).is_ok());
    assert!(stream.set_write_timeout(Some(IO_TIMEOUT)).is_ok());
    assert!(write_client_frame(&mut stream, &ClientFrame::Resize { cols, rows }).is_ok());
    stream
}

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
            Ok(Some(ServerFrame::Exit(code))) => {
                assert!(
                    collected.contains(needle),
                    "program exited with {code} before emitting {needle:?}; output so far: {collected:?}"
                );
                return collected;
            }
            Ok(None) => {
                assert!(
                    collected.contains(needle),
                    "EOF before emitting {needle:?}; output so far: {collected:?}"
                );
                return collected;
            }
            Err(err) => {
                assert!(
                    collected.contains(needle),
                    "read error waiting for {needle:?}: {err}; output so far: {collected:?}"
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

fn read_until_exit(stream: &mut UnixStream) -> (String, Option<i32>) {
    let mut collected = String::new();
    let deadline = Instant::now() + IO_TIMEOUT;
    while Instant::now() < deadline {
        let frame = read_server_frame(stream);
        assert!(frame.is_ok(), "read error waiting for exit: {frame:?}");
        match frame {
            Ok(Some(ServerFrame::Output(bytes))) => {
                collected.push_str(&String::from_utf8_lossy(&bytes));
            }
            Ok(Some(ServerFrame::Exit(code))) => {
                // Verify clean EOF after Exit frame.
                let next = read_server_frame(stream);
                assert!(
                    matches!(next, Ok(None)),
                    "expected EOF after Exit({code}), got {next:?}"
                );
                return (collected, Some(code));
            }
            Ok(None) | Err(_) => return (collected, None),
        }
    }
    (collected, None)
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

fn rig_hold_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_rig-hold"))
}

#[test]
fn output_and_input_reach_client_and_program() {
    let home = TempRigHome::new("io");
    let layout = home.layout();
    let config = HolderConfig::new(
        "io-test",
        "sh",
        vec![
            OsString::from("-c"),
            OsString::from("printf 'READY\\n'; IFS= read -r line; printf 'ECHO:%s\\n' \"$line\""),
        ],
    );
    let handle = spawn_holder_thread(layout.clone(), config);

    let mut client = connect_client(&layout, "io-test", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(b"hello-pty\n".to_vec())).is_ok());
    let (out, exit) = read_until_exit(&mut client);
    assert!(out.contains("ECHO:hello-pty"), "output was: {out:?}");
    assert_eq!(exit, Some(0));

    let joined = handle.join();
    assert!(matches!(joined, Ok(Ok(0))), "holder result: {joined:?}");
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
    let config = HolderConfig::new(
        "resize-test",
        "sh",
        vec![OsString::from("-c"), OsString::from(script)],
    );
    let handle = spawn_holder_thread(layout.clone(), config);

    let mut client = connect_client(&layout, "resize-test", 103, 37);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(b"check\n".to_vec())).is_ok());
    let out1 = read_until_contains(&mut client, "SIZE:37 103");
    assert!(out1.contains("SIZE:37 103"));

    assert!(write_client_frame(&mut client, &ClientFrame::Resize { cols: 71, rows: 19 }).is_ok());
    assert!(write_client_frame(&mut client, &ClientFrame::Input(b"check\n".to_vec())).is_ok());
    let out2 = read_until_contains(&mut client, "SIZE:19 71");
    assert!(out2.contains("SIZE:19 71"));

    assert!(write_client_frame(&mut client, &ClientFrame::Input(b"quit\n".to_vec())).is_ok());
    let (_, exit) = read_until_exit(&mut client);
    assert_eq!(exit, Some(0));
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn program_survives_disconnect_and_second_client_triggers_same_size_repaint() {
    let home = TempRigHome::new("reattach");
    let layout = home.layout();
    // POSIX `wait` is immediately interrupted by trapped signals (unlike `read` in dash).
    let script = "\
trap 'printf \"WINCH:%s\\n\" \"$(stty size)\"' WINCH
trap 'exit 0' TERM
printf 'BOOT\\n'
while true; do
  sleep 30 &
  wait $!
done";
    let config = HolderConfig::new(
        "reattach",
        "sh",
        vec![OsString::from("-c"), OsString::from(script)],
    );
    let handle = spawn_holder_thread(layout.clone(), config);

    // First client attaches at 90x30 and waits until `sh` has installed its WINCH trap.
    let mut c1 = connect_client(&layout, "reattach", 90, 30);
    let boot = read_until_contains(&mut c1, "BOOT");
    assert!(boot.contains("BOOT"));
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
    assert!(write_client_frame(&mut c2, &ClientFrame::Input(vec![0x03])).is_ok());
    let (_, exit) = read_until_exit(&mut c2);
    assert!(exit.is_some());
    assert!(handle.join().is_ok());
}

#[test]
fn ratatui_crossterm_full_screen_program_repaints_on_same_size_reattach() {
    if std::env::var_os(RAT_HELPER_ENV).is_some() {
        run_ratatui_helper();
        return;
    }

    let home = TempRigHome::new("ratatui");
    let layout = home.layout();
    let exe = std::env::current_exe();
    assert!(exe.is_ok());
    let Ok(exe) = exe else {
        return;
    };

    // Spawn ourselves as the held program running the real ratatui+crossterm loop.
    let mut cmd = Command::new(rig_hold_bin());
    cmd.args(["start", "tui", "--"])
        .arg(&exe)
        .args([
            "--exact",
            "ratatui_crossterm_full_screen_program_repaints_on_same_size_reattach",
            "--nocapture",
        ])
        .env(RIG_HOME_ENV, home.path())
        .env(RAT_HELPER_ENV, "1");
    let status = cmd.status();
    assert!(
        status.as_ref().is_ok_and(|s| s.success()),
        "start failed: {status:?}"
    );

    // Client 1 attaches at 80x24 and waits for the initial ratatui frame.
    let mut c1 = connect_client(&layout, "tui", 80, 24);
    let first_frame = read_until_contains(&mut c1, "RATATUI_OK:80x24");
    assert!(first_frame.contains("RATATUI_OK:80x24"));
    drop(c1);

    // Client 2 attaches at the EXACT SAME size (80x24).
    // Ratatui's buffer diffing only emits the whole screen if autoresize observes
    // an intermediate size (80x23) and then returns to 80x24.
    let mut c2 = connect_client(&layout, "tui", 80, 24);
    let repaint = read_until_contains(&mut c2, "RATATUI_OK:80x24");
    assert!(
        repaint.contains("RATATUI_OK:80x24"),
        "ratatui did not repaint on same-size reattach: {repaint:?}"
    );

    assert!(write_client_frame(&mut c2, &ClientFrame::Input(b"q".to_vec())).is_ok());
    let (_, exit) = read_until_exit(&mut c2);
    assert_eq!(exit, Some(0));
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
    let config = HolderConfig::new(
        "two",
        "sh",
        vec![OsString::from("-c"), OsString::from(script)],
    );
    let handle = spawn_holder_thread(layout.clone(), config);

    let mut c1 = connect_client(&layout, "two", 80, 24);
    let mut c2 = connect_client(&layout, "two", 111, 33);

    assert!(write_client_frame(&mut c1, &ClientFrame::Input(b"ping\n".to_vec())).is_ok());
    let out1 = read_until_contains(&mut c1, "MSG:ping:33 111");
    let out2 = read_until_contains(&mut c2, "MSG:ping:33 111");
    assert!(out1.contains("MSG:ping:33 111"));
    assert!(out2.contains("MSG:ping:33 111"));

    assert!(write_client_frame(&mut c2, &ClientFrame::Input(b"end\n".to_vec())).is_ok());
    assert_eq!(read_until_exit(&mut c1).1, Some(0));
    assert_eq!(read_until_exit(&mut c2).1, Some(0));
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn slow_client_is_dropped_without_stalling_fast_client() {
    let home = TempRigHome::new("slow");
    let layout = home.layout();
    // Produce ~1 MiB of output after `go\n` so an unread client overflows both
    // the kernel Unix socket buffer and the holder's per-client queue.
    let script = "\
IFS= read -r go
dd if=/dev/zero bs=4096 count=256 2>/dev/null | tr '\\0' 'A'
printf '\\nDONE_BURST\\n'";
    let mut config = HolderConfig::new(
        "slow",
        "sh",
        vec![OsString::from("-c"), OsString::from(script)],
    );
    config.client_queue_limit = 16 * 1024;
    let handle = spawn_holder_thread(layout.clone(), config);

    // Slow client connects, sends resize, and never reads.
    let mut slow = connect_client(&layout, "slow", 80, 24);
    // Fast client connects, triggers the burst, and drains output continuously.
    let mut fast = connect_client(&layout, "slow", 80, 24);
    assert!(write_client_frame(&mut fast, &ClientFrame::Input(b"go\n".to_vec())).is_ok());

    let (fast_out, fast_exit) = read_until_exit(&mut fast);
    assert!(
        fast_out.contains("DONE_BURST"),
        "fast client missed burst marker"
    );
    assert_eq!(fast_exit, Some(0));
    assert!(matches!(handle.join(), Ok(Ok(0))));

    // Drain whatever the kernel buffered for `slow`; it must hit EOF without Exit(0)
    // because the holder evicted it on queue overflow (or closed it early).
    let mut saw_exit = false;
    let mut slow_bytes = 0usize;
    while let Ok(Some(frame)) = read_server_frame(&mut slow) {
        match frame {
            ServerFrame::Output(b) => slow_bytes += b.len(),
            ServerFrame::Exit(_) => {
                saw_exit = true;
                break;
            }
        }
    }
    assert!(
        !saw_exit,
        "slow client should have been dropped before Exit frame (read {slow_bytes} bytes)"
    );
}

#[test]
fn exit_code_is_delivered_and_socket_is_removed() {
    let home = TempRigHome::new("exitcode");
    let layout = home.layout();
    let config = HolderConfig::new(
        "exiter",
        "sh",
        vec![
            OsString::from("-c"),
            OsString::from("IFS= read -r _; printf 'FINAL\\n'; exit 42"),
        ],
    );
    let handle = spawn_holder_thread(layout.clone(), config);

    let sock = layout.socket_path("exiter");
    assert!(sock.is_ok());
    let Ok(sock) = sock else {
        return;
    };
    assert!(sock.exists());

    let mut client = connect_client(&layout, "exiter", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(b"go\n".to_vec())).is_ok());
    let (out, exit) = read_until_exit(&mut client);
    assert!(out.contains("FINAL"), "output was: {out:?}");
    assert_eq!(exit, Some(42));

    let joined = handle.join();
    assert!(matches!(joined, Ok(Ok(42))), "holder result: {joined:?}");
    assert!(!sock.exists(), "socket should be removed after exit");
}

#[test]
fn stale_socket_is_reclaimed_and_live_socket_is_refused() {
    let home = TempRigHome::new("stale");
    let layout = home.layout();
    assert!(layout.ensure_dirs().is_ok());
    let sock = layout.socket_path("reclaim");
    assert!(sock.is_ok());
    let Ok(sock) = sock else {
        return;
    };

    // Create a stale socket by binding and immediately dropping the listener.
    let stale_listener = UnixListener::bind(&sock);
    assert!(stale_listener.is_ok());
    drop(stale_listener);
    assert!(sock.exists());

    let config = HolderConfig::new(
        "reclaim",
        "sh",
        vec![
            OsString::from("-c"),
            OsString::from("IFS= read -r _; exit 0"),
        ],
    );
    let handle = spawn_holder_thread(layout.clone(), config.clone());

    // A second holder for the same live name must be refused.
    let second = run_holder(&layout, &config, None);
    assert!(
        matches!(second, Err(HoldError::AlreadyHeld(ref n)) if n == "reclaim"),
        "expected AlreadyHeld, got {second:?}"
    );

    // Original holder is still live and responsive.
    let mut client = connect_client(&layout, "reclaim", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(b"done\n".to_vec())).is_ok());
    assert_eq!(read_until_exit(&mut client).1, Some(0));
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn first_frame_must_be_resize() {
    let home = TempRigHome::new("firstframe");
    let layout = home.layout();
    let config = HolderConfig::new(
        "strict",
        "sh",
        vec![
            OsString::from("-c"),
            OsString::from("IFS= read -r line; printf 'GOT:%s\\n' \"$line\""),
        ],
    );
    let handle = spawn_holder_thread(layout.clone(), config);

    let sock = layout.socket_path("strict");
    assert!(sock.is_ok());
    let Ok(sock) = sock else {
        return;
    };
    let bad = UnixStream::connect(&sock);
    assert!(bad.is_ok());
    let Ok(mut bad) = bad else {
        return;
    };
    assert!(bad.set_read_timeout(Some(IO_TIMEOUT)).is_ok());
    assert!(write_client_frame(&mut bad, &ClientFrame::Input(b"bad\n".to_vec())).is_ok());
    // Holder must close the misbehaving client without sending frames.
    assert!(matches!(read_server_frame(&mut bad), Ok(None)));

    // Good client still gets clean input/output.
    let mut good = connect_client(&layout, "strict", 80, 24);
    assert!(write_client_frame(&mut good, &ClientFrame::Input(b"good\n".to_vec())).is_ok());
    let (out, exit) = read_until_exit(&mut good);
    assert!(out.contains("GOT:good"), "output was: {out:?}");
    assert!(!out.contains("GOT:bad"), "bad input should not reach PTY");
    assert_eq!(exit, Some(0));
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn permissions_and_term_and_cwd_match_contract() {
    let home = TempRigHome::new("perms");
    let workdir = home.path().join("workdir");
    assert!(fs::create_dir_all(&workdir).is_ok());
    let layout = home.layout();

    let status = Command::new(rig_hold_bin())
        .args(["start", "envcheck", "--cwd"])
        .arg(&workdir)
        .args([
            "--",
            "sh",
            "-c",
            "IFS= read -r _; printf 'TERM=%s PWD=%s\\n' \"$TERM\" \"$PWD\"",
        ])
        .env(RIG_HOME_ENV, home.path())
        .env_remove("TERM")
        .status();
    assert!(status.is_ok_and(|s| s.success()));

    let link_mode = fs::metadata(layout.link_dir())
        .map(|m| m.permissions().mode() & 0o777)
        .ok();
    let services_mode = fs::metadata(layout.services_dir())
        .map(|m| m.permissions().mode() & 0o777)
        .ok();
    let sock_path = layout.socket_path("envcheck");
    assert!(sock_path.is_ok());
    let Ok(sock_path) = sock_path else {
        return;
    };
    let sock_mode = fs::metadata(&sock_path)
        .map(|m| m.permissions().mode() & 0o777)
        .ok();

    assert_eq!(link_mode, Some(0o700));
    assert_eq!(services_mode, Some(0o700));
    assert_eq!(sock_mode, Some(0o600));

    let mut client = connect_client(&layout, "envcheck", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(b"go\n".to_vec())).is_ok());
    let (out, exit) = read_until_exit(&mut client);
    assert_eq!(exit, Some(0));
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
    let status2 = Command::new(rig_hold_bin())
        .args([
            "start",
            "termcheck",
            "--",
            "sh",
            "-c",
            "IFS= read -r _; printf 'TERM=%s\\n' \"$TERM\"",
        ])
        .env(RIG_HOME_ENV, home.path())
        .env("TERM", "screen-256color")
        .status();
    assert!(status2.is_ok_and(|s| s.success()));
    let mut client2 = connect_client(&layout, "termcheck", 80, 24);
    assert!(write_client_frame(&mut client2, &ClientFrame::Input(b"go\n".to_vec())).is_ok());
    let (out2, exit2) = read_until_exit(&mut client2);
    assert_eq!(exit2, Some(0));
    assert!(
        out2.contains("TERM=screen-256color"),
        "expected inherited TERM=screen-256color, got: {out2:?}"
    );
}

#[test]
fn cli_start_survives_sighup_list_reports_state_and_stop_cleans_up() {
    let home = TempRigHome::new("cli");
    let layout = home.layout();

    // Start a program that ignores SIGHUP so `stop` must escalate to SIGKILL after grace.
    let start = Command::new(rig_hold_bin())
        .args([
            "start",
            "demo",
            "--",
            "sh",
            "-c",
            "trap '' HUP; while IFS= read -r line; do printf 'OK:%s\\n' \"$line\"; done",
        ])
        .env(RIG_HOME_ENV, home.path())
        .output();
    assert!(
        start.as_ref().is_ok_and(|o| o.status.success()),
        "start failed: {start:?}"
    );

    // Duplicate `start` on a live session must fail.
    let dup = Command::new(rig_hold_bin())
        .args(["start", "demo", "--", "sh"])
        .env(RIG_HOME_ENV, home.path())
        .output();
    assert!(dup.as_ref().is_ok_and(|o| !o.status.success()));

    // `list` reports name, holder pid, and detached.
    let list_detached = list_sessions(&layout);
    assert!(list_detached.is_ok());
    let Ok(sessions) = list_detached else {
        return;
    };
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
    assert!(write_client_frame(&mut client, &ClientFrame::Input(b"hi\n".to_vec())).is_ok());
    let _ = read_until_contains(&mut client, "OK:hi");

    // `rig-hold list` CLI must now show `attached`.
    let list_cli = Command::new(rig_hold_bin())
        .args(["list"])
        .env(RIG_HOME_ENV, home.path())
        .output();
    assert!(list_cli.as_ref().is_ok_and(|o| o.status.success()));
    let stdout = list_cli
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    assert!(
        stdout.contains(&format!("demo\t{}\tattached", info.pid)),
        "unexpected list output: {stdout:?}"
    );

    // `stop` must terminate the SIGHUP-ignoring program (via SIGKILL after grace)
    // and remove the socket.
    let stop_res = stop_session(&layout, "demo", Duration::from_secs(6));
    assert!(stop_res.is_ok(), "stop failed: {stop_res:?}");

    let (_, exit_code) = read_until_exit(&mut client);
    assert_eq!(exit_code, Some(128 + libc::SIGKILL));

    let sock = layout.socket_path("demo");
    assert!(sock.is_ok_and(|p| !p.exists()));
    assert!(list_sessions(&layout).is_ok_and(|s| s.is_empty()));
}

#[test]
fn cli_attach_detaches_on_double_ctrl_backslash_leaving_program_running() {
    let home = TempRigHome::new("attach");
    let layout = home.layout();

    let start = Command::new(rig_hold_bin())
        .args([
            "start",
            "att",
            "--",
            "sh",
            "-c",
            "while IFS= read -r line; do if [ \"$line\" = quit ]; then exit 0; fi; printf 'R:%s\\n' \"$line\"; done",
        ])
        .env(RIG_HOME_ENV, home.path())
        .status();
    assert!(start.is_ok_and(|s| s.success()));

    let spawned = Command::new(rig_hold_bin())
        .args(["attach", "att"])
        .env(RIG_HOME_ENV, home.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    assert!(spawned.is_ok(), "spawn attach failed: {spawned:?}");
    let Ok(mut child) = spawned else {
        return;
    };

    let stdin_opt = child.stdin.take();
    assert!(stdin_opt.is_some(), "missing stdin pipe");
    let Some(mut stdin) = stdin_opt else {
        return;
    };
    let stdout_opt = child.stdout.take();
    assert!(stdout_opt.is_some(), "missing stdout pipe");
    let Some(mut stdout) = stdout_opt else {
        return;
    };

    // Send input, wait for echoed reply, then send double Ctrl+\ (0x1c, 0x1c).
    assert!(stdin.write_all(b"ping\n").is_ok());
    assert!(stdin.flush().is_ok());

    let mut seen = String::new();
    let mut buf = [0u8; 256];
    let deadline = Instant::now() + IO_TIMEOUT;
    while Instant::now() < deadline && !seen.contains("R:ping") {
        match stdout.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => seen.push_str(&String::from_utf8_lossy(buf.get(..n).unwrap_or_default())),
            Err(_) => break,
        }
    }
    assert!(seen.contains("R:ping"), "attach stdout was: {seen:?}");

    assert!(stdin.write_all(&[0x1c, 0x1c]).is_ok());
    assert!(stdin.flush().is_ok());
    drop(stdin);

    let status = child.wait();
    assert!(
        status.as_ref().is_ok_and(|s| s.success()),
        "attach exit: {status:?}"
    );

    // Held program must still be running after detach!
    let mut c2 = connect_client(&layout, "att", 80, 24);
    assert!(write_client_frame(&mut c2, &ClientFrame::Input(b"still-here\n".to_vec())).is_ok());
    let out = read_until_contains(&mut c2, "R:still-here");
    assert!(out.contains("R:still-here"));

    assert!(write_client_frame(&mut c2, &ClientFrame::Input(b"quit\n".to_vec())).is_ok());
    assert_eq!(read_until_exit(&mut c2).1, Some(0));
}
