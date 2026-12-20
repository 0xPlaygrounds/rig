//! End-to-end integration tests for `rig-hold` library and binary.
//!
//! Runs real programs inside PTYs, including a real `ratatui` + `crossterm`
//! full-screen program to verify same-size reattach repaints.

#![cfg(unix)]

use std::ffi::OsString;
use std::fs;
use std::io::{self, Read as _, Write as _};
use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use rig_hold::{
    ClientFrame, HoldError, HoldLayout, HolderConfig, RIG_HOME_ENV, ServerFrame, list_sessions,
    read_server_frame, run_holder, start_detached, stop_session, write_client_frame,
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
fn backpressured_input_reaches_raw_pty_in_order() {
    let home = TempRigHome::new("paste");
    let layout = home.layout();
    let mut bytes = vec![b'x'; rig_hold::MAX_FRAME_LEN];
    bytes.extend_from_slice(b"tail");
    let expected = home.path().join("expected");
    assert!(fs::write(&expected, &bytes).is_ok());
    let config = HolderConfig::new(
        "paste",
        "sh",
        vec![
            "-c".into(),
            "read -r _; stty raw -echo; printf READY; sleep 1; head -c $(wc -c <expected) | cmp - expected".into(),
        ],
    ).with_cwd(home.path());
    let handle = spawn_holder_thread(layout.clone(), config);
    let mut client = connect_client(&layout, "paste", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(vec![b'\n'])).is_ok());
    read_until_contains(&mut client, "READY");
    assert!(write_client_frame(&mut client, &ClientFrame::Input(bytes)).is_ok());
    assert_eq!(read_until_exit(&mut client).1, Some(0));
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
read -r ready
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
    // A detached holder discards output. Release the script only after attaching.
    assert!(write_client_frame(&mut c1, &ClientFrame::Input(vec![b'\n'])).is_ok());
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
    let mut config = HolderConfig::new(
        "slow",
        "sh",
        vec![OsString::from("-c"), OsString::from(script)],
    );
    config.client_queue_limit = 16 * 1024;
    let handle = spawn_holder_thread(layout.clone(), config);

    let mut slow = connect_client(&layout, "slow", 80, 24);
    assert!(write_client_frame(&mut slow, &ClientFrame::Input(b"ready\n".to_vec())).is_ok());
    read_until_contains(&mut slow, "READY");
    // The slow client is now attached and stops reading for the entire burst.
    let mut fast = connect_client(&layout, "slow", 80, 24);
    let burst = format!("{}:END", " ".repeat(8192));
    for _ in 0..128 {
        assert!(write_client_frame(&mut fast, &ClientFrame::Input(b"go\n".to_vec())).is_ok());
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
    assert!(write_client_frame(&mut fast, &ClientFrame::Input(b"end\n".to_vec())).is_ok());
    let (fast_out, fast_exit) = read_until_exit(&mut fast);
    assert!(
        fast_out.contains("DONE_BURST"),
        "fast client missed burst marker"
    );
    assert_eq!(fast_exit, Some(0));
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

    // Local control commands must not work over forwarded terminal sockets.
    let Ok(mut forwarded) = UnixStream::connect(&sock) else {
        std::process::abort();
    };
    assert!(forwarded.set_read_timeout(Some(IO_TIMEOUT)).is_ok());
    assert!(forwarded.write_all(b"!").is_ok());
    assert!(matches!(read_server_frame(&mut forwarded), Ok(None)));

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
fn a_full_input_queue_does_not_hide_a_detach() {
    let home = TempRigHome::new("pressure");
    let layout = home.layout();
    let config = HolderConfig::new(
        "full",
        "sh",
        vec![
            "-c".into(),
            "read -r _; stty raw -echo; printf READY; exec sleep 10".into(),
        ],
    );
    let handle = spawn_holder_thread(layout.clone(), config);
    let mut client = connect_client(&layout, "full", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(vec![b'\n'])).is_ok());
    read_until_contains(&mut client, "READY");
    assert!(
        write_client_frame(
            &mut client,
            &ClientFrame::Input(vec![b'p'; rig_hold::MAX_FRAME_LEN])
        )
        .is_ok()
    );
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
    let mut config =
        HolderConfig::new("jobs", "sh", vec!["-c".into(), script.into()]).with_cwd(home.path());
    config.stop_grace = Duration::from_millis(150);
    let Ok(mut holder) = start_detached(&layout, &config, &rig_hold_bin()) else {
        std::process::abort();
    };
    let mut client = connect_client(&layout, "jobs", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(vec![b'\n'])).is_ok());
    read_until_contains(&mut client, "READY");
    let result = stop_session(&layout, "jobs", Duration::from_millis(900));
    assert!(
        holder
            .wait()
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
        assert!(!layout.link_dir().exists());
    }
}

#[test]
fn foreground_bounce_does_not_require_an_absolute_deadline() {
    let home = TempRigHome::new("bounce");
    let layout = home.layout();
    let mut config = HolderConfig::new("bounce", "sh", vec!["-c".into(), "read -r _".into()]);
    config.bounce_delay = Duration::MAX;
    let handle = spawn_holder_thread(layout.clone(), config);
    // The initial PTY is already 80x24, so this schedules a repaint bounce.
    let mut client = connect_client(&layout, "bounce", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(vec![b'\n'])).is_ok());
    assert_eq!(read_until_exit(&mut client).1, Some(0));
    assert!(matches!(handle.join(), Ok(Ok(0))));
}

#[test]
fn holder_exit_does_not_unlink_a_rebound_socket() -> io::Result<()> {
    let home = TempRigHome::new("rebind");
    let layout = home.layout();
    let config = HolderConfig::new("rebind", "sh", vec!["-c".into(), "read -r _".into()]);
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
    drop((service, admin));
    // A parallel fork can keep a listener alive until exec. Its queued connection
    // closes only when the last listener copy is gone, leaving a stale socket.
    for mut probe in probes {
        probe.set_read_timeout(Some(IO_TIMEOUT))?;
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
fn stop_cannot_remove_a_replacement_while_the_old_holder_is_unreaped() {
    let home = TempRigHome::new("reuse");
    let layout = home.layout();
    let Ok(lock) = layout.lock_path("reuse") else {
        std::process::abort();
    };
    let Ok(sock) = layout.socket_path("reuse") else {
        std::process::abort();
    };
    let config = HolderConfig::new(
        "reuse",
        "sh",
        vec!["-c".into(), "read -r _; echo READY; read -r _".into()],
    );
    let first = start_detached(&layout, &config, &rig_hold_bin());
    assert!(first.is_ok(), "library launch failed: {first:?}");
    let Ok(mut first) = first else {
        return;
    };
    let deadline = Instant::now() + IO_TIMEOUT;
    let mut client = connect_client(&layout, "reuse", 80, 24);
    assert!(write_client_frame(&mut client, &ClientFrame::Input(vec![b'\n'])).is_ok());
    read_until_contains(&mut client, "READY");
    let old_layout = layout.clone();
    let stop = thread::spawn(move || stop_session(&old_layout, "reuse", Duration::from_secs(2)));
    while lock.exists() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    let config = HolderConfig::new("reuse", "sh", vec!["-c".into(), "read -r _".into()]);
    let second = spawn_holder_thread(layout.clone(), config);
    let mut replacement = connect_client(&layout, "reuse", 80, 24);
    let result = stop.join();
    let still_serving = sock.exists();
    assert!(first.wait().is_ok());
    assert!(write_client_frame(&mut replacement, &ClientFrame::Input(vec![b'\n'])).is_ok());
    assert!(matches!(second.join(), Ok(Ok(0))));
    assert!(matches!(result, Ok(Ok(()))), "stop: {result:?}");
    assert!(still_serving, "stop unlinked the replacement's socket");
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
fn cli_attach_flushes_a_backpressured_paste_before_detaching() {
    let home = TempRigHome::new("prefix");
    let layout = home.layout();
    assert!(layout.ensure_dirs().is_ok());
    let Ok(path) = layout.socket_path("prefix") else {
        std::process::abort();
    };
    let Ok(listener) = UnixListener::bind(path) else {
        std::process::abort();
    };
    let Ok(mut attach) = Command::new(rig_hold_bin())
        .args(["attach", "prefix"])
        .env(RIG_HOME_ENV, home.path())
        .stdin(Stdio::piped())
        .spawn()
    else {
        std::process::abort();
    };
    let Some(mut stdin) = attach.stdin.take() else {
        std::process::abort();
    };
    let Ok((mut stream, _)) = listener.accept() else {
        std::process::abort();
    };
    assert!(stream.set_read_timeout(Some(IO_TIMEOUT)).is_ok());
    let paste_len = 4 * rig_hold::MAX_FRAME_LEN;
    let writer = thread::spawn(move || {
        stdin.write_all(&vec![b'p'; paste_len])?;
        stdin.write_all(&[0x1c, 0x1c])
    });
    thread::sleep(Duration::from_millis(250));
    let mut wire = Vec::new();
    assert!(stream.read_to_end(&mut wire).is_ok());
    assert!(matches!(writer.join(), Ok(Ok(()))));
    assert!(attach.wait().is_ok_and(|status| status.success()));
    let mut decoder = rig_hold::FrameDecoder::new();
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
