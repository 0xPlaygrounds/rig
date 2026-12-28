//! Full-duplex socket pressure and shutdown races.
#![cfg(unix)]
#![allow(clippy::disallowed_methods, reason = "test fixtures")]

use std::fs;
use std::io::{self, Read as _};
use std::os::unix::net::{UnixListener, UnixStream};
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use rig_workspaces::hold::{ClientFrame, HolderConfig, start_detached, write_client_frame};
use rig_workspaces::hold::{
    HoldLayout, MAX_FRAME_LEN, RIG_HOME_ENV, ServerFrame, write_server_frame,
};

mod common;
use common::{Process, drain, until};

const BIN: &str = env!("CARGO_BIN_EXE_rig-hold");
const WAIT: Duration = Duration::from_secs(6);

struct Home(HoldLayout);

impl Home {
    fn new(tag: &str) -> io::Result<Self> {
        let path = std::env::temp_dir().join(format!("rh-{tag}-{}", std::process::id()));
        fs::create_dir(&path)?;
        let home = Self(HoldLayout::new(path));
        home.0.ensure_dirs().map_err(io::Error::other)?;
        Ok(home)
    }

    fn path(&self) -> io::Result<std::path::PathBuf> {
        self.0.socket_path("p").map_err(io::Error::other)
    }

    fn paste(&self) -> io::Result<(Process, UnixStream)> {
        let listener = UnixListener::bind(self.path()?)?;
        let path = self.0.rig_home().join("paste");
        let mut bytes = vec![b'x'; 4 * MAX_FRAME_LEN];
        bytes.extend([0x1c, 0x1c]);
        fs::write(&path, bytes)?;
        let mut child = Process(
            Command::new(BIN)
                .args(["attach", "p"])
                .env(RIG_HOME_ENV, self.0.rig_home())
                .stdin(fs::File::open(path)?)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?,
        );
        let mut peer = child.accept(listener, WAIT)?;
        peer.read_exact(&mut [0; 5])?;
        // Leave the paste queued while the peer stops reading.
        thread::sleep(Duration::from_millis(250));
        Ok((child, peer))
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(self.0.rig_home());
    }
}

fn output(mut child: Process) -> io::Result<Output> {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut out = child
        .0
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("missing stdout"))?;
    let mut err = child
        .0
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("missing stderr"))?;
    let started = Instant::now();
    until(WAIT, || {
        let done = drain(&mut out, &mut stdout)?;
        let quiet = drain(&mut err, &mut stderr)?;
        Ok((done && quiet).then_some(()))
    })?;
    Ok(Output {
        status: child.wait(WAIT.saturating_sub(started.elapsed()))?,
        stdout,
        stderr,
    })
}

#[test]
fn stuck_paste_reports_uncertain_delivery() -> io::Result<()> {
    let home = Home::new("stall")?;
    let (child, _peer) = home.paste()?;
    let output = output(child)?;
    if output.status.success() || !String::from_utf8_lossy(&output.stderr).contains("timed out") {
        return Err(io::Error::other(format!(
            "unexpected attach result: {output:?}"
        )));
    }
    Ok(())
}

#[test]
fn exit_behind_output_survives_broken_input() -> io::Result<()> {
    let home = Home::new("exit")?;
    let (child, mut peer) = home.paste()?;
    let bytes = vec![b'y'; 32 * 1024];
    write_server_frame(&mut peer, &ServerFrame::Output(bytes.clone()))?;
    write_server_frame(&mut peer, &ServerFrame::Exit(42))?;
    drop(peer);
    let output = output(child)?;
    if output.status.code() != Some(42) || output.stdout != bytes {
        return Err(io::Error::other(format!(
            "status {}, received {} bytes",
            output.status,
            output.stdout.len()
        )));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn close_with_unread_output_preserves_queued_input() -> io::Result<()> {
    let home = Home::new("tail")?;
    let mut bytes = vec![b'x'; MAX_FRAME_LEN];
    bytes.extend(vec![b'y'; 32 * 1024]);
    fs::write(home.0.rig_home().join("expected"), &bytes)?;
    // Keep the reader in the foreground process group; otherwise SIGTTIN
    // stops it before it can drain even the first byte from the terminal.
    let config = HolderConfig::new("p", "sh", vec!["-c".into(),
        "read -r _; stty raw -echo; printf UNREAD; sleep 1; timeout --foreground 3 head -c $(wc -c <expected) | cmp - expected".into()])
        .with_cwd(home.0.rig_home());
    let mut holder =
        Process(start_detached(&home.0, &config, BIN.as_ref()).map_err(io::Error::other)?);
    let mut client = UnixStream::connect(home.path()?)?;
    client.set_write_timeout(Some(WAIT))?;
    client.set_read_timeout(Some(WAIT))?;
    write_client_frame(&mut client, &ClientFrame::Resize { cols: 80, rows: 24 })?;
    write_client_frame(&mut client, &ClientFrame::Input(vec![b'\n']))?;
    let mut probe = [std::mem::MaybeUninit::uninit(); 128];
    // Wait for the raw-mode marker, without consuming any reverse traffic.
    let deadline = Instant::now() + WAIT;
    while socket2::SockRef::from(&client).peek(&mut probe)? < 11 {
        if Instant::now() >= deadline {
            return Err(io::Error::other("missing raw mode marker"));
        }
        thread::sleep(Duration::from_millis(5));
    }
    write_client_frame(&mut client, &ClientFrame::Input(bytes))?;
    drop(client);
    if !holder.wait(WAIT)?.success() {
        return Err(io::Error::other("PTY did not receive the complete paste"));
    }
    Ok(())
}
