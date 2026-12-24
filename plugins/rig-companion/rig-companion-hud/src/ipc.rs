//! Socket ownership and process lifetime.
//!
//! A dedicated reader thread owns the socket and doubles as the watchdog: on
//! EOF, `Shutdown` or SIGTERM it asks the render loop to leave and then calls
//! `_exit(0)` itself, so a renderer wedged inside the GPU driver can never
//! outlive its parent. Writes go through their own thread for the same reason
//! in reverse: a plugin that stops reading must not stall the UI.

use std::collections::VecDeque;
use std::io::{BufReader, ErrorKind, Write};
use std::os::fd::RawFd;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use rig_companion_proto::hud::{Frame, HudToPlugin, PluginToHud};
use rig_companion_proto::{MAX_LINE_BYTES, PROTOCOL_VERSION, read_bounded_line};

use crate::exit;

/// How long the render loop gets to leave by itself before `_exit(0)`.
const GRACE: Duration = Duration::from_millis(150);
const HANDSHAKE: Duration = Duration::from_secs(5);

/// `CLOCK_MONOTONIC` in milliseconds, the clock of every `*_at_ms` field.
pub fn now_ms() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid out-pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1000 + ts.tv_nsec as u64 / 1_000_000
}

/// Leave without running destructors: the compositor and kernel reclaim
/// everything, and GPU teardown is exactly the code that can hang.
pub fn hard_exit(code: i32) -> ! {
    // SAFETY: `_exit` is always safe to call.
    unsafe { libc::_exit(code) }
}

/// Wakes the render loop's `poll` and carries the shutdown request.
pub struct Wake {
    fd: RawFd,
    /// Exit code asked for, or `RUNNING`.
    quit: AtomicI32,
}

const RUNNING: i32 = -1;

impl Wake {
    pub fn new() -> Arc<Self> {
        // SAFETY: plain eventfd creation; a failure yields -1, which `poll` ignores.
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        Arc::new(Self { fd, quit: AtomicI32::new(RUNNING) })
    }

    pub fn fd(&self) -> RawFd {
        self.fd
    }

    pub fn ring(&self) {
        let one = 1u64;
        // SAFETY: writes 8 bytes from a valid u64.
        unsafe { libc::write(self.fd, (&raw const one).cast(), 8) };
    }

    pub fn clear(&self) {
        let mut n = 0u64;
        // SAFETY: reads 8 bytes into a valid u64.
        unsafe { libc::read(self.fd, (&raw mut n).cast(), 8) };
    }

    /// The exit code, once somebody asked to leave.
    pub fn quitting(&self) -> Option<i32> {
        Some(self.quit.load(Ordering::Acquire)).filter(|code| *code != RUNNING)
    }

    /// Ask the loop to stop, then guarantee it. Only call off the render thread.
    fn shut_down(&self, code: i32) -> ! {
        self.quit.store(code, Ordering::Release);
        self.ring();
        std::thread::sleep(GRACE);
        hard_exit(code)
    }
}

/// Block the termination signals in this (and every later) thread and wait
/// for them on one of our own. Call before spawning anything else.
pub fn watch_signals(wake: Arc<Wake>) {
    // SAFETY: the set is initialised by `sigemptyset` before use.
    let set = unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            libc::sigaddset(&mut set, sig);
        }
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        set
    };
    spawn("hud-signals", move || {
        let mut sig = 0;
        // SAFETY: `set` and `sig` are valid for the duration of the call.
        unsafe { libc::sigwait(&set, &mut sig) };
        wake.shut_down(exit::OK)
    });
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) {
    if let Err(e) = std::thread::Builder::new().name(name.into()).spawn(f) {
        eprintln!("rig-companion-hud: cannot start {name}: {e}");
        hard_exit(exit::INTERNAL);
    }
}

/// A sequenced message, or a line we could not use.
pub type Inbound = Frame<PluginToHud>;

#[derive(Default)]
struct Inbox(Mutex<VecDeque<Inbound>>);

impl Inbox {
    fn push(&self, frame: Inbound) {
        let mut q = self.0.lock().unwrap_or_else(|e| e.into_inner());
        // Only these three may be coalesced (contract, section 3).
        if let PluginToHud::State { .. } | PluginToHud::Roster { .. } | PluginToHud::MoveTo { .. } =
            &frame.msg
        {
            let kind = std::mem::discriminant(&frame.msg);
            q.retain(|f| std::mem::discriminant(&f.msg) != kind);
        }
        q.push_back(frame);
    }
}

/// Handles held by the render loop.
pub struct Link {
    inbox: Arc<Inbox>,
    out: mpsc::Sender<HudToPlugin>,
}

impl Link {
    pub fn drain(&self) -> VecDeque<Inbound> {
        std::mem::take(&mut *self.inbox.0.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn send(&self, msg: HudToPlugin) {
        // A closed channel means the writer saw a dead socket; the reader
        // sees the same EOF and ends the process.
        let _ = self.out.send(msg);
    }

    /// Start the reader and writer threads on a connected socket.
    pub fn start(stream: UnixStream, wake: Arc<Wake>) -> std::io::Result<Self> {
        let write_half = stream.try_clone()?;
        let inbox = Arc::new(Inbox::default());
        let (out, rx) = mpsc::channel();
        spawn("hud-ipc-write", move || write_loop(write_half, rx));
        let link = Self { inbox: inbox.clone(), out: out.clone() };
        spawn("hud-ipc-read", move || {
            let code = read_loop(stream, &inbox, &out, &wake);
            wake.shut_down(code)
        });
        Ok(link)
    }
}

fn write_loop(mut stream: UnixStream, rx: mpsc::Receiver<HudToPlugin>) {
    for (seq, msg) in (1..).zip(rx) {
        let Ok(mut line) = serde_json::to_string(&Frame { seq, msg }) else { continue };
        line.push('\n');
        if stream.write_all(line.as_bytes()).is_err() {
            return;
        }
    }
}

/// Runs until the plugin goes away; returns the process exit code.
fn read_loop(
    stream: UnixStream,
    inbox: &Inbox,
    out: &mpsc::Sender<HudToPlugin>,
    wake: &Wake,
) -> i32 {
    let complain = |seq, why: String| {
        let _ = out.send(HudToPlugin::ProtocolError { seq, why });
    };
    let started = Instant::now();
    let _ = stream.set_read_timeout(Some(HANDSHAKE));
    let mut reader = BufReader::new(stream);
    let mut greeted = false;
    let mut last_seq = 0;
    loop {
        let line = match read_bounded_line(&mut reader, MAX_LINE_BYTES) {
            Ok(Some(line)) => line,
            Ok(None) => return if greeted { exit::OK } else { exit::HANDSHAKE },
            Err(e) if e.kind() == ErrorKind::InvalidData => {
                complain(None, e.to_string());
                continue;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return if greeted { exit::OK } else { exit::HANDSHAKE },
        };
        if line.trim().is_empty() {
            continue;
        }
        let frame: Inbound = match serde_json::from_str(&line) {
            Ok(frame) => frame,
            Err(e) => {
                let seq = serde_json::from_str::<serde_json::Value>(&line)
                    .ok()
                    .and_then(|v| v.get("seq")?.as_u64());
                last_seq = last_seq.max(seq.unwrap_or(0));
                complain(seq, format!("unusable frame: {e}"));
                continue;
            }
        };
        if frame.seq <= last_seq {
            complain(Some(frame.seq), format!("seq {} is not after {last_seq}", frame.seq));
            continue;
        }
        last_seq = frame.seq;
        match &frame.msg {
            PluginToHud::Hello { protocol_version, .. } if !greeted => {
                if *protocol_version != PROTOCOL_VERSION {
                    complain(
                        Some(frame.seq),
                        format!("protocol {protocol_version}, this HUD speaks {PROTOCOL_VERSION}"),
                    );
                    return exit::HANDSHAKE;
                }
                greeted = true;
                let _ = reader.get_ref().set_read_timeout(None);
            }
            PluginToHud::Shutdown => return exit::OK,
            _ if !greeted => {
                complain(Some(frame.seq), "the first message must be hello".into());
                if started.elapsed() > HANDSHAKE {
                    return exit::HANDSHAKE;
                }
                continue;
            }
            PluginToHud::Hello { .. } => {
                complain(Some(frame.seq), "already greeted".into());
                continue;
            }
            _ => {}
        }
        inbox.push(frame);
        wake.ring();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rig_companion_proto::hud::CompanionState;

    #[test]
    fn only_state_roster_and_moves_coalesce() {
        let inbox = Inbox::default();
        let move_to = |x| PluginToHud::MoveTo { x, y: 0.0, monitor: None, ripple: false };
        for (seq, msg) in [
            move_to(1.0),
            PluginToHud::ClearBubble,
            PluginToHud::State { state: CompanionState::Idle },
            move_to(2.0),
            PluginToHud::ClearBubble,
            PluginToHud::State { state: CompanionState::Thinking },
        ]
        .into_iter()
        .enumerate()
        {
            inbox.push(Frame { seq: seq as u64 + 1, msg });
        }
        let seqs: Vec<_> = inbox.0.lock().unwrap().iter().map(|f| f.seq).collect();
        assert_eq!(seqs, [2, 4, 5, 6]);
    }
}
