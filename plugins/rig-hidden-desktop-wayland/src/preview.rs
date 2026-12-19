//! Live, view-only previews of running desktops over a private Unix socket.
//!
//! The socket sits beside the session owner's, at `$RIG_OWNER_SOCKET` plus `.desktop`. Each
//! client has a thread with its own view-only connection to the desktop it watches, and the
//! next frame is captured only once the client acknowledged the last, so there is no queue of
//! frames to bound and nothing here can hold up the agent, its desktop, or another viewer.
//! Frames live in memory only. `README.md` specifies the protocol.

use std::collections::HashMap;
use std::ffi::OsString;
use std::io::{ErrorKind, Read, Write};
use std::net::Shutdown;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::DesktopError;
use crate::pixels::FrameSource;
use crate::schema::{Backend, MouseButton};
use crate::wl::{self, PrivateSocket};
use crate::x11::{self, XServer};

/// Names the session owner's socket; previews listen beside it.
pub const OWNER_SOCKET_ENV: &str = "RIG_OWNER_SOCKET";
/// Protocol version.
pub const VERSION: u32 = 1;
/// Most clients served at once.
pub const MAX_CLIENTS: usize = 8;
/// Largest JSON part of a client's record.
pub const MAX_REQUEST: usize = 4096;
/// Largest payload of a server's record.
pub const MAX_PAYLOAD: usize = 16 * 1024 * 1024;
const MAX_FPS: u32 = 30;
const WRITE_STALL: Duration = Duration::from_secs(10);
/// How long a new owner waits for the socket of the one it replaces.
const BIND_TRIES: u32 = 60;
const BIND_RETRY: Duration = Duration::from_millis(500);

fn failed(why: impl Into<String>) -> DesktopError {
    DesktopError::Failed(why.into())
}

/// How a subscriber wants its frames.
#[derive(Deserialize, Serialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    /// An RGB8 PNG.
    Png,
    /// Tightly packed opaque RGBA8, for a viewer on this machine.
    Raw,
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Subscribe {
        v: u32,
        sub: u64,
        desktop: String,
        encoding: Encoding,
        max_fps: u32,
    },
    Ack {
        sub: u64,
        seq: u64,
    },
    Unsubscribe {},
}

/// One running desktop as clients see it.
#[derive(Serialize, Debug, Clone, PartialEq, Eq)]
pub struct Listing {
    /// Unique to this start of the desktop; a replacement gets another.
    pub id: String,
    /// The owning agent's stable id.
    pub agent: String,
    /// Its display server.
    pub backend: Backend,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Reply<'a> {
    Desktops {
        v: u32,
        desktops: &'a [Listing],
    },
    Frame {
        sub: u64,
        desktop: &'a str,
        seq: u64,
        width: u32,
        height: u32,
        encoding: Encoding,
        age_ms: u64,
    },
    Closed {
        sub: u64,
        desktop: &'a str,
    },
    Pointer {
        sub: u64,
        desktop: &'a str,
        #[serde(flatten)]
        at: PointerAt,
    },
    Error {
        sub: Option<u64>,
        message: &'a str,
    },
}

/// How to view a Wayland desktop at `socket`.
pub(crate) fn wayland_opener(
    socket: PathBuf,
) -> Arc<dyn Fn() -> Result<Box<dyn FrameSource>, DesktopError> + Send + Sync> {
    let socket = PrivateSocket(socket);
    Arc::new(move || Ok(Box::new(wl::Viewer::connect(&socket)?)))
}

/// How to view an X11 desktop.
pub(crate) fn x11_opener(
    server: XServer,
) -> Arc<dyn Fn() -> Result<Box<dyn FrameSource>, DesktopError> + Send + Sync> {
    Arc::new(move || Ok(Box::new(x11::Viewer::connect(&server)?)))
}

/// Where the agent's input last left a desktop's pointer.
#[derive(Serialize, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PointerAt {
    /// Column in desktop pixels.
    pub x: u32,
    /// Row in desktop pixels.
    pub y: u32,
    /// Buttons held: 1 left, 2 middle, 4 right.
    pub buttons: u8,
    /// Button presses so far, so a viewer notices a click it saw neither end of.
    pub presses: u64,
    /// Counts changes; 0 until the first.
    #[serde(skip)]
    revision: u64,
}

/// A desktop's pointer as its engine moves it, shown to its viewers apart from its frames, so
/// a move shows even where the captured pixels don't change.
#[derive(Default)]
pub struct Pointer {
    at: Mutex<PointerAt>,
    hub: Mutex<Weak<Hub>>,
}

impl Pointer {
    /// The pointer now.
    pub fn get(&self) -> PointerAt {
        *self.at.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pointer moved to `[x, y]`.
    pub fn moved(&self, [x, y]: [u32; 2]) {
        self.change(|at| (at.x, at.y) = (x, y));
    }

    /// `button` was pressed or released.
    pub fn button(&self, button: MouseButton, pressed: bool) {
        let bit = match button {
            MouseButton::Left => 1,
            MouseButton::Middle => 2,
            MouseButton::Right => 4,
        };
        self.change(|at| {
            if pressed {
                at.presses += 1;
                at.buttons |= bit;
            } else {
                at.buttons &= !bit;
            }
        });
    }

    fn change(&self, change: impl FnOnce(&mut PointerAt)) {
        {
            let mut at = self.at.lock().unwrap_or_else(PoisonError::into_inner);
            change(&mut at);
            at.revision += 1;
        }
        let hub = self
            .hub
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .upgrade();
        if let Some(hub) = hub {
            // Taken and let go, so no viewer is between seeing the old pointer and waiting.
            drop(hub.lock());
            hub.changed.notify_all();
        }
    }
}

#[derive(Clone)]
struct Subscription {
    sub: u64,
    desktop: String,
    encoding: Encoding,
    interval: Duration,
    sent: u64,
    acked: u64,
    due: Instant,
    /// The pointer revision last told.
    pointed: u64,
}

/// A listed desktop.
struct Entry {
    listing: Listing,
    opener: Arc<dyn Fn() -> Result<Box<dyn FrameSource>, DesktopError> + Send + Sync>,
    pointer: Arc<Pointer>,
}

#[derive(Default)]
struct Client {
    gone: bool,
    fault: Option<String>,
    /// Counts subscription changes, so work for an earlier one is recognized.
    epoch: u64,
    subscription: Option<Subscription>,
}

#[derive(Default)]
struct State {
    desktops: Vec<Entry>,
    /// Counts changes to `desktops`.
    revision: u64,
    clients: HashMap<u64, Client>,
    last_client: u64,
}

/// The desktops that can be watched and the clients watching. Its lock is never held across
/// I/O or a capture.
#[derive(Default)]
pub struct Hub {
    state: Mutex<State>,
    changed: Condvar,
}

/// Lists a desktop until dropped.
pub struct Registration {
    hub: Arc<Hub>,
    id: String,
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut state = self.hub.lock();
        state.desktops.retain(|entry| entry.listing.id != self.id);
        state.revision += 1;
        drop(state);
        self.hub.changed.notify_all();
    }
}

/// What a client's thread does next.
enum Step {
    Quit,
    Fault(String),
    List(u64, Vec<Listing>),
    Closed(u64, String),
    Pointer(u64, String, PointerAt),
    /// Let go of the desktop connection: nothing is watched.
    Release,
    Capture(
        u64,
        Subscription,
        Arc<dyn Fn() -> Result<Box<dyn FrameSource>, DesktopError> + Send + Sync>,
    ),
}

impl Hub {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Lists a running desktop under a new id, with the pointer its engine moves.
    pub(crate) fn register(
        self: &Arc<Self>,
        agent: String,
        backend: Backend,
        [width, height]: [u32; 2],
        opener: Arc<dyn Fn() -> Result<Box<dyn FrameSource>, DesktopError> + Send + Sync>,
        pointer: Arc<Pointer>,
    ) -> Registration {
        *pointer.hub.lock().unwrap_or_else(PoisonError::into_inner) = Arc::downgrade(self);
        let id = uuid::Uuid::new_v4().simple().to_string();
        let listing = Listing {
            id: id.clone(),
            agent,
            backend,
            width,
            height,
        };
        let mut state = self.lock();
        state.desktops.push(Entry {
            listing,
            opener,
            pointer,
        });
        state.revision += 1;
        drop(state);
        self.changed.notify_all();
        Registration {
            hub: self.clone(),
            id,
        }
    }

    fn admit(&self) -> Option<u64> {
        let mut state = self.lock();
        if state.clients.len() >= MAX_CLIENTS {
            return None;
        }
        state.last_client += 1;
        let id = state.last_client;
        state.clients.insert(id, Client::default());
        Some(id)
    }

    /// Changes a client's state and wakes its thread.
    fn update(&self, id: u64, change: impl FnOnce(&mut Client)) {
        if let Some(client) = self.lock().clients.get_mut(&id) {
            change(client);
        }
        self.changed.notify_all();
    }

    fn request(&self, id: u64, request: Request) -> Result<(), String> {
        match request {
            Request::Subscribe {
                v,
                sub,
                desktop,
                encoding,
                max_fps,
            } => {
                if v != VERSION {
                    return Err(format!("unsupported version {v}; this is {VERSION}"));
                }
                if !(1..=MAX_FPS).contains(&max_fps) {
                    return Err(format!("max_fps {max_fps} must be 1..={MAX_FPS}"));
                }
                self.update(id, |client| {
                    client.epoch += 1;
                    client.subscription = Some(Subscription {
                        sub,
                        desktop,
                        encoding,
                        interval: Duration::from_secs(1) / max_fps,
                        sent: 0,
                        acked: 0,
                        due: Instant::now(),
                        pointed: 0,
                    });
                });
            }
            // One for an earlier subscription, or for a frame never sent, grants nothing.
            Request::Ack { sub, seq } => self.update(id, |client| {
                if let Some(s) = client.subscription.as_mut()
                    && s.sub == sub
                    && seq == s.sent
                {
                    s.acked = seq;
                }
            }),
            Request::Unsubscribe {} => self.update(id, |client| {
                client.epoch += 1;
                client.subscription = None;
            }),
        }
        Ok(())
    }

    /// Waits for the client's next step. `listed` is the revision it last saw, and `holding`
    /// whether its thread has a desktop connection open.
    fn step(&self, id: u64, listed: Option<u64>, holding: bool) -> Step {
        let mut state = self.lock();
        loop {
            let State {
                desktops,
                revision,
                clients,
                ..
            } = &mut *state;
            let Some(client) = clients.get_mut(&id).filter(|client| !client.gone) else {
                return Step::Quit;
            };
            if let Some(fault) = client.fault.take() {
                return Step::Fault(fault);
            }
            if listed != Some(*revision) {
                let listings = desktops.iter().map(|entry| entry.listing.clone());
                return Step::List(*revision, listings.collect());
            }
            let mut wait = None;
            if let Some(s) = &mut client.subscription {
                let Some(entry) = desktops.iter().find(|e| e.listing.id == s.desktop) else {
                    let closed = Step::Closed(s.sub, s.desktop.clone());
                    client.subscription = None;
                    client.epoch += 1;
                    return closed;
                };
                let opener = &entry.opener;
                // Told only while no frame awaits its ack, so a viewer that stopped reading
                // is sent nothing more.
                let at = entry.pointer.get();
                if s.sent == s.acked && at.revision != s.pointed {
                    s.pointed = at.revision;
                    return Step::Pointer(s.sub, s.desktop.clone(), at);
                }
                if s.sent == s.acked {
                    let left = s.due.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Step::Capture(client.epoch, s.clone(), opener.clone());
                    }
                    wait = Some(left);
                }
            } else if holding {
                return Step::Release;
            }
            state = match wait {
                Some(left) => {
                    let woken = self.changed.wait_timeout(state, left);
                    woken.unwrap_or_else(PoisonError::into_inner).0
                }
                None => {
                    let woken = self.changed.wait(state);
                    woken.unwrap_or_else(PoisonError::into_inner)
                }
            };
        }
    }

    /// Whether the client still waits on subscription `epoch` with nothing else to be told.
    fn wanted(&self, id: u64, epoch: u64, listed: Option<u64>) -> bool {
        let state = self.lock();
        let pointed = |s: &Subscription| {
            let entry = state.desktops.iter().find(|e| e.listing.id == s.desktop);
            entry.is_none_or(|e| e.pointer.get().revision == s.pointed)
        };
        listed == Some(state.revision)
            && state.clients.get(&id).is_some_and(|c| {
                !c.gone
                    && c.fault.is_none()
                    && c.epoch == epoch
                    && c.subscription.as_ref().is_none_or(pointed)
            })
    }

    /// Numbers a captured frame, unless its subscription has ended since.
    fn number(&self, id: u64, epoch: u64) -> Option<u64> {
        let mut state = self.lock();
        let client = state.clients.get_mut(&id).filter(|c| c.epoch == epoch)?;
        let s = client.subscription.as_mut()?;
        s.sent += 1;
        s.due = Instant::now() + s.interval;
        Some(s.sent)
    }

    /// Ends subscription `epoch`, unless another replaced it.
    fn end(&self, id: u64, epoch: u64) {
        self.update(id, |client| {
            if client.epoch == epoch {
                client.subscription = None;
                client.epoch += 1;
            }
        });
    }
}

/// Writes one record: both lengths, the JSON, and the payload.
fn send(mut stream: &UnixStream, reply: &Reply<'_>, payload: &[u8]) -> std::io::Result<()> {
    let json = serde_json::to_vec(reply)?;
    let len = |n: usize| u32::try_from(n).map_err(std::io::Error::other);
    let mut head = Vec::with_capacity(8 + json.len());
    head.extend_from_slice(&len(json.len())?.to_le_bytes());
    head.extend_from_slice(&len(payload.len())?.to_le_bytes());
    head.extend_from_slice(&json);
    stream.write_all(&head)?;
    stream.write_all(payload)
}

/// Reads one client record, or why the client must be dropped; `None` at its end.
fn receive(mut stream: &UnixStream) -> Option<Result<Request, String>> {
    let (mut json_len, mut payload_len) = ([0u8; 4], [0u8; 4]);
    stream.read_exact(&mut json_len).ok()?;
    stream.read_exact(&mut payload_len).ok()?;
    let json_len = u32::from_le_bytes(json_len) as usize;
    if json_len > MAX_REQUEST || u32::from_le_bytes(payload_len) != 0 {
        return Some(Err(format!(
            "a request is at most {MAX_REQUEST} bytes of JSON and no payload"
        )));
    }
    let mut json = vec![0u8; json_len];
    stream.read_exact(&mut json).ok()?;
    Some(serde_json::from_slice(&json).map_err(|e| format!("bad request: {e}")))
}

/// Takes a client's requests until it leaves or breaks the protocol.
fn read_requests(hub: &Hub, id: u64, stream: &UnixStream) {
    while let Some(request) = receive(stream) {
        if let Err(fault) = request.and_then(|request| hub.request(id, request)) {
            hub.update(id, |client| client.fault = Some(fault));
            return;
        }
    }
    hub.update(id, |client| client.gone = true);
}

/// Serves one client until it leaves, breaks the protocol, or stops reading.
fn serve_client(hub: &Hub, id: u64, stream: &UnixStream) -> std::io::Result<()> {
    let mut listed = None;
    let mut source: Option<(u64, Box<dyn FrameSource>)> = None;
    loop {
        match hub.step(id, listed, source.is_some()) {
            Step::Quit => return Ok(()),
            Step::Fault(message) => {
                let message = message.as_str();
                return send(stream, &Reply::Error { sub: None, message }, &[]);
            }
            Step::List(revision, desktops) => {
                let reply = Reply::Desktops {
                    v: VERSION,
                    desktops: &desktops,
                };
                send(stream, &reply, &[])?;
                listed = Some(revision);
            }
            Step::Closed(sub, desktop) => {
                source = None;
                let desktop = desktop.as_str();
                send(stream, &Reply::Closed { sub, desktop }, &[])?;
            }
            Step::Pointer(sub, desktop, at) => {
                let desktop = desktop.as_str();
                send(stream, &Reply::Pointer { sub, desktop, at }, &[])?;
            }
            Step::Release => source = None,
            Step::Capture(epoch, s, open) => {
                if source.as_ref().is_some_and(|(of, _)| *of != epoch) {
                    source = None;
                }
                let wanted = || hub.wanted(id, epoch, listed);
                let captured = match source.as_mut() {
                    Some((_, source)) => source.next(&wanted),
                    None => open().and_then(|opened| {
                        let (_, source) = source.insert((epoch, opened));
                        source.next(&wanted)
                    }),
                };
                let encoded = captured.and_then(|raw| {
                    let Some(raw) = raw else { return Ok(None) };
                    let payload = match s.encoding {
                        Encoding::Png => raw.to_png()?,
                        Encoding::Raw => raw.to_rgba()?,
                    };
                    if payload.len() > MAX_PAYLOAD {
                        return Err(failed("frame too large"));
                    }
                    Ok(Some((raw.width, raw.height, raw.at, payload)))
                });
                match encoded {
                    Ok(None) => {}
                    Ok(Some((width, height, at, payload))) => {
                        let Some(seq) = hub.number(id, epoch) else {
                            continue;
                        };
                        let reply = Reply::Frame {
                            sub: s.sub,
                            desktop: &s.desktop,
                            seq,
                            width,
                            height,
                            encoding: s.encoding,
                            age_ms: u64::try_from(at.elapsed().as_millis()).unwrap_or(u64::MAX),
                        };
                        send(stream, &reply, &payload)?;
                    }
                    // A desktop closing under its viewer is told as `closed`, not as an error.
                    Err(_) if !wanted() => source = None,
                    Err(e) => {
                        source = None;
                        hub.end(id, epoch);
                        let message = e.to_string();
                        let reply = Reply::Error {
                            sub: Some(s.sub),
                            message: &message,
                        };
                        send(stream, &reply, &[])?;
                    }
                }
            }
        }
    }
}

/// The credentials of the process at the other end of `stream`.
pub(crate) fn peer(stream: &UnixStream) -> std::io::Result<libc::ucred> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: `cred` and `len` are valid for writes and `len` is the size of `cred`.
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut cred).cast(),
            &raw mut len,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(cred)
}

fn is_same_user(stream: &UnixStream) -> bool {
    // SAFETY: `geteuid` takes nothing and cannot fail.
    peer(stream).is_ok_and(|cred| cred.uid == unsafe { libc::geteuid() })
}

fn accept(hub: &Arc<Hub>, stream: UnixStream) {
    if !is_same_user(&stream) || stream.set_write_timeout(Some(WRITE_STALL)).is_err() {
        return;
    }
    let Some(id) = hub.admit() else {
        let message = "too many preview clients";
        // Fits an empty socket buffer, so it cannot hold up the listener.
        let _ = send(&stream, &Reply::Error { sub: None, message }, &[]);
        return;
    };
    let hub = hub.clone();
    let _ = thread::Builder::new()
        .name("hd-viewer".to_owned())
        .spawn({
            let hub = hub.clone();
            move || {
                let reader = stream.try_clone().and_then(|stream| {
                    let hub = hub.clone();
                    thread::Builder::new()
                        .name("hd-viewer-read".to_owned())
                        .spawn(move || read_requests(&hub, id, &stream))
                });
                if reader.is_ok() {
                    let _ = serve_client(&hub, id, &stream);
                }
                let _ = stream.shutdown(Shutdown::Both);
                hub.lock().clients.remove(&id);
            }
        })
        .inspect_err(|_| {
            hub.lock().clients.remove(&id);
        });
}

/// Binds `path` for this user alone, replacing a socket nobody listens on. `Ok(None)` while
/// another process still does.
fn bind(path: &Path) -> std::io::Result<Option<UnixListener>> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if !meta.file_type().is_socket() => {
            return Err(std::io::Error::other(
                "something other than a socket is there",
            ));
        }
        Ok(_) => match UnixStream::connect(path) {
            Ok(_) => return Ok(None),
            Err(e) if e.kind() == ErrorKind::ConnectionRefused => std::fs::remove_file(path)?,
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        },
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let listener = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(Some(listener))
}

enum Listening {
    Starting,
    On(UnixListener, (u64, u64)),
    Failed(String),
}

struct Shared {
    path: PathBuf,
    stopped: AtomicBool,
    listening: Mutex<Listening>,
}

impl Shared {
    fn listening(&self) -> MutexGuard<'_, Listening> {
        self.listening
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn listen(&self, hub: &Arc<Hub>) -> Result<(), String> {
        let mut bound = None;
        for _ in 0..BIND_TRIES {
            if self.stopped.load(Ordering::Acquire) {
                return Ok(());
            }
            bound = bind(&self.path).map_err(|e| e.to_string())?;
            if bound.is_some() {
                break;
            }
            thread::sleep(BIND_RETRY);
        }
        let listener = bound.ok_or("another process is listening there")?;
        let node = std::fs::symlink_metadata(&self.path)
            .map(|meta| (meta.dev(), meta.ino()))
            .map_err(|e| e.to_string())?;
        {
            let handle = listener.try_clone().map_err(|e| e.to_string())?;
            let mut listening = self.listening();
            *listening = Listening::On(handle, node);
        }
        // Stopping before the line above found no listener to shut down.
        while !self.stopped.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, _)) => accept(hub, stream),
                Err(_) if self.stopped.load(Ordering::Acquire) => break,
                // Such as too many open files, which passes.
                Err(_) => thread::sleep(Duration::from_millis(200)),
            }
        }
        self.unlink();
        Ok(())
    }

    /// Stops listening and removes the socket, unless another has taken its place.
    fn unlink(&self) {
        let was = std::mem::replace(&mut *self.listening(), Listening::Starting);
        if let Listening::On(listener, node) = was {
            // SAFETY: the descriptor is open for as long as `listener` lives.
            unsafe { libc::shutdown(listener.as_raw_fd(), libc::SHUT_RDWR) };
            if std::fs::symlink_metadata(&self.path)
                .is_ok_and(|meta| (meta.dev(), meta.ino()) == node)
            {
                let _ = std::fs::remove_file(&self.path);
            }
        }
    }
}

/// Serves a [`Hub`] on a socket until dropped.
pub struct Server {
    shared: Arc<Shared>,
    hub: Arc<Hub>,
}

impl Server {
    /// The socket beside `owner`.
    pub fn path_beside(owner: &Path) -> PathBuf {
        let mut path = OsString::from(owner);
        path.push(".desktop");
        path.into()
    }

    /// Listens at `path` from a thread of its own, which first waits for an owner this one
    /// replaces to let go of it.
    pub fn start(path: PathBuf, hub: Arc<Hub>) -> Self {
        let shared = Arc::new(Shared {
            path,
            stopped: AtomicBool::new(false),
            listening: Mutex::new(Listening::Starting),
        });
        let spawned = thread::Builder::new().name("hd-preview".to_owned()).spawn({
            let (shared, hub) = (shared.clone(), hub.clone());
            move || {
                if let Err(why) = shared.listen(&hub) {
                    *shared.listening() = Listening::Failed(why);
                }
            }
        });
        if let Err(e) = spawned {
            *shared.listening() = Listening::Failed(e.to_string());
        }
        Self { shared, hub }
    }

    /// A one-line status.
    pub fn describe(&self) -> String {
        let path = self.shared.path.display();
        match &*self.shared.listening() {
            Listening::Starting => format!("Previews starting at {path}."),
            Listening::On(..) => format!("Previews at {path}."),
            Listening::Failed(why) => format!("Previews unavailable at {path}: {why}."),
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shared.stopped.store(true, Ordering::Release);
        self.shared.unlink();
        for client in self.hub.lock().clients.values_mut() {
            client.gone = true;
        }
        self.hub.changed.notify_all();
    }
}
