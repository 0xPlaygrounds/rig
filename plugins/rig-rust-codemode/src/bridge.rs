//! The Rig tool calls of a running program: it connects to the socket
//! named in [`SOCKET_ENV`] once per call, sends one JSON line
//! (`{"name": ..., "args": ...}`) and reads one back
//! (`{"ok": ..., "text": ...}`). Each call goes through the `run_rust`
//! call's [`AgentCaller`], so it is gated, recorded and ended with it.

use std::collections::HashMap;
use std::fs::{self, DirBuilder};
use std::io::{self, BufRead, BufReader, ErrorKind, Write};
use std::net::Shutdown;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::{Either, Shared, select};
use rig_core::tool::ToolResult;
use rig_ecs::agent::AgentId;
use rig_ecs::caller::{AgentCaller, CallerError};
use serde::Deserialize;
use serde_json::{Value, json};

/// The variable naming the socket.
pub(crate) const SOCKET_ENV: &str = "RIG_TOOL_SOCKET";

/// How often the accepting thread looks for a connection or its end.
const ACCEPT_POLL: Duration = Duration::from_millis(5);

/// What a call answers once its run has ended.
const ENDED: &str = "the run_rust call has ended";

static SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// A socket serving one run's tool calls until this drops.
pub(crate) struct Bridge {
    dir: PathBuf,
    socket: PathBuf,
    open: Arc<Open>,
    accept: Option<JoinHandle<()>>,
}

/// What the accepting thread and the calls share with the bridge.
struct Open {
    caller: AgentCaller,
    agent: AgentId,
    cancelled: Shared<oneshot::Receiver<()>>,
    calls: Mutex<Calls>,
}

/// The connections of the calls not yet answered, so the end closes what
/// one still reads or writes. A call takes its own out when it is done.
struct Calls {
    requests: usize,
    /// Taking the sender closes admission and wakes every waiting call.
    cancel: Option<oneshot::Sender<()>>,
    streams: HashMap<RawFd, Arc<UnixStream>>,
}

impl Open {
    fn calls(&self) -> MutexGuard<'_, Calls> {
        self.calls.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A call's place among the open calls, given up when this drops: when
/// the call is answered, or its thread never started.
struct Registered {
    open: Arc<Open>,
    stream: Arc<UnixStream>,
}

impl Drop for Registered {
    fn drop(&mut self) {
        self.open.calls().streams.remove(&self.stream.as_raw_fd());
    }
}

#[derive(Deserialize)]
struct Request {
    name: String,
    args: Value,
}

impl Bridge {
    /// Serves calls as `agent` through `caller` until this drops. The
    /// socket is in a directory only this user may enter, so no one else
    /// calls tools through it.
    pub(crate) fn serve(caller: AgentCaller, agent: AgentId) -> io::Result<Self> {
        let dir = private_dir()?;
        let socket = dir.join("tools.sock");
        let (cancel, cancelled) = oneshot::channel();
        let open = Arc::new(Open {
            caller,
            agent,
            cancelled: cancelled.shared(),
            calls: Mutex::new(Calls {
                requests: 0,
                cancel: Some(cancel),
                streams: HashMap::new(),
            }),
        });
        let mut bridge = Self {
            dir,
            socket,
            open: open.clone(),
            accept: None,
        };
        let listener = UnixListener::bind(bridge.socket())?;
        listener.set_nonblocking(true)?;
        bridge.accept = Some(
            thread::Builder::new()
                .name("rig-rust-tools".into())
                .spawn(move || accept(&listener, &open))?,
        );
        Ok(bridge)
    }

    /// Stop accepting tool requests and count attempts, including calls without a reply.
    pub(crate) fn close(&self) -> usize {
        let mut calls = self.open.calls();
        drop(calls.cancel.take());
        calls.requests
    }

    /// The socket the program connects to.
    pub(crate) fn socket(&self) -> &Path {
        &self.socket
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        self.close();
        {
            let calls = self.open.calls();
            // The calls' threads end once their connections close.
            for stream in calls.streams.values() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        if let Some(accept) = self.accept.take() {
            let _ = accept.join();
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// A new directory only this user may enter, for the socket: in the temp
/// directory, or in `/tmp` where that path is too long for a socket's
/// address (104 bytes on macOS). A name someone else took is skipped.
fn private_dir() -> io::Result<PathBuf> {
    let temp = std::env::temp_dir();
    let base = if temp.as_os_str().len() > 64 {
        Path::new("/tmp")
    } else {
        temp.as_path()
    };
    loop {
        let dir = base.join(format!(
            "rig-rust-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        match DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => return Ok(dir),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
}

/// Takes connections until the bridge is done, answering each on a thread
/// of its own, so calls from several threads of the program run at once.
fn accept(listener: &UnixListener, open: &Arc<Open>) {
    while open.calls().cancel.is_some() {
        let Ok((stream, _)) = listener.accept() else {
            // Back off both when idle and on errors such as too many open files.
            thread::sleep(ACCEPT_POLL);
            continue;
        };
        if stream.set_nonblocking(false).is_err() {
            continue;
        }
        let stream = Arc::new(stream);
        {
            let mut calls = open.calls();
            if calls.cancel.is_none() {
                return;
            }
            calls.streams.insert(stream.as_raw_fd(), stream.clone());
        }
        let registered = Registered {
            open: open.clone(),
            stream,
        };
        let _ = thread::Builder::new()
            .name("rig-rust-call".into())
            .spawn(move || answer(registered));
    }
}

/// Reads one request from the registered stream and writes its answer.
fn answer(registered: Registered) {
    let mut stream = registered.stream.as_ref();
    let mut line = String::new();
    if BufReader::new(stream).read_line(&mut line).is_err() || line.is_empty() {
        return;
    }
    let (ok, text) = match serde_json::from_str::<Request>(&line) {
        Ok(request) => registered.open.call(request),
        Err(error) => (false, format!("a bad request: {error}")),
    };
    let mut reply = json!({ "ok": ok, "text": text }).to_string();
    reply.push('\n');
    let _ = stream.write_all(reply.as_bytes());
}

impl Open {
    fn call(&self, Request { name, args }: Request) -> (bool, String) {
        let mut call = Box::pin(self.caller.call_tool(self.agent.clone(), &name, args));
        // Only the first poll submits work. Serialize that poll with shutdown,
        // but never hold the lock while waiting for an answer.
        let mut calls = self.calls();
        if calls.cancel.is_none() {
            return (false, ENDED.to_owned());
        }
        calls.requests += 1;
        let answered = call.as_mut().now_or_never();
        drop(calls);
        if let Some(answered) = answered {
            return reply_of(answered);
        }
        match futures::executor::block_on(select(call, self.cancelled.clone())) {
            Either::Left((answered, _)) => reply_of(answered),
            Either::Right(_) => (false, ENDED.to_owned()),
        }
    }
}

/// Whether a call succeeded, and its text.
fn reply_of(answered: Result<ToolResult, CallerError>) -> (bool, String) {
    match answered {
        Ok(result) => (result.is_success(), result.output().render()),
        Err(error) => (false, error.to_string()),
    }
}

#[cfg(test)]
mod tests;
