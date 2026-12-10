//! The Rig tool calls of a running program: it connects to the socket
//! named in [`SOCKET_ENV`] once per call, sends one JSON line
//! (`{"name": ..., "args": ...}`) and reads one back
//! (`{"ok": ..., "text": ...}`). Each call goes through the `run_rust`
//! call's [`AgentCaller`], so it is gated, recorded and ended with it.

use std::collections::HashMap;
use std::fs::{self, DirBuilder};
use std::io::{self, BufRead, BufReader, ErrorKind, Write};
use std::net::Shutdown;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
    /// Dropped as the bridge ends, so every call still waiting ends.
    cancel: Option<oneshot::Sender<()>>,
    accept: Option<JoinHandle<()>>,
}

/// What the accepting thread and the calls share with the bridge.
#[derive(Default)]
struct Open {
    /// Set, under the `calls` lock, when the bridge ends.
    done: AtomicBool,
    calls: Mutex<Calls>,
}

/// The connections of the calls not yet answered, so the end closes what
/// one still reads or writes. A call takes its own out when it is done.
#[derive(Default)]
struct Calls {
    next: u64,
    streams: HashMap<u64, UnixStream>,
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
    id: u64,
}

impl Drop for Registered {
    fn drop(&mut self) {
        self.open.calls().streams.remove(&self.id);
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
        let open = Arc::new(Open::default());
        let accept = UnixListener::bind(&socket).and_then(|listener| {
            listener.set_nonblocking(true)?;
            let open = open.clone();
            let cancelled = cancelled.shared();
            thread::Builder::new()
                .name("rig-rust-tools".into())
                .spawn(move || accept(&listener, &open, &caller, &agent, &cancelled))
        });
        match accept {
            Ok(accept) => Ok(Self {
                dir,
                socket,
                open,
                cancel: Some(cancel),
                accept: Some(accept),
            }),
            Err(error) => {
                let _ = fs::remove_dir_all(&dir);
                Err(error)
            }
        }
    }

    /// The socket the program connects to.
    pub(crate) fn socket(&self) -> &Path {
        &self.socket
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        {
            // Under the lock, so no call is made once the end began: a call
            // made before it is answered by the cancellation.
            let calls = self.open.calls();
            self.open.done.store(true, Ordering::Release);
            drop(self.cancel.take());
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
fn accept(
    listener: &UnixListener,
    open: &Arc<Open>,
    caller: &AgentCaller,
    agent: &AgentId,
    cancelled: &Shared<oneshot::Receiver<()>>,
) {
    while !open.done.load(Ordering::Acquire) {
        let stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                thread::sleep(ACCEPT_POLL);
                continue;
            }
            // Such as too many open files: give it a moment.
            Err(_) => {
                thread::sleep(ACCEPT_POLL);
                continue;
            }
        };
        let kept = stream
            .set_nonblocking(false)
            .and_then(|()| stream.try_clone());
        let Ok(kept) = kept else { continue };
        let registered = {
            let mut calls = open.calls();
            // A connection that came as the bridge ended is closed with it.
            if open.done.load(Ordering::Acquire) {
                return;
            }
            let id = calls.next;
            calls.next = id.wrapping_add(1);
            calls.streams.insert(id, kept);
            Registered {
                open: open.clone(),
                id,
            }
        };
        let (open, caller, agent, cancelled) = (
            open.clone(),
            caller.clone(),
            agent.clone(),
            cancelled.clone(),
        );
        let _ = thread::Builder::new()
            .name("rig-rust-call".into())
            .spawn(move || {
                let _registered = registered;
                answer(&stream, &open, &caller, agent, cancelled);
            });
    }
}

/// Reads one request from `stream`, makes the call and writes its answer.
fn answer(
    stream: &UnixStream,
    open: &Open,
    caller: &AgentCaller,
    agent: AgentId,
    cancelled: Shared<oneshot::Receiver<()>>,
) {
    let mut line = String::new();
    if BufReader::new(stream).read_line(&mut line).is_err() || line.is_empty() {
        return;
    }
    let (ok, text) = match serde_json::from_str::<Request>(&line) {
        Ok(Request { name, args }) => {
            // The call is made, by its first poll, under the lock the end
            // takes: so either it is made before the end, and the end's
            // cancellation answers it, or it is not made at all.
            let made = {
                let _calls = open.calls();
                if open.done.load(Ordering::Acquire) {
                    None
                } else {
                    let mut call = Box::pin(caller.call_tool(agent, &name, args));
                    let answered = call.as_mut().now_or_never();
                    Some((call, answered))
                }
            };
            match made {
                None => (false, ENDED.to_owned()),
                Some((_, Some(answered))) => reply_of(answered),
                Some((call, None)) => match futures::executor::block_on(select(call, cancelled)) {
                    Either::Left((answered, _)) => reply_of(answered),
                    Either::Right(_) => (false, ENDED.to_owned()),
                },
            }
        }
        Err(error) => (false, format!("a bad request: {error}")),
    };
    let mut reply = json!({ "ok": ok, "text": text }).to_string();
    reply.push('\n');
    let _ = (&*stream).write_all(reply.as_bytes());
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
