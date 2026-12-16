//! The Rig tool calls of a running program: it connects to the socket
//! named in [`SOCKET_ENV`] once per call, sends one JSON line
//! (`{"name": ..., "args": ...}`) and reads one back
//! (`{"ok": ..., "text": ...}`). Each call goes through the `cargo`
//! call's [`AgentCaller`], so it is gated, recorded and ended with it.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};
use std::net::Shutdown;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use futures::FutureExt;
use futures::channel::oneshot;
use futures::future::{Either, Shared, select};
use rig_core::message::ToolResultContent;
use rig_core::tool::ToolResult;
use rig_ecs::agent::AgentId;
use rig_ecs::caller::AgentCaller;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::PrivateDir;

/// The variable naming the socket.
pub(crate) const SOCKET_ENV: &str = "RIG_TOOL_SOCKET";

/// How often the accepting thread looks for a connection or its end.
const ACCEPT_POLL: Duration = Duration::from_millis(5);

/// What a call answers once its run has ended.
const ENDED: &str = "the cargo call has ended";

/// A socket serving one run's tool calls until this drops.
pub(crate) struct Bridge {
    _dir: PrivateDir,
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

/// What the host observed by the time admission closed. No arguments or replies.
#[derive(Clone, Copy, Default)]
pub(super) struct Attempts {
    submitted: usize,
    succeeded: usize,
    unsuccessful: usize,
}

impl Attempts {
    pub(super) fn failure_note(self) -> String {
        let Self {
            submitted,
            succeeded,
            unsuccessful,
        } = self;
        if submitted == 0 {
            return String::new();
        }
        let unconfirmed = submitted - succeeded - unsuccessful;
        format!(
            "Rig tool requests attempted: {submitted}. Host results: {succeeded} successful, \
            {unsuccessful} unsuccessful, {unconfirmed} unconfirmed. Check effects before retrying.\n"
        )
    }
}

/// The connections of the calls not yet answered, so the end closes what
/// one still reads or writes. A call takes its own out when it is done.
struct Calls {
    image: Option<ToolResultContent>,
    attempts: Attempts,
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
    #[serde(default)]
    attach_image: bool,
    name: String,
    args: Value,
}

impl Bridge {
    /// Serves calls as `agent` through `caller` until this drops. The
    /// socket is in a directory only this user may enter, so no one else
    /// calls tools through it.
    pub(crate) fn serve(caller: AgentCaller, agent: AgentId) -> io::Result<Self> {
        let dir = private_dir()?;
        let socket = dir.0.join("tools.sock");
        let (cancel, cancelled) = oneshot::channel();
        let open = Arc::new(Open {
            caller,
            agent,
            cancelled: cancelled.shared(),
            calls: Mutex::new(Calls {
                image: None,
                attempts: Attempts::default(),
                cancel: Some(cancel),
                streams: HashMap::new(),
            }),
        });
        let mut bridge = Self {
            _dir: dir,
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
    pub(super) fn close(&self) -> Attempts {
        let mut calls = self.open.calls();
        drop(calls.cancel.take());
        calls.attempts
    }

    /// One image from a successful, settled tool result, never from program text.
    pub(super) fn take_image(&self) -> Option<ToolResultContent> {
        self.open.calls().image.take()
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
    }
}

/// A new directory only this user may enter, for the socket: in the temp
/// directory, or in `/tmp` where that path is too long for a socket's
/// address (104 bytes on macOS). A name someone else took is skipped.
fn private_dir() -> io::Result<PrivateDir> {
    let temp = std::env::temp_dir();
    let base = if temp.as_os_str().len() > 64 {
        Path::new("/tmp")
    } else {
        temp.as_path()
    };
    PrivateDir::new(base)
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
    let request = serde_json::from_str::<Request>(&line);
    let attach = request.as_ref().is_ok_and(|r| r.attach_image);
    let (ok, text) = match request {
        Ok(request) => registered.open.call(request),
        Err(error) => (false, format!("a bad request: {error}")),
    };
    let mut reply = json!({ "ok": ok, "text": text, "attached": attach && ok }).to_string();
    reply.push('\n');
    let _ = stream.write_all(reply.as_bytes());
}

impl Open {
    fn call(
        &self,
        Request {
            name,
            args,
            attach_image,
        }: Request,
    ) -> (bool, String) {
        if attach_image && name != "read" {
            return (false, "attach_image requires a read request".into());
        }
        let mut call = Box::pin(self.caller.call_tool(self.agent.clone(), &name, args));
        // Only the first poll submits work. Serialize that poll with shutdown,
        // but never hold the lock while waiting for an answer.
        let mut calls = self.calls();
        if calls.cancel.is_none() {
            return (false, ENDED.to_owned());
        }
        calls.attempts.submitted += 1;
        let answered = call.as_mut().now_or_never();
        drop(calls);
        let answered = match answered {
            Some(answer) => answer,
            None => match futures::executor::block_on(select(call, self.cancelled.clone())) {
                Either::Left((answer, _)) => answer,
                Either::Right(_) => return (false, ENDED.to_owned()),
            },
        };
        let result = match answered {
            Ok(result) => result,
            Err(error) => return (false, error.to_string()),
        };
        let ok = self.record(&result);
        if ok && attach_image {
            let Some(image) = result
                .output()
                .as_content()
                .iter()
                .find(|v| matches!(v, ToolResultContent::Image(_)))
            else {
                return (false, "The read returned no image.".into());
            };
            let mut calls = self.calls();
            if calls.cancel.is_none() || calls.image.is_some() {
                return (false, "Only one image per active run is supported.".into());
            }
            calls.image = Some(image.clone());
            return (true, "Image attached to the Cargo result.".into());
        }
        (ok, result.output().render())
    }

    fn record(&self, result: &ToolResult) -> bool {
        let success = result.is_success();
        let mut calls = self.calls();
        if success {
            calls.attempts.succeeded += 1;
        } else {
            calls.attempts.unsuccessful += 1;
        }
        success
    }
}

#[cfg(test)]
mod tests;
