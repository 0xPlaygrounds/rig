//! One reader per stream. Only events and replies cross the frame boundary.

use super::{Caller, Event, Job, Work, service::Request};
use rig_harness::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, Permissions};
use std::io;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::{UnixListener, UnixStream, unix::OwnedReadHalf};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::task::JoinSet;
use tokio::time::{Instant, sleep_until, timeout, timeout_at};

#[cfg(test)]
mod tests;

const RESPONSE_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone)]
struct Inbox(UnboundedSender<Event>, Wake);

impl Inbox {
    fn post(&self, event: Event) {
        if self.0.send(event).is_ok() {
            self.1.wake();
        }
    }
}

pub(super) async fn run(
    path: PathBuf,
    mut jobs: UnboundedReceiver<Work>,
    events: UnboundedSender<Event>,
    wake: Wake,
) {
    let inbox = Inbox(events, wake);
    let mut tasks = JoinSet::new();
    let service = inbox.clone();
    let control = path.join("control.sock");
    tasks.spawn(async move {
        if let Err(error) = serve(path, &service).await {
            service.post(Event::Notice(Notice::error(
                None,
                format!("Not serving remote agents: {error}"),
            )));
        }
    });
    let mut peers = HashMap::<String, UnboundedSender<Job>>::new();
    let (tx, mut lists) = unbounded_channel();
    loop {
        let job = tokio::select! {
            item = jobs.recv() => match item {
                None => return,
                Some(Work::Ask(job)) => job,
                Some(Work::Peers(agent)) => {
                    tasks.spawn(list_peers(agent, control.clone(), tx.clone(), inbox.clone()));
                    continue;
                }
            },
            Some(job) = lists.recv() => job,
            Some(_) = tasks.join_next() => {
                peers.retain(|_, queue| !queue.is_closed());
                continue;
            },
        };
        // A numbered roster belongs to the live service stream, not just the
        // enrolled machine. Never dial a replacement for a listed address.
        let job = match peers.get(&job.peer) {
            Some(sender) => match sender.send(job) {
                Ok(()) => continue,
                Err(error) => error.0,
            },
            None => job,
        };
        let peer = job.peer.clone();
        if peer.contains('/') {
            let error = io::Error::other(format!(
                "{peer}: address expired; list agents again before sending"
            ));
            inbox.post(Event::Answer(job.caller, Err(error)));
            continue;
        }
        let address = format!("{peer}/{}", uuid::Uuid::new_v4().simple());
        let (sender, rx) = unbounded_channel();
        let _ = sender.send(job);
        peers.insert(address.clone(), sender.clone());
        peers.insert(peer.clone(), sender);
        tasks.spawn(client(control.clone(), peer, address, rx, inbox.clone()));
    }
}

async fn serve(path: PathBuf, inbox: &Inbox) -> io::Result<()> {
    let services = path.join("services");
    fs::DirBuilder::new()
        .mode(0o700)
        .recursive(true)
        .create(&services)?;
    fs::set_permissions(&services, Permissions::from_mode(0o700))?;
    let path = services.join("agents.sock");
    // Serialize stale-socket recovery as well as bind. Never unlink a live listener.
    let lock = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(services.join("agents.lock"))?;
    lock.try_lock()
        .map_err(|_| io::Error::other("Another Rig holds agents.sock for this home"))?;
    if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_socket()) {
        match UnixStream::connect(&path).await {
            Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => fs::remove_file(&path)?,
            Err(err) => return Err(err),
            Ok(_) => {
                return Err(io::Error::other(
                    "Another Rig holds agents.sock for this home",
                ));
            }
        }
    }
    let listener = UnixListener::bind(&path)?;
    fs::set_permissions(&path, Permissions::from_mode(0o600))?;
    let mut streams = JoinSet::new();
    loop {
        tokio::select! {
            incoming = listener.accept() => {
                let (stream, _) = incoming?;
                streams.spawn(connection(stream, inbox.clone()));
            }
            Some(_) = streams.join_next() => (),
        }
    }
}

const REPLY_WINDOW: usize = 128;

// Also release unanswered routes if the service task is cancelled.
struct OnDisconnect<'a>(&'a Inbox, &'a tokio::sync::mpsc::Sender<Value>);

impl Drop for OnDisconnect<'_> {
    fn drop(&mut self) {
        if self.1.capacity() < REPLY_WINDOW {
            self.0.post(Event::Request(Request::Closed(self.1.clone())));
        }
    }
}

async fn connection(stream: UnixStream, inbox: Inbox) -> io::Result<()> {
    let (read, mut write) = stream.into_split();
    let mut lines = BufReader::new(read).lines();
    // A request owns a slot until its receipt reaches the writer. A send
    // needs another for its eventual report, even if the turn never finishes.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Value>(REPLY_WINDOW);
    let _cleanup = OnDisconnect(&inbox, &tx);
    let requests = async {
        while let Some(line) = lines.next_line().await? {
            let request = Request::call(serde_json::from_str(&line)?, &tx).await?;
            inbox.post(Event::Request(request));
        }
        Ok(())
    };
    let replies = async {
        while let Some(reply) = rx.recv().await {
            let line = format!("{reply}\n");
            timeout(RESPONSE_TIMEOUT, write.write_all(line.as_bytes())).await??;
        }
        Ok(())
    };
    tokio::select! {
        result = requests => result,
        result = replies => result,
    }
}

async fn read(lines: &mut Lines<BufReader<OwnedReadHalf>>) -> io::Result<Value> {
    let line = lines
        .next_line()
        .await?
        .ok_or_else(|| io::Error::other("Link closed"))?;
    Ok(serde_json::from_str(&line)?)
}

// rig-link counts the newline in its header limit. Agent messages use a separate protocol.
const CONTROL_LIMIT: usize = 65_536;

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Control<'a> {
    Peers {},
    Whoami {},
    Open { peer: &'a str, service: &'a str },
}

async fn control(
    path: &Path,
    request: Control<'_>,
) -> io::Result<(
    Value,
    BufReader<OwnedReadHalf>,
    tokio::net::unix::OwnedWriteHalf,
)> {
    timeout(RESPONSE_TIMEOUT, async {
        // Serialize into a fixed slice so even JSON escaping cannot exceed the budget.
        let mut line = vec![0; CONTROL_LIMIT];
        let (mut space, _) = line.split_at_mut(CONTROL_LIMIT - 1);
        serde_json::to_writer(&mut space, &request).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "oversized control request")
        })?;
        let used = CONTROL_LIMIT - 1 - space.len();
        line.truncate(used);
        line.push(b'\n');
        let (read_half, mut write) = UnixStream::connect(path).await?.into_split();
        write.write_all(&line).await?;

        line.clear();
        let mut reader = BufReader::new(read_half);
        (&mut reader)
            .take(CONTROL_LIMIT as u64)
            .read_until(b'\n', &mut line)
            .await?;
        if line.pop() != Some(b'\n') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated or oversized control reply",
            ));
        }
        let response: Value = serde_json::from_slice(&line)?;
        if let Some(error) = response.get("error").and_then(Value::as_str) {
            return Err(io::Error::other(error.to_owned()));
        }
        Ok((response, reader, write))
    })
    .await?
}

async fn list_peers(agent: Entity, path: PathBuf, jobs: UnboundedSender<Job>, inbox: Inbox) {
    let caller = Caller { agent, call: None };
    let result = control(&path, Control::Peers {}).await;
    let (value, ..) = match result {
        Ok(result) => result,
        Err(error) => {
            inbox.post(Event::Answer(caller, Err(error)));
            return;
        }
    };
    let mut found = false;
    for peer in value
        .get("peers")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(alias) = peer.get("alias").and_then(Value::as_str) {
            found = true;
            let _ = jobs.send(Job {
                caller,
                peer: alias.to_owned(),
                send: None,
            });
        }
    }
    if !found {
        inbox.post(Event::Notice(Notice::info(agent, "No linked peers.")));
    }
}

async fn identity(path: &Path) -> String {
    let alias = control(path, Control::Whoami {})
        .await
        .ok()
        .and_then(|(v, ..)| v.get("alias")?.as_str().map(str::to_owned));
    alias
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("HOSTNAME").ok().filter(|s| !s.is_empty()))
        .or_else(|| {
            fs::read_to_string("/etc/hostname")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "remote".into())
}

#[derive(Deserialize)]
struct Report {
    request: String,
    from: u64,
    name: String,
    text: String,
}

#[derive(Default)]
struct Outstanding {
    address: String,
    last_id: u64,
    // Equal response budgets put deadlines in issuance order, even with out-of-order replies.
    pending: BTreeMap<u64, (Instant, Caller)>,
    reports: HashMap<String, Entity>,
}

impl Outstanding {
    fn issue(&mut self, caller: Caller, now: Instant) -> (u64, Instant) {
        self.last_id += 1;
        let deadline = now + RESPONSE_TIMEOUT;
        self.pending.insert(self.last_id, (deadline, caller));
        (self.last_id, deadline)
    }

    fn expire(&mut self, now: Instant, peer: &str, inbox: &Inbox) -> Option<Instant> {
        while let Some(entry) = self.pending.first_entry() {
            let (deadline, caller) = *entry.get();
            if deadline > now {
                return Some(deadline);
            }
            entry.remove();
            let advice = match caller.call {
                Some(_) => "Delivery unknown; check before resending.",
                None => "If you sent a message, check delivery before retrying.",
            };
            let error = io::Error::new(
                io::ErrorKind::TimedOut,
                format!("{peer}: response timed out. {advice}"),
            );
            inbox.post(Event::Answer(caller, Err(error)));
        }
        None
    }

    // Keep reading and expiring earlier requests even during a backpressured write.
    async fn drive<F: Future>(
        &mut self,
        peer: &str,
        lines: &mut Lines<BufReader<OwnedReadHalf>>,
        inbox: &Inbox,
        work: F,
    ) -> io::Result<F::Output> {
        tokio::pin!(work);
        loop {
            let deadline = self.expire(Instant::now(), peer, inbox);
            tokio::select! {
                result = &mut work => return Ok(result),
                response = read(lines) => {
                    self.expire(Instant::now(), peer, inbox);
                    self.reply(peer, response?, inbox)?;
                }
                _ = async {
                    match deadline {
                        Some(at) => sleep_until(at).await,
                        None => std::future::pending().await,
                    }
                } => (),
            }
        }
    }

    fn reply(&mut self, peer: &str, line: Value, inbox: &Inbox) -> io::Result<()> {
        if let Some(value) = line.get("report") {
            let Report {
                request,
                from,
                name,
                text,
            } = Report::deserialize(value)?;
            if let Some(agent) = self.reports.remove(&request) {
                let author =
                    Author::agent(format!("{peer}:{from}"), Some(RequestId(request.clone())))
                        .titled(format!("{peer} agent {from} ({name}), report {request}"));
                // The kernel ignores empty messages, but even a non-text answer owes a wake.
                let text = if text.trim().is_empty() {
                    "The remote agent ended its turn without text.".to_owned()
                } else {
                    text
                };
                let message = Deliver::new(agent, text, DeliveryMode::Steer)
                    .with_author(author)
                    .literal();
                inbox.post(Event::Message(message));
            }
            return Ok(());
        }
        let id = line
            .get("id")
            .and_then(Value::as_u64)
            .filter(|id| (1..=self.last_id).contains(id))
            .ok_or_else(|| io::Error::other("Unknown response ID"))?;
        // A late or duplicate receipt owes neither another answer nor a new report route.
        let Some(&(_, caller)) = self.pending.get(&id) else {
            return Ok(());
        };
        let result = if let Some(error) = line.get("error").and_then(Value::as_str) {
            Err(io::Error::other(format!("{peer}: {error}")))
        } else if let Some(agents) = line.get("agents") {
            match caller.call {
                Some(reply) if reply.addressed => {
                    Ok(json!({"peer": self.address, "agents": agents}).to_string())
                }
                Some(_) => Ok(format!("{peer}: {agents}")),
                None => super::service::listing(&self.address, agents),
            }
        } else if let Some(request) = line.get("request").and_then(Value::as_str)
            && line.get("sent") == Some(&Value::Bool(true))
        {
            // If two receipts claim one report, neither route is trustworthy.
            // Leave both obligations intact for disconnect cleanup.
            let std::collections::hash_map::Entry::Vacant(route) =
                self.reports.entry(request.to_owned())
            else {
                return Err(io::Error::other("duplicate outstanding report ID"));
            };
            route.insert(caller.agent);
            Ok(format!("Sent to {peer}. Request: {request}"))
        } else {
            Err(io::Error::other("Invalid agents response"))
        };
        self.pending.remove(&id);
        inbox.post(Event::Answer(caller, result));
        Ok(())
    }
}

async fn client(
    path: PathBuf,
    peer: String,
    address: String,
    mut jobs: UnboundedReceiver<Job>,
    inbox: Inbox,
) {
    let mut requests = Outstanding {
        address,
        ..Default::default()
    };
    let result = exchange(&path, &peer, &mut jobs, &inbox, &mut requests).await;
    jobs.close();
    let Err(error) = result else {
        return;
    };
    let fail = |caller| {
        inbox.post(Event::Answer(
            caller,
            Err(io::Error::other(format!("{peer}: {error}"))),
        ));
    };
    for (_, caller) in requests.pending.into_values() {
        fail(caller);
    }
    // A sender can have reserved a slot before close without publishing
    // the job yet. Only recv(None) proves that every admitted job is out.
    while let Some(job) = jobs.recv().await {
        fail(job.caller);
    }
    for (request, agent) in requests.reports {
        let text = format!("Link to {peer} broke. Report {request} was lost: {error}");
        let note = Deliver::new(agent, text, DeliveryMode::Inform)
            .with_author(Author::plugin("remote-agents"));
        inbox.post(Event::Message(note));
    }
}

async fn exchange(
    path: &Path,
    peer: &str,
    jobs: &mut UnboundedReceiver<Job>,
    inbox: &Inbox,
    requests: &mut Outstanding,
) -> io::Result<()> {
    let from = identity(path).await;
    let request = Control::Open {
        peer,
        service: "agents",
    };
    let (response, reader, mut write) = control(path, request).await?;
    if response.get("ok") != Some(&Value::Bool(true)) {
        return Err(io::Error::other("Link refused"));
    }
    let mut lines = reader.lines();
    while let Some(job) = requests.drive(peer, &mut lines, inbox, jobs.recv()).await? {
        let (id, deadline) = requests.issue(job.caller, Instant::now());
        let request = match job.send {
            Some((to, text)) => json!({"id":id,"send":{"to":to,"text":text,"from":from}}),
            None => json!({"id":id,"list":{}}),
        };
        let frame = format!("{request}\n");
        let send = write.write_all(frame.as_bytes());
        let written = timeout_at(deadline, requests.drive(peer, &mut lines, inbox, send)).await?;
        written??;
    }
    Ok(())
}
