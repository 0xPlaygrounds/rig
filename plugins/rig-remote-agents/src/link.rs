//! One reader per stream. Only events and replies cross the frame boundary.

use super::{Caller, Event, Job, Work, service::Request};
use rig_harness::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::{self, File, Permissions};
use std::io;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};
use std::path::{Path, PathBuf};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::{UnixListener, UnixStream, unix::OwnedReadHalf};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::task::JoinSet;
use tokio::time::timeout;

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
        let peer = job.peer.clone();
        let job = match peers.get(&peer) {
            Some(sender) => match sender.send(job) {
                Ok(()) => continue,
                Err(error) => error.0,
            },
            None => job,
        };
        let (sender, rx) = unbounded_channel();
        let _ = sender.send(job);
        peers.insert(peer.clone(), sender);
        tasks.spawn(client(control.clone(), peer, rx, inbox.clone()));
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

async fn connection(stream: UnixStream, inbox: Inbox) -> io::Result<()> {
    let (read, mut write) = stream.into_split();
    let mut lines = BufReader::new(read).lines();
    let (tx, mut rx) = unbounded_channel::<Value>();
    loop {
        tokio::select! {
            line = lines.next_line() => {
                let Some(line) = line? else { return Ok(()); };
                let request = Request(serde_json::from_str(&line)?, tx.clone());
                inbox.post(Event::Request(request));
            }
            Some(reply) = rx.recv() => write.write_all(format!("{reply}\n").as_bytes()).await?,
        }
    }
}

async fn read(lines: &mut Lines<BufReader<OwnedReadHalf>>) -> io::Result<Value> {
    let line = lines
        .next_line()
        .await?
        .ok_or_else(|| io::Error::other("Link closed"))?;
    Ok(serde_json::from_str(&line)?)
}

async fn control(
    path: &Path,
    request: Value,
) -> io::Result<(
    Value,
    Lines<BufReader<OwnedReadHalf>>,
    tokio::net::unix::OwnedWriteHalf,
)> {
    timeout(Duration::from_secs(10), async {
        let (read_half, mut write) = UnixStream::connect(path).await?.into_split();
        write.write_all(format!("{request}\n").as_bytes()).await?;
        let mut lines = BufReader::new(read_half).lines();
        let response = read(&mut lines).await?;
        if let Some(error) = response.get("error").and_then(Value::as_str) {
            return Err(io::Error::other(error.to_owned()));
        }
        Ok((response, lines, write))
    })
    .await?
}

async fn list_peers(agent: Entity, path: PathBuf, jobs: UnboundedSender<Job>, inbox: Inbox) {
    let caller = Caller { agent, call: None };
    let result = control(&path, json!({"peers":{}})).await;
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
    let alias = control(path, json!({"whoami":{}}))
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
    pending: HashMap<u64, Caller>,
    reports: HashMap<String, Entity>,
}

impl Outstanding {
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
        let Some(caller) = line
            .get("id")
            .and_then(Value::as_u64)
            .and_then(|id| self.pending.remove(&id))
        else {
            return Err(io::Error::other("Unknown response ID"));
        };
        let result = if let Some(error) = line.get("error").and_then(Value::as_str) {
            Err(io::Error::other(format!("{peer}: {error}")))
        } else if let Some(agents) = line.get("agents") {
            Ok(format!("{peer}: {agents}"))
        } else if let Some(request) = line.get("request").and_then(Value::as_str)
            && line.get("sent") == Some(&Value::Bool(true))
        {
            self.reports.insert(request.to_owned(), caller.agent);
            Ok(format!("Sent to {peer}. Request: {request}"))
        } else {
            Err(io::Error::other("Invalid agents response"))
        };
        inbox.post(Event::Answer(caller, result));
        Ok(())
    }
}

async fn client(path: PathBuf, peer: String, mut jobs: UnboundedReceiver<Job>, inbox: Inbox) {
    let mut requests = Outstanding::default();
    let result = exchange(&path, &peer, &mut jobs, &inbox, &mut requests).await;
    jobs.close();
    let Err(error) = result else {
        return;
    };
    for caller in requests.pending.into_values().chain(std::iter::from_fn(|| {
        jobs.try_recv().ok().map(|j| j.caller)
    })) {
        inbox.post(Event::Answer(
            caller,
            Err(io::Error::other(format!("{peer}: {error}"))),
        ));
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
    let (response, mut lines, mut write) =
        control(path, json!({"open":{"peer":peer,"service":"agents"}})).await?;
    if response.get("ok") != Some(&Value::Bool(true)) {
        return Err(io::Error::other("Link refused"));
    }
    let mut id = 0;
    loop {
        tokio::select! {
            response = read(&mut lines) => requests.reply(peer, response?, inbox)?,
            next = jobs.recv() => {
                let Some(job) = next else { return Ok(()); };
                id += 1;
                let request = match job.send {
                    Some((to, text)) => json!({"id":id,"send":{"to":to,"text":text,"from":from}}),
                    None => json!({"id":id,"list":{}}),
                };
                requests.pending.insert(id, job.caller);
                timeout(Duration::from_secs(10), write.write_all(format!("{request}\n").as_bytes())).await??;
            }
        }
    }
}
