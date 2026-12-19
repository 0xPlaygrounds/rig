//! The bridge is disposable. Only a user action may create or resume an
//! owner. A transport retry always targets an existing identity.

#![expect(
    clippy::disallowed_methods,
    reason = "the presentation process owns its private bridges, not a session's tool ledger"
)]

use crossbeam_channel::{Receiver, Sender, bounded};
use rig_harness::prelude::Wake;
use rig_mux::wire::{self, Request, Update};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, BufReader, Read};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct Address {
    pub host: String,
    pub environment: String,
    pub session: String,
}

#[derive(Clone)]
pub(crate) struct Route {
    pub name: String,
    pub environment: String,
    pub directory: String,
    pub launcher: String,
    pub remote: Option<Remote>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Remote {
    pub ssh: String,
    pub environment: String,
    pub directory: String,
    pub launcher: String,
    pub home: String,
    pub source: Option<String>,
}

fn quote(word: &str) -> String {
    format!("'{}'", word.replace('\'', "'\\''"))
}

impl Route {
    fn command(&self, action: &str, session: Option<&str>) -> Command {
        let mut args = vec!["mux"];
        if !self.environment.is_empty() {
            args.extend(["--environment", &self.environment]);
        }
        args.push(action);
        if let Some(id) = session {
            args.push(id);
        } else if action == "new" {
            args.push(&self.directory);
        }
        if let Some(remote) = &self.remote {
            let mut words = vec!["env".to_owned(), format!("RIG_HOME={}", remote.home)];
            if let Some(src) = &remote.source {
                words.push(format!("RIG_SOURCE={src}"));
            }
            words.push(remote.launcher.clone());
            words.extend(args.into_iter().map(str::to_owned));
            let line = words.iter().map(|w| quote(w)).collect::<Vec<_>>().join(" ");
            let mut command = Command::new("ssh");
            command.args([
                "-T",
                "-oBatchMode=yes",
                "-oConnectTimeout=10",
                "-oStrictHostKeyChecking=yes",
                "--",
                &remote.ssh,
                &line,
            ]);
            command
        } else {
            let mut command = Command::new(&self.launcher);
            command
                .args(args)
                .env_remove("RIG_RUN")
                .env_remove("RIG_CLIENT_HANDOFF")
                .env_remove("RIG_MUX_LAUNCHER");
            command
        }
    }

    pub fn list(&self) -> io::Result<(String, Vec<(String, String)>)> {
        let result = self.command("list", None).stdin(Stdio::null()).output()?;
        if !result.status.success() {
            return Err(io::Error::other(format!("session list: {}", result.status)));
        }
        let text = std::str::from_utf8(&result.stdout).map_err(io::Error::other)?;
        let mut lines = text.lines();
        let (_, environment) = header(lines.next().unwrap_or_default(), self)?;
        let rows = lines
            .filter_map(|line| {
                let mut fields = line.split('\t');
                let status = fields.next()?;
                let id = fields.next()?;
                let directory = fields.next()?;
                let name = fields.next()?;
                Some((id.to_owned(), format!("{status} {name} {directory}")))
            })
            .collect();
        Ok((environment, rows))
    }
}

fn header(line: &str, route: &Route) -> io::Result<(String, String)> {
    let fields = line.trim_end_matches('\n').split('\t').collect::<Vec<_>>();
    match fields.as_slice() {
        ["rig-mux", "1", id, _, environment]
            if !environment.is_empty()
                && (route.remote.is_none() && route.environment.is_empty()
                    || route.environment == *environment) =>
        {
            Ok((id.to_string(), environment.to_string()))
        }
        _ => Err(io::Error::other("wrong environment or bridge version")),
    }
}

pub(crate) enum Event {
    Opened(Address),
    Update(Update),
    Offline(String),
}

pub(crate) struct Link {
    pub events: Receiver<Event>,
    pub submit: Sender<Request>,
    child: Arc<Mutex<Option<Child>>>,
}

impl Drop for Link {
    fn drop(&mut self) {
        if let Ok(mut child) = self.child.lock()
            && let Some(child) = child.as_mut()
        {
            let _ = child.kill();
        }
    }
}

fn bridge(
    route: Route,
    action: &str,
    id: Option<String>,
    send: &impl Fn(Event) -> io::Result<()>,
    receive: Receiver<Request>,
    process: &Mutex<Option<Child>>,
) -> io::Result<()> {
    let mut child = route
        .command(action, id.as_deref())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let missing = || io::Error::other("bridge pipe missing");
    let mut input = child.stdin.take().ok_or_else(missing)?;
    let mut output = BufReader::new(child.stdout.take().ok_or_else(missing)?);
    *process.lock().map_err(|_| missing())? = Some(child);
    let mut line = String::new();
    output.by_ref().take(16384).read_line(&mut line)?;
    let (session, environment) = header(&line, &route)?;
    if action == "bridge" && id.as_ref().is_some_and(|wanted| *wanted != session) {
        return Err(io::Error::other("session identity mismatch"));
    }
    wire::write(
        &mut input,
        &Request::Subscribe {
            version: wire::VERSION,
            session: session.clone(),
        },
    )?;
    send(Event::Opened(Address {
        host: route.name,
        environment,
        session: session.clone(),
    }))?;
    let first = wire::read::<Update>(&mut output)?;
    if !matches!(&first, Update::Welcome {session:id,version,capabilities,..}
        if *id == session && (wire::MIN_VERSION..=wire::VERSION).contains(version)
            && wire::CAPABILITIES.iter().all(|need|capabilities.iter().any(|c|c==need)))
    {
        return Err(io::Error::other("incompatible session protocol"));
    }
    send(Event::Update(first))?;
    std::thread::Builder::new()
        .name("mux-send".into())
        .spawn(move || {
            for request in receive {
                if wire::write(&mut input, &request).is_err() {
                    break;
                }
            }
        })?;
    loop {
        send(Event::Update(wire::read_update(&mut output)?))?;
    }
}

impl Link {
    pub fn open(route: Route, action: &'static str, id: Option<String>, wake: Wake) -> Self {
        let (tx, events) = bounded(32);
        let (submit, receive) = bounded(32);
        let child = Arc::new(Mutex::new(None));
        let process = child.clone();
        let _ = std::thread::Builder::new()
            .name("mux-receive".into())
            .spawn(move || {
                let send = |event| {
                    tx.send_timeout(event, Duration::from_secs(5))
                        .map_err(|_| io::Error::other("client stalled"))?;
                    wake.wake();
                    Ok(())
                };
                let result = bridge(route, action, id, &send, receive, &process);
                if let Ok(mut proc) = process.lock()
                    && let Some(mut child) = proc.take()
                {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                if let Err(e) = result {
                    let _ = send(Event::Offline(e.to_string()));
                }
            });
        Self {
            events,
            submit,
            child,
        }
    }
}

#[cfg(test)]
pub(super) fn channels() -> (Link, Sender<Event>, Receiver<Request>) {
    let (incoming, events) = bounded(16);
    let (submit, requests) = bounded(16);
    (
        Link {
            events,
            submit,
            child: Default::default(),
        },
        incoming,
        requests,
    )
}

#[cfg(test)]
mod tests;
