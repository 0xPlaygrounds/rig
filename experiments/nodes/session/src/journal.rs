//! Single-writer receipts and per-agent projections for one session. Sync a
//! receipt before dispatch. An interrupted turn is uncertain, never replayed.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

use rig_nodes_transport::{Event, Op, Reject, Reply, Target};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Record {
    target: Target,
    command: Option<(String, Op)>,
    event: Event,
}

#[derive(Default)]
struct History {
    events: Vec<Event>,
    receipts: HashMap<(String, String), (Op, u64)>,
    active: Option<u64>,
    uncertain: bool,
}

impl History {
    fn insert(&mut self, record: Record) {
        let event = record.event;
        if let Some((peer, op)) = record.command
            && let Some(id) = command_id(&op)
        {
            self.receipts.insert((peer, id.to_owned()), (op, event.seq));
        }
        match event.kind.as_str() {
            "prompt" => self.active = Some(event.seq),
            "answer" | "cancelled" | "failed" => self.active = None,
            _ => {}
        }
        self.events.push(event);
    }
}

fn command_id(op: &Op) -> Option<&str> {
    match op {
        Op::Read { .. } => None,
        Op::Submit { id, .. } | Op::Approve { id, .. } | Op::Cancel { id, .. } => Some(id),
    }
}

pub(super) struct Journal {
    file: File,
    node: String,
    session: String,
    agents: HashMap<String, History>,
    poisoned: bool,
}

impl Journal {
    pub(super) fn open(path: &Path, node: String, session: String) -> io::Result<Self> {
        let file = File::options()
            .read(true)
            .append(true)
            .create(true)
            .open(path)?;
        file.try_lock()?;
        let mut this = Self {
            file,
            node,
            session,
            agents: HashMap::new(),
            poisoned: false,
        };
        let mut reader = BufReader::new(&this.file);
        let mut line = Vec::new();
        while reader.read_until(b'\n', &mut line)? != 0 {
            if !line.ends_with(b"\n") {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incomplete receipt",
                ));
            }
            let record: Record = serde_json::from_slice(&line)?;
            if record.target.node != this.node || record.target.session != this.session {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "different node or session",
                ));
            }
            let history = this.agents.entry(record.target.agent.clone()).or_default();
            if record.event.seq != history.events.len() as u64 + 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "non-contiguous history",
                ));
            }
            history.insert(record);
            line.clear();
        }
        let mut interrupted = Vec::new();
        for (agent, history) in &mut this.agents {
            if let Some(prompt) = history.active {
                history.uncertain = true;
                if history.events.last().is_none_or(|e| e.kind != "uncertain") {
                    interrupted.push((agent.clone(), prompt));
                }
            }
        }
        for (agent, prompt) in interrupted {
            this.append(
                &agent,
                None,
                "uncertain",
                serde_json::json!({"prompt":prompt}).to_string(),
            )?;
        }
        Ok(this)
    }

    pub(super) fn target(&self, agent: &str) -> Target {
        Target {
            node: self.node.clone(),
            session: self.session.clone(),
            agent: agent.to_owned(),
        }
    }

    pub(super) fn running(&self) -> bool {
        self.agents
            .values()
            .any(|h| h.active.is_some() && !h.uncertain)
    }

    pub(super) fn active(&self, agent: &str) -> Option<u64> {
        self.agents.get(agent).and_then(|h| h.active)
    }

    pub(super) fn check(
        &self,
        peer: &str,
        target: &Target,
        op: &Op,
        plugins: Vec<String>,
    ) -> Option<Reply> {
        if target.node != self.node || target.session != self.session {
            return Some(Reply::Rejected(Reject::Missing));
        }
        if self.poisoned {
            return Some(Reply::Rejected(Reject::Uncertain));
        }
        let empty = History::default();
        let h = self.agents.get(&target.agent).unwrap_or(&empty);
        let through = h.events.len() as u64;
        if let Op::Read { after } = op {
            return Some(match after {
                None => Reply::Snapshot {
                    through,
                    events: h.events.clone(),
                    plugins,
                },
                Some(n) if *n <= through => Reply::Delta {
                    through,
                    events: h.events.iter().skip(*n as usize).cloned().collect(),
                },
                _ => Reply::Rejected(Reject::Stale),
            });
        }
        if h.uncertain {
            return Some(Reply::Rejected(Reject::Uncertain));
        }
        let id = command_id(op)?;
        if id.trim().is_empty() {
            return Some(Reply::Rejected(Reject::Invalid));
        }
        h.receipts
            .get(&(peer.to_owned(), id.to_owned()))
            .map(|(prior, seq)| {
                if prior == op {
                    Reply::Accepted { through: *seq }
                } else {
                    Reply::Rejected(Reject::Conflict)
                }
            })
    }

    pub(super) fn append(
        &mut self,
        agent: &str,
        command: Option<(String, Op)>,
        kind: &str,
        text: String,
    ) -> io::Result<u64> {
        if self.poisoned {
            return Err(io::Error::other("session journal unavailable"));
        }
        let target = self.target(agent);
        let history = self.agents.entry(agent.to_owned()).or_default();
        let seq = history.events.len() as u64 + 1;
        let record = Record {
            target,
            command,
            event: Event {
                seq,
                kind: kind.to_owned(),
                text,
            },
        };
        let mut line = serde_json::to_vec(&record)?;
        line.push(b'\n');
        self.poisoned = true;
        self.file.write_all(&line)?;
        self.file.sync_all()?;
        self.poisoned = false;
        history.insert(record);
        Ok(seq)
    }
}
