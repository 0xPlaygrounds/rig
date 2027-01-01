//! Single-writer receipts and per-agent projections for one session. Sync a
//! receipt before dispatch. An interrupted turn is uncertain, never replayed.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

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
    /// The tool calls of the active turn that may be running: the id each
    /// start was recorded under, and its tool.
    running: Vec<(String, String)>,
    /// The turns a restart cut short. Their commands stay uncertain.
    cut: Vec<RangeInclusive<u64>>,
}

/// What a `started` or `tool_result` event says of its call.
#[derive(Deserialize)]
struct Mark {
    run: Option<String>,
    tool: String,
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
            "uncertain" => {
                let prompt = self.active.take();
                self.cut.extend(prompt.map(|prompt| prompt..=event.seq));
            }
            "started" | "tool_result" => {
                if let Ok(Mark {
                    run: Some(run),
                    tool,
                }) = serde_json::from_str(&event.text)
                {
                    self.running.retain(|(known, _)| *known != run);
                    if event.kind == "started" {
                        self.running.push((run, tool));
                    }
                }
            }
            _ => {}
        }
        if self.active.is_none() {
            self.running.clear();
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
    /// The agents whose turn this opening found cut short, each with the
    /// tools of the calls that may have run.
    pub(super) interrupted: Vec<(String, Vec<String>)>,
    /// Whether this opening dropped an unfinished last record.
    pub(super) dropped: bool,
}

/// Where the unfinished records dropped from the journal at `path` are kept,
/// one to a line.
pub(super) fn torn(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".torn");
    name.into()
}

/// Makes the names in the directory of `path` outlive a power cut.
fn sync_names(path: &Path) -> io::Result<()> {
    if cfg!(unix) {
        let parent = path.parent().filter(|dir| !dir.as_os_str().is_empty());
        File::open(parent.unwrap_or(Path::new(".")))?.sync_all()?;
    }
    Ok(())
}

impl Journal {
    /// Opens it, or begins it. A last record without its newline is moved to
    /// [`torn`]: each record is synced whole before anything acts on it, so
    /// nothing acted on that one. Any other damage is refused, with nothing
    /// changed.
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
            interrupted: Vec::new(),
            dropped: false,
        };
        let mut whole = 0;
        let mut reader = BufReader::new(&this.file);
        let mut line = Vec::new();
        while reader.read_until(b'\n', &mut line)? != 0 {
            if !line.ends_with(b"\n") {
                break;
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
            whole += line.len() as u64;
            line.clear();
        }
        if !line.is_empty() {
            let kept = torn(path);
            let mut side = File::options().append(true).create(true).open(&kept)?;
            line.push(b'\n');
            side.write_all(&line)?;
            side.sync_all()?;
            sync_names(&kept)?;
            this.file.set_len(whole)?;
            this.dropped = true;
        }
        this.file.sync_all()?;
        sync_names(path)?;
        let interrupted: Vec<_> = this
            .agents
            .iter()
            .filter_map(|(agent, history)| {
                let (runs, tools): (Vec<_>, Vec<_>) = history.running.iter().cloned().unzip();
                Some((agent.clone(), history.active?, runs, tools))
            })
            .collect();
        for (agent, prompt, runs, tools) in interrupted {
            let text = serde_json::json!({"prompt": prompt, "runs": runs, "tools": tools});
            this.append(&agent, None, "uncertain", text.to_string())?;
            this.interrupted.push((agent, tools));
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
        self.agents.values().any(|h| h.active.is_some())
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
        let id = command_id(op)?;
        if id.trim().is_empty() {
            return Some(Reply::Rejected(Reject::Invalid));
        }
        h.receipts
            .get(&(peer.to_owned(), id.to_owned()))
            .map(|(prior, seq)| {
                if prior != op {
                    Reply::Rejected(Reject::Conflict)
                } else if h.cut.iter().any(|turn| turn.contains(seq)) {
                    Reply::Rejected(Reject::Uncertain)
                } else {
                    Reply::Accepted { through: *seq }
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
