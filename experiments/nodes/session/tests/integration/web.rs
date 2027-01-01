//! A window drawn by the editable page of `experiments/nodes/web`, in a real
//! browser. What it shows is read off the page. Who said a line is taken from
//! the events it was told, as the page writes no roles.

use anyhow::{Context, Result, bail, ensure};
use rig_nodes_conformance::{AgentRef, Entry, Outcome, Role, Surface};
use rig_nodes_transport::{Event, Op, Reject, Reply, Request, Target};
use serde_json::{Map, Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

/// A rehearsal plays every trace in a browser of its own.
const PATIENCE: Duration = Duration::from_secs(120);

pub(super) struct Web {
    child: Child,
    input: Option<ChildStdin>,
    lines: Receiver<Value>,
    asked: u64,
    agents: Vec<(AgentRef, Target)>,
    /// The shipped page, which every edit changes.
    files: Map<String, Value>,
    /// The digest of each version that was tried, and its revision.
    tried: Vec<(String, u64)>,
    /// What the page was told of the agent it shows.
    events: Vec<Event>,
    live: bool,
    /// What came of the last message the page sent.
    sent: Option<Outcome>,
}

fn home() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../web")
}

fn text<'a>(value: &'a Value, field: &str) -> Result<&'a str> {
    let text = value.get(field).and_then(Value::as_str);
    text.with_context(|| format!("no {field} in {value}"))
}

impl Web {
    /// Opens the shipped page for `agents`, at `shown`. Needs Node.js, the
    /// dependencies of the page's package, and Chrome.
    pub(super) fn open(
        agents: &[(AgentRef, Target)],
        shown: Option<&AgentRef>,
        send: impl Fn(Request) -> Option<Reply>,
    ) -> Result<Self> {
        let mut files = Map::new();
        for name in ["index.html", "style.css", "app.js"] {
            let file = std::fs::read_to_string(home().join("ui").join(name))?;
            files.insert(name.to_owned(), file.into());
        }
        let mut child = Command::new("node")
            .args(["serve.js", "chrome"])
            .current_dir(home())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child.stdin.take();
        let output = child.stdout.take().context("no output")?;
        let (send_line, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines().map_while(|line| line.ok()) {
                let Ok(line) = serde_json::from_str(&line) else {
                    break;
                };
                if send_line.send(line).is_err() {
                    break;
                }
            }
        });
        let mut web = Self {
            child,
            input,
            lines,
            asked: 0,
            agents: agents.to_vec(),
            files,
            tried: Vec::new(),
            events: Vec::new(),
            live: false,
            sent: None,
        };
        let grants = web.agents.iter().map(|(agent, target)| {
            json!({"target": target, "node": agent.node, "name": agent.name, "write": true})
        });
        let first = json!({"grants": grants.collect::<Vec<_>>(), "files": web.files});
        web.ask(first, &send)?;
        web.note(0, &send)?;
        if let Some(agent) = shown {
            web.show(agent, &send)?;
        }
        Ok(web)
    }

    fn tell(&mut self, line: &Value) -> Result<()> {
        let input = self.input.as_mut().context("the page is closed")?;
        writeln!(input, "{line}")?;
        Ok(input.flush()?)
    }

    /// Has the client do `act`, and is its network meanwhile.
    fn ask(&mut self, mut act: Value, send: &impl Fn(Request) -> Option<Reply>) -> Result<Value> {
        self.asked += 1;
        let (id, began) = (self.asked, Instant::now());
        act.as_object_mut()
            .context("no act")?
            .insert("id".to_owned(), id.into());
        self.tell(&act)?;
        loop {
            let left = PATIENCE.checked_sub(began.elapsed());
            let mut line = self.lines.recv_timeout(left.context("it took too long")?)?;
            if let Some(call) = line.get("call").cloned() {
                let request = json!({"target": line["target"].take(), "op": line["op"].take()});
                let answer = match self.forward(serde_json::from_value(request)?, send) {
                    Some(reply) => json!({"reply": call, "value": reply}),
                    None => json!({"reply": call, "lost": true}),
                };
                self.tell(&answer)?;
            } else if line.get("id") == Some(&id.into()) {
                if let Some(error) = line.get("error") {
                    bail!("{error}");
                }
                return Ok(line["value"].take());
            }
        }
    }

    fn forward(
        &mut self,
        request: Request,
        send: &impl Fn(Request) -> Option<Reply>,
    ) -> Option<Reply> {
        let submits = matches!(request.op, Op::Submit { .. });
        let reads = matches!(request.op, Op::Read { .. });
        let reply = send(request);
        if submits {
            self.sent = Some(match &reply {
                Some(Reply::Accepted { .. }) => Outcome::Done,
                Some(Reply::Rejected(reject)) if *reject != Reject::Uncertain => Outcome::Refused,
                _ => Outcome::Unknown,
            });
        }
        if reads {
            self.live = match &reply {
                Some(Reply::Snapshot { events, .. }) => {
                    self.events.clone_from(events);
                    true
                }
                Some(Reply::Delta { events, .. }) => {
                    self.events.extend(events.iter().cloned());
                    true
                }
                _ => false,
            };
        }
        reply
    }

    /// Remembers the version tried last as `revision`. Whether it is shown.
    fn note(&mut self, revision: u64, send: &impl Fn(Request) -> Option<Reply>) -> Result<bool> {
        let evidence = self.ask(json!({"do": "evidence"}), send)?;
        let last = evidence.as_array().and_then(|all| all.last());
        let last = last.context("nothing was tried")?;
        self.tried
            .push((text(last, "digest")?.to_owned(), revision));
        Ok(last.get("shown") == Some(&true.into()))
    }

    pub(super) fn show(
        &mut self,
        agent: &AgentRef,
        send: impl Fn(Request) -> Option<Reply>,
    ) -> Result<()> {
        let at = self.agents.iter().position(|(known, _)| known == agent);
        let at = at.context("the page was not given this agent")?;
        self.events.clear();
        self.live = false;
        self.ask(json!({"do": "show", "key": format!("k{}", at + 1)}), &send)?;
        Ok(())
    }

    /// Offers the shipped page with a change, a `broken` one if so. Returns
    /// why it was refused.
    pub(super) fn edit(
        &mut self,
        revision: u64,
        broken: bool,
        send: impl Fn(Request) -> Option<Reply>,
    ) -> Result<Option<String>> {
        let (name, change) = match broken {
            true => ("app.js", "null.x"),
            false => ("style.css", "body { background: #fff; color: #222; }"),
        };
        let mut files = self.files.clone();
        let file = files.get(name).and_then(Value::as_str).context("no file")?;
        let file = format!("{file}\n/* view {revision} */\n{change}\n");
        files.insert(name.to_owned(), file.into());
        let why = self.ask(json!({"do": "offer", "files": files}), &send)?;
        let shown = self.note(revision, &send)?;
        ensure!(shown == why.is_null(), "{why}, and shown: {shown}");
        Ok((!shown).then(|| why.as_str().map_or(why.to_string(), str::to_owned)))
    }

    pub(super) fn go_back(&mut self, send: impl Fn(Request) -> Option<Reply>) -> Result<()> {
        self.ask(json!({"do": "goBack"}), &send)?;
        Ok(())
    }

    /// Types `words` into the page and sends them, as a person does.
    pub(super) fn say(&mut self, words: &str, send: impl Fn(Request) -> Option<Reply>) -> Outcome {
        self.sent = None;
        if let Err(error) = self.ask(json!({"do": "write", "text": words}), &send) {
            eprintln!("The page took no text: {error}");
            return Outcome::Refused;
        }
        let mut did = self.ask(json!({"do": "enter"}), &send);
        let began = Instant::now();
        while did.is_ok() && self.sent.is_none() && began.elapsed() < Duration::from_secs(5) {
            did = self.ask(json!({"do": "step"}), &send);
        }
        // What the page has not sent by now it may still send.
        self.sent.unwrap_or(Outcome::Unknown)
    }

    /// Lets the page catch up, and reads it into `view`.
    pub(super) fn paint(
        &mut self,
        view: &mut Surface,
        send: impl Fn(Request) -> Option<Reply>,
    ) -> Result<()> {
        self.ask(json!({"do": "step"}), &send)?;
        let screen = self.ask(json!({"do": "screen"}), &send)?;
        let digest = text(&screen, "digest")?;
        let version = self.tried.iter().rev().find(|(tried, _)| tried == digest);
        view.revision = version.context("it shows what was never tried")?.1;
        view.rehearsed = self.tried.iter().map(|(_, revision)| *revision).collect();
        view.calls.clear();
        view.questions.clear();
        view.entries.clear();
        view.connected = self.live;
        let rows = screen.get("laid").and_then(Value::as_array);
        let mut rows = rows.into_iter().flatten().filter_map(Value::as_str);
        for event in &self.events {
            let role = match event.kind.as_str() {
                "prompt" => Role::User,
                "answer" => Role::Assistant,
                _ => continue,
            };
            // In their order, each from a row of its own.
            if rows.any(|row| row == event.text.trim()) {
                let text = event.text.clone();
                view.entries.push(Entry { role, text });
            }
        }
        Ok(())
    }
}

impl Drop for Web {
    /// Without its input it ends, and its browser with it.
    fn drop(&mut self) {
        let _ = self.ask(json!({"do": "close"}), &|_| None);
        self.input = None;
        let began = Instant::now();
        while matches!(self.child.try_wait(), Ok(None)) && began.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
