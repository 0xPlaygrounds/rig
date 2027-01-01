//! Judges a node daemon by the two tests of `rig_nodes_conformance::crossing`, on real
//! processes: `rejection <ownership-start|ownership-submit|ownership-update|removal|removal-dies>`.
//! It ends with 0 if nothing is wrong, 1 if the daemon is rejected, and 3 if the run was
//! incomplete and nothing else, which passes nothing.

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use rig_nodes_conformance::crossing::{
    Broke, Cleanup, Crossing, Cut, Owner, Reply, Row, Started, Who, findings, ownership, removal,
    scenario,
};
use rig_nodes_conformance::http::{Service, Tool};
use rig_nodes_conformance::{AgentRef, CallStatus, World};
use serde_json::{Value, json};

const PATIENCE: Duration = Duration::from_secs(60);

struct Daemons {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    /// The folder of each session, and the start that is to bring it back.
    folders: BTreeMap<String, String>,
    resumes: BTreeMap<String, String>,
    made: usize,
    /// The process of an owner that stands still.
    still: BTreeMap<String, Owner>,
}

/// Ids are short and have no spaces.
fn id(words: &str) -> String {
    words.replace(' ', "-")
}

fn folder(agent: &AgentRef) -> String {
    format!("folder-{}", agent.name)
}

fn text(value: &Value, key: &str) -> String {
    let text = value.get(key).and_then(Value::as_str);
    text.unwrap_or_default().to_owned()
}

impl Daemons {
    fn new() -> Result<Self, Box<dyn Error>> {
        let mut child = Command::new("python3")
            .arg("scripts/daemon/rejection.py")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child.stdin.take().ok_or("no input")?;
        let output = BufReader::new(child.stdout.take().ok_or("no output")?);
        Ok(Self {
            child,
            input,
            output,
            folders: BTreeMap::new(),
            resumes: BTreeMap::new(),
            made: 0,
            still: BTreeMap::new(),
        })
    }

    /// Has the lab do something. What failed is said and is null.
    fn does(&mut self, what: &Value) -> Value {
        let mut line = String::new();
        let sent = writeln!(self.input, "{what}");
        let read = sent.and_then(|()| self.output.read_line(&mut line));
        let came: Value = serde_json::from_str(&line).unwrap_or_default();
        if read.is_err() || came.get("ok").is_none() {
            eprintln!("{what}: {came}");
        }
        came.get("ok").cloned().unwrap_or_default()
    }

    /// The host as the laptop knows it now.
    fn host(&mut self) -> Option<String> {
        let status = self.does(&json!({"do": "ask", "name": "alpha", "ask": {"status": true}}));
        let peers = status.get("peers")?.as_array()?;
        let host = peers.iter().find(|it| it.get(1) == Some(&json!("bravo")))?;
        Some(host.get(0)?.as_str()?.to_owned())
    }

    fn request(&mut self, session: &str, agent: &str, op: &Value) -> Option<Value> {
        let node = self.host()?;
        let call = json!({"node": node, "session": session, "agent": agent, "op": op});
        Some(json!({"call": call}))
    }

    fn calls(&mut self, who: Who, session: &str, agent: &str, op: &Value) -> Value {
        let Some(ask) = self.request(session, agent, op) else {
            return Value::Null;
        };
        let client = match who {
            Who::Page => "ask",
            Who::Terminal => "terminal",
        };
        self.does(&json!({"do": client, "name": "alpha", "ask": ask}))
    }

    fn cut(&mut self, session: &str, agent: &str, op: &Value) {
        if let Some(ask) = self.request(session, agent, op) {
            self.does(&json!({"do": "cut", "name": "alpha", "ask": ask, "after": 0.02}));
        }
    }

    fn all(&mut self, who: Who) -> Option<Vec<Value>> {
        let came = self.calls(who, "", "", &json!("Sessions"));
        came.get("Sessions")?.as_array().cloned()
    }

    fn agent(&mut self, who: Who, session: &str) -> Option<String> {
        let all = self.all(who)?;
        let it = all.iter().find(|it| text(it, "id") == session)?;
        let agent = it.get("agents")?.get(0)?;
        Some(text(agent, "agent")).filter(|agent| !agent.is_empty())
    }

    /// The session that the start `start` made, once it has an agent.
    fn ready(&mut self, who: Who, start: &str) -> Started {
        let Some(all) = self.all(who) else {
            return Started::Lost;
        };
        let it = all.iter().find(|it| text(it, "start") == start);
        let agents = it.and_then(|it| it.get("agents")?.as_array());
        match it.filter(|_| agents.is_some_and(|agents| !agents.is_empty())) {
            Some(it) => Started::Ready {
                session: text(it, "id"),
            },
            None => Started::Pending,
        }
    }

    fn say(words: &str, queue: bool, name: &str) -> Value {
        json!({"Submit": {"id": name, "text": words, "from": "person", "queue": queue}})
    }

    fn pid(&mut self, session: &str) -> Option<u32> {
        let mut owners = self.owners().into_iter();
        Some(owners.find(|owner| owner.session == session)?.pid)
    }

    fn signal(&mut self, pid: u32, signal: &str) {
        self.does(&json!({"do": "signal", "pid": pid, "signal": signal}));
    }

    fn gone(&mut self, session: &str) {
        let began = Instant::now();
        while self.pid(session).is_some() && began.elapsed() < PATIENCE {
            self.rest();
        }
    }
}

impl Crossing for Daemons {
    fn start(&mut self, who: Who, name: &str, agent: &AgentRef) -> Started {
        let (start, folder) = (id(name), folder(agent));
        let op = json!({"Start": {"id": start, "folder": folder, "resume": null}});
        let came = self.calls(who, "", "", &op);
        if came.get("Rejected").is_some() {
            return Started::Refused;
        }
        let ready = self.ready(who, &start);
        if let Started::Ready { session } = &ready {
            self.folders.insert(session.clone(), folder);
        }
        ready
    }

    fn start_cut(&mut self, _: Who, name: &str, agent: &AgentRef) -> Started {
        let op = json!({"Start": {"id": id(name), "folder": folder(agent), "resume": null}});
        self.cut("", "", &op);
        Started::Lost
    }

    fn sessions(&mut self, who: Who) -> Option<Vec<String>> {
        let all = self.all(who)?;
        Some(all.iter().map(|it| text(it, "id")).collect())
    }

    fn submit(&mut self, who: Who, session: &str, name: &str, words: &str, queue: bool) -> Reply {
        let Some(agent) = self.agent(who, session) else {
            return Reply::Lost;
        };
        let came = self.calls(who, session, &agent, &Self::say(words, queue, &id(name)));
        match (came.get("Accepted"), came.get("Rejected")) {
            // Its cursor says how far the reader may read, and need not be the same twice.
            (Some(_), _) => Reply::Accepted {
                receipt: "taken".into(),
            },
            (_, Some(why)) if why == "Conflict" => Reply::Conflict,
            (_, Some(why)) if why == "Uncertain" => Reply::Uncertain,
            (_, Some(_)) => Reply::Refused,
            _ => Reply::Lost,
        }
    }

    fn submit_cut(&mut self, who: Who, session: &str, name: &str, words: &str) -> Reply {
        if let Some(agent) = self.agent(who, session) {
            self.cut(session, &agent, &Self::say(words, false, &id(name)));
        }
        Reply::Lost
    }

    fn rows(&mut self, who: Who, session: &str) -> Option<Vec<Row>> {
        let agent = self.agent(who, session)?;
        let came = self.calls(who, session, &agent, &json!({"Read": {"after": null}}));
        let rows = came.get("Snapshot")?.get("rows")?.as_array()?;
        let row = |row: &Value| {
            let Some(call) = row.get("call").filter(|call| !call.is_null()) else {
                return Row {
                    text: text(row, "text"),
                    call: None,
                };
            };
            let status = match text(call, "status").as_str() {
                "waiting" => CallStatus::Waiting,
                "running" => CallStatus::Running,
                "done" => CallStatus::Done,
                "failed" => CallStatus::Failed,
                "refused" => CallStatus::Refused,
                "uncertain" => CallStatus::Uncertain,
                _ => CallStatus::Unclear,
            };
            Row {
                text: format!("{} {}", text(call, "arguments"), text(row, "text")),
                call: Some(status),
            }
        };
        Some(rows.iter().map(row).collect())
    }

    fn owners(&mut self) -> Vec<Owner> {
        let all = self.does(&json!({"do": "owners", "name": "bravo"}));
        serde_json::from_value(all).unwrap_or_default()
    }

    fn kill_daemon(&mut self) {
        self.does(&json!({"do": "kill", "name": "bravo"}));
    }

    fn start_daemon(&mut self) {
        self.does(&json!({"do": "start", "name": "bravo"}));
    }

    fn update_launcher(&mut self) {
        self.does(&json!({"do": "update"}));
    }

    fn kill_owner(&mut self, session: &str) {
        if let Some(pid) = self.pid(session) {
            self.signal(pid, "SIGKILL");
            self.gone(session);
        }
    }

    fn pause(&mut self, session: &str, still: bool) {
        if still {
            let owner = self.owners().into_iter().find(|it| it.session == session);
            if let Some(owner) = owner {
                self.signal(owner.pid, "SIGSTOP");
                self.still.insert(session.to_owned(), owner);
            }
        } else if let Some(owner) = self.still.remove(session) {
            self.signal(owner.pid, "SIGCONT");
        }
    }

    fn stop(&mut self, session: &str) {
        let all = self.all(Who::Page).unwrap_or_default();
        let it = all.iter().find(|it| text(it, "id") == session);
        let incarnation = it.map(|it| text(it, "incarnation")).unwrap_or_default();
        self.made += 1;
        let op = json!({"Stop": {"id": format!("stop-{}", self.made), "incarnation": incarnation}});
        self.calls(Who::Page, session, "", &op);
        self.gone(session);
    }

    fn resume(&mut self, who: Who, session: &str) -> Started {
        self.made += 1;
        let new = format!("again-{}", self.made);
        let start = self
            .resumes
            .entry(session.to_owned())
            .or_insert(new)
            .clone();
        let folder = self.folders.get(session).cloned().unwrap_or_default();
        let op = json!({"Start": {"id": start, "folder": folder, "resume": session}});
        self.calls(who, "", "", &op);
        let ready = self.ready(who, &start);
        if matches!(ready, Started::Ready { .. }) {
            self.resumes.remove(session);
        }
        ready
    }

    fn unpair(&mut self, dies: bool) -> Cleanup {
        let ask = json!({"do": "unpair", "name": "bravo", "peer": "alpha", "dies": dies});
        let came = self.does(&ask);
        match (came.get("died"), came.get("removed")) {
            (Some(_), _) => Cleanup::Lost,
            // It says that the machine is fenced, and not that its words are gone.
            (_, Some(_)) => Cleanup::Outstanding,
            _ => Cleanup::Failed,
        }
    }

    fn pair(&mut self) {
        self.does(&json!({"do": "pair"}));
    }

    fn rest(&mut self) {
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn run() -> Result<ExitCode, Box<dyn Error>> {
    let test = std::env::args().nth(1).ok_or("which test?")?;
    let world = World::new(&scenario(), 7);
    let service = Service::start(&world, vec![Tool::shell("deploy")])?;
    let lab = std::env::var("LAB")?;
    let api = service.model_url("server");
    let model = api.strip_suffix("/v1").ok_or("the model has no /v1")?;
    let mut env: BTreeMap<&str, String> = service.environment("server").into();
    env.insert("OLLAMA_API_BASE_URL", model.to_owned());
    env.insert("PATH", format!("{lab}/port:{}", std::env::var("PATH")?));
    let agents = ["b1", "b2"].map(|name| AgentRef::new("server", name));
    let folders = agents.map(|agent| (folder(&agent), world.context(&agent)));
    let folders: BTreeMap<String, String> = folders.into();
    let mut it = Daemons::new()?;
    it.does(&json!({"do": "setup", "machines": {
        "alpha": {"env": {}, "folders": {}},
        "bravo": {"env": env, "folders": folders},
    }}));
    let record = match test.as_str() {
        "ownership-start" => ownership(&world, &mut it, Cut::Start, PATIENCE),
        "ownership-submit" => ownership(&world, &mut it, Cut::Submit, PATIENCE),
        "ownership-update" => ownership(&world, &mut it, Cut::Update, PATIENCE),
        "removal" => removal(&world, &mut it, false, PATIENCE),
        "removal-dies" => removal(&world, &mut it, true, PATIENCE),
        _ => return Err("there is no such test".into()),
    };
    drop(it.input);
    it.child.wait()?;
    std::fs::write(format!("{lab}/{test}.json"), serde_json::to_vec(&record)?)?;
    let found = findings(&world, &record);
    println!("{}", json!({"test": test, "found": found}));
    let incomplete = |(broke, _): &(Broke, String)| *broke == Broke::Incomplete;
    Ok(match (found.is_empty(), found.iter().all(incomplete)) {
        (true, _) => ExitCode::SUCCESS,
        (false, true) => ExitCode::from(3),
        (false, false) => ExitCode::FAILURE,
    })
}

fn main() -> ExitCode {
    run().unwrap_or_else(|why| {
        eprintln!("{why}");
        ExitCode::from(2)
    })
}
