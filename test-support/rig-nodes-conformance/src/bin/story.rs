//! `story <file> <number> <driver>..` plays one scenario of a file on real
//! programs, which the program `<driver>` works, and `story public <file>` writes
//! the public ones to a file. It ends with 0 if it passed, 1 if it did not, 2 if
//! the driver failed, and 3 if it needs the person's answer and was not started.
//!
//! The driver gets a request on a line of its input and answers on a line of its
//! output, as `scripts/nodes-e2e/driver.py` does. `LAB` is a folder for
//! `evidence.json`, with `nodes-port` in `port/`.

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitCode, Stdio};
use std::time::Duration;

use rig_nodes_conformance::http::{MODEL, Service, Tool};
use rig_nodes_conformance::real::{Acted, Driver, Window, Words, play_on, saved_stops};
use rig_nodes_conformance::{Action, AgentRef, Evidence, Pace, Scenario, Step, What, World, files};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

/// How long a window may take to show what came of an action.
const PATIENCE: Duration = Duration::from_secs(30);

/// Why it ended without having passed.
#[derive(Clone, Copy)]
enum Ends {
    Wrong = 1,
    DriverFailed = 2,
    NotStarted = 3,
}

/// A driver that is a program.
struct Lines {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Response<T> {
    Ok(T),
    Unsupported(String),
    Failed(String),
}

/// An observation that failed is no empty screen, so nothing can go on.
fn abort(why: impl std::fmt::Display) -> ! {
    eprintln!("driver failure: {why}");
    std::process::exit(Ends::DriverFailed as i32)
}

impl Lines {
    fn new(command: &[String]) -> Result<Self, Box<dyn Error>> {
        let (program, args) = command.split_first().ok_or("no driver is given")?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child.stdin.take().ok_or("the driver has no input")?;
        let output = BufReader::new(child.stdout.take().ok_or("the driver has no output")?);
        Ok(Self {
            child,
            input,
            output,
        })
    }

    fn request<T: DeserializeOwned>(
        &mut self,
        request: &Value,
    ) -> Result<Response<T>, Box<dyn Error>> {
        writeln!(self.input, "{request}")?;
        let mut line = String::new();
        self.output.read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    }

    fn observe<T: DeserializeOwned>(&mut self, request: &Value) -> T {
        match self.request(request) {
            Ok(Response::Ok(value)) => value,
            Ok(Response::Unsupported(why) | Response::Failed(why)) => abort(why),
            Err(error) => abort(error),
        }
    }
}

impl Driver for Lines {
    fn act(&mut self, action: &Action) -> Acted {
        match self.request::<()>(&json!({"op": "act", "action": action})) {
            Ok(Response::Ok(())) => Acted::Did,
            Ok(Response::Unsupported(why)) => Acted::Lacks(why),
            Ok(Response::Failed(why)) => Acted::Failed(why),
            Err(error) => Acted::Failed(error.to_string()),
        }
    }

    fn working(&mut self) -> bool {
        self.at_work() != Some(0)
    }

    fn at_work(&mut self) -> Option<usize> {
        self.observe(&json!({"op": "at_work"}))
    }

    fn windows(&mut self) -> Vec<Window> {
        self.observe(&json!({"op": "windows"}))
    }

    fn whole(&mut self, agent: &AgentRef) -> Option<Window> {
        self.observe(&json!({"op": "whole", "agent": agent}))
    }

    fn voice(&mut self) -> Vec<String> {
        self.observe(&json!({"op": "voice"}))
    }

    fn stops(&mut self, agent: &AgentRef) -> Option<usize> {
        let path: Option<String> = self.observe(&json!({"op": "session", "node": agent.node}));
        saved_stops(Path::new(&path?))
    }

    fn stop(&mut self) {
        if let Err(error) = writeln!(self.input, "{}", json!({"op": "stop"})) {
            abort(error);
        }
        if !matches!(self.child.wait(), Ok(status) if status.success()) {
            abort("it did not end well");
        }
    }
}

/// The machine whose person speaks: the first that has a screen.
fn speaks(story: &Scenario) -> Option<&str> {
    let mut steps = story.steps.iter();
    let voice = |step: &Step| matches!(step, Step::Do(Action::Companion { .. }));
    if !steps.clone().any(voice) {
        return None;
    }
    steps.find_map(|step| match step {
        Step::Do(Action::StartNode {
            node,
            headless: false,
            ..
        }) => Some(node.as_str()),
        _ => None,
    })
}

/// What each machine gets: its environment, its model, what its agent alone
/// knows, and where the speech services of the person's machine are.
fn machines(
    story: &Scenario,
    world: &World,
    service: &Service,
    lab: &str,
) -> Result<Value, Box<dyn Error>> {
    let mut nodes = BTreeMap::new();
    for (node, _) in story.nodes() {
        let agent = story.agents().find(|agent| agent.node == node);
        let context = agent.map(|it| world.context(it)).unwrap_or_default();
        // Rig puts `/v1` behind the address of Ollama itself.
        let api = service.model_url(node);
        let daemon = api.strip_suffix("/v1").ok_or("the model has no /v1")?;
        let mut env = BTreeMap::from([
            ("OLLAMA_API_BASE_URL", daemon.to_owned()),
            ("NODES_SECRET", world.secret(node)),
        ]);
        if agent.is_some_and(|it| world.granted(it).iter().any(|tool| tool == "deploy")) {
            env.extend(service.environment(node));
            let path = format!("{lab}/port:{}", std::env::var("PATH")?);
            env.insert("PATH", path);
        }
        let speech = (speaks(story) == Some(node)).then(|| service.speech_url(node));
        let model = format!("ollama/{MODEL}");
        let machine = json!({"env": env, "model": model, "context": context, "speech": speech});
        nodes.insert(node, machine);
    }
    Ok(json!({"op": "setup", "nodes": nodes}))
}

fn driver_failed(evidence: &Evidence) -> bool {
    let mut facts = evidence.0.iter();
    facts.any(
        |fact| matches!(&fact.what, What::Restless { why } if why.starts_with("the driver failed")),
    )
}

fn run() -> Result<Option<Ends>, Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (file, number, driver) = match args.as_slice() {
        [public, file] if public == "public" => {
            let all = files::public();
            for (number, story) in all.iter().enumerate() {
                println!("{number} {}", story.name);
            }
            std::fs::write(file, serde_json::to_vec_pretty(&all)?)?;
            return Ok(None);
        }
        [file, number, driver @ ..] => (PathBuf::from(file), number, driver),
        _ => return Err("usage: story <file> <number> <driver>.. | story public <file>".into()),
    };
    let all = files::read(&file)?;
    let story = all.get(number.parse::<usize>()?);
    let story = story.ok_or("the file has no scenario of that number")?;
    if files::asks(story) {
        println!("{}", json!({"number": number, "result": "not started"}));
        return Ok(Some(Ends::NotStarted));
    }
    let lab = std::env::var("LAB")?;
    let world = World::new(story, files::SEED);
    let tools = vec![Tool::shell("deploy"), Tool::idle("notes", "read")];
    let service = Service::start(&world, tools)?;
    let mut driver = Lines::new(driver)?;
    driver.observe::<()>(&machines(story, &world, &service, &lab)?);
    let (judged, evidence) = play_on(story, &world, driver, (Words::RIG, PATIENCE), Pace::REAL);
    let to = Path::new(&lab).join("evidence.json");
    std::fs::write(to, serde_json::to_vec(&evidence)?)?;
    let failed = driver_failed(&evidence);
    let result = match failed {
        true => json!("driver failed"),
        false => json!(judged.status),
    };
    println!(
        "{}",
        json!({"number": number, "result": result, "judged": judged})
    );
    Ok(match (failed, judged.passed()) {
        (true, _) => Some(Ends::DriverFailed),
        (false, false) => Some(Ends::Wrong),
        (false, true) => None,
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(ends)) => ExitCode::from(ends as u8),
        Err(why) => {
            eprintln!("{why}");
            ExitCode::from(Ends::DriverFailed as u8)
        }
    }
}
