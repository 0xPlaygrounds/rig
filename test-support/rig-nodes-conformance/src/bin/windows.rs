//! Runs one public story against real terminals in the disposable CI lab.

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

use rig_nodes_conformance::http::{MODEL, Service, Tool};
use rig_nodes_conformance::real::{Acted, Driver, Window, Words, play_on, saved_stops};
use rig_nodes_conformance::{
    Action, AgentRef, CallStatus, Evidence, Fault, Gate, Pace, Scenario, Step, Until, What, World,
    judge, stories,
};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

struct Terminals {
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

fn abort(reason: impl std::fmt::Display) -> ! {
    eprintln!("driver failure: {reason}");
    std::process::exit(2)
}

impl Terminals {
    fn new() -> Result<Self, Box<dyn Error>> {
        let mut child = Command::new("python3")
            .arg("scripts/nodes-e2e/driver.py")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child.stdin.take().ok_or("no driver stdin")?;
        let output = BufReader::new(child.stdout.take().ok_or("no driver stdout")?);
        Ok(Self {
            child,
            input,
            output,
        })
    }

    fn request<T: DeserializeOwned>(
        &mut self,
        request: Value,
    ) -> Result<Response<T>, Box<dyn Error>> {
        writeln!(self.input, "{request}")?;
        let mut line = String::new();
        self.output.read_line(&mut line)?;
        Ok(serde_json::from_str(&line)?)
    }

    // Observations have no failure variant. Abort instead of inventing a screen or idle state.
    fn observe<T: DeserializeOwned>(&mut self, request: Value) -> T {
        match self.request(request) {
            Ok(Response::Ok(value)) => value,
            Ok(Response::Unsupported(why) | Response::Failed(why)) => abort(why),
            Err(error) => abort(error),
        }
    }
}

impl Driver for Terminals {
    fn act(&mut self, action: &Action) -> Acted {
        match self.request::<()>(json!({"op":"act", "action":action})) {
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
        self.observe(json!({"op":"at_work"}))
    }

    fn windows(&mut self) -> Vec<Window> {
        self.observe(json!({"op":"windows"}))
    }

    fn whole(&mut self, agent: &AgentRef) -> Option<Window> {
        self.observe(json!({"op":"whole", "agent":agent}))
    }

    fn stops(&mut self, agent: &AgentRef) -> Option<usize> {
        let path: Option<String> = self.observe(json!({"op":"session", "node":agent.node}));
        saved_stops(Path::new(&path?))
    }

    fn stop(&mut self) {
        if let Err(error) = writeln!(self.input, "{}", json!({"op":"stop"})) {
            abort(error);
        }
        assert!(matches!(self.child.wait(), Ok(status) if status.success()));
    }
}

fn held(phase: &str) -> Result<Scenario, Box<dyn Error>> {
    let crash = phase != "detach";
    let mut story = stories::one_machine_joined();
    story.name = if crash { "local crash" } else { "local detach" }.into();
    story.exchanges.remove("aside");
    let agent = story.agents().next().ok_or("no local agent")?.clone();
    let node = agent.node.clone();
    let surface = String::from("window");
    let op = String::from("ship");
    story.steps.truncate(4);
    story.steps.extend([
        Step::Arm {
            op: op.clone(),
            fault: if phase == "before" {
                Fault::HoldBefore
            } else {
                Fault::HoldAfter
            },
        },
        Step::Do(Action::Type {
            surface: surface.clone(),
            text: "long".into(),
        }),
        Step::Wait(Until::Arrived { op: op.clone() }),
    ]);
    let status = if phase == "after" {
        story
            .exchanges
            .get_mut("long")
            .ok_or("no long exchange")?
            .words = 1;
        story.steps.extend([
            Step::Release { op: op.clone() },
            Step::Wait(Until::Answered {
                exchange: "long".into(),
            }),
            Step::Do(Action::Crash { node: node.clone() }),
            Step::Do(Action::Restart { node }),
        ]);
        CallStatus::Done
    } else if crash {
        story.steps.extend([
            Step::Do(Action::Crash { node: node.clone() }),
            Step::Release { op: op.clone() },
            Step::Do(Action::Restart { node }),
        ]);
        CallStatus::Uncertain
    } else {
        story.steps.extend([
            Step::Do(Action::CloseSurface {
                surface: surface.clone(),
            }),
            Step::Release { op: op.clone() },
            Step::Settle,
            Step::Do(Action::OpenSurface {
                surface: surface.clone(),
                node,
            }),
            Step::Do(Action::Watch { surface, agent }),
        ]);
        CallStatus::Done
    };
    story.steps.push(Step::Wait(Until::Shown { op, status }));
    Ok(story)
}

// Same hold and same request as the public restart case, but revoke before
// the crash. Pair again only after restoring the original server session.
fn removed_before_restart() -> Result<Scenario, Box<dyn Error>> {
    let mut story = stories::removed_after_restart();
    story.name = "removed before a restart".into();
    let at = story
        .steps
        .iter()
        .position(|step| matches!(step, Step::Do(Action::Unpair { .. })))
        .ok_or("no unpair")?;
    let unpair = story.steps.remove(at);
    let crash = story
        .steps
        .iter()
        .position(|step| matches!(step, Step::Do(Action::Crash { .. })))
        .ok_or("no crash")?;
    story.steps.insert(crash, unpair);
    Ok(story)
}

// Corrupt copies only. Each control must trip its own gate on a clean real run.
fn controls(story: &Scenario, world: &World, clean: &Evidence) -> Result<(), Box<dyn Error>> {
    let require = |bad: Evidence, gate: Gate, reason: &str| -> Result<(), Box<dyn Error>> {
        let verdict = judge(story, world, &bad);
        let finding = verdict
            .findings
            .iter()
            .find(|f| f.gate == gate && f.what.contains(reason))
            .ok_or_else(|| format!("missed {reason}: {verdict:?}"))?;
        println!("CAUGHT {gate:?}: {}", finding.what);
        Ok(())
    };
    let mut duplicate = clean.clone();
    let at = duplicate
        .0
        .iter()
        .position(|f| matches!(f.what, What::Applied { .. }))
        .ok_or("no write")?;
    let effect = duplicate.0.get(at).ok_or("no effect")?.clone();
    duplicate.0.insert(at, effect);
    require(duplicate, Gate::Once, "applied again")?;

    let mut missed = clean.clone();
    let word = world.token("word 0 of fresh");
    for fact in &mut missed.0 {
        if let What::Seen(screens) = &mut fact.what {
            for screen in screens.iter_mut().filter(|s| s.name == "slate") {
                screen.entries.retain(|e| !e.text.contains(&word));
                screen.visible.retain(|line| !line.contains(&word));
            }
        }
    }
    require(missed, Gate::Alive, "slate is live without fresh")?;

    let mut stale = clean.clone();
    let request = stale
        .0
        .iter_mut()
        .rev()
        .find_map(|fact| match &mut fact.what {
            What::Asked { request, .. } => Some(request),
            _ => None,
        })
        .ok_or("no model request")?;
    let mut body: Value = serde_json::from_str(&request.raw)?;
    body.get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or("no messages")?
        .push(json!({"role":"user", "content":world.token("said late")}));
    request.raw = serde_json::to_string(&body)?;
    require(
        stale,
        Gate::Input,
        "late was done, and the machine it came from was removed",
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let story = match std::env::args().nth(1).as_deref() {
        Some(phase @ ("before" | "crash" | "after" | "detach")) => held(phase)?,
        Some("history") => stories::typed_at_the_machine(),
        Some("joined") => stories::joined(),
        Some("reported") => stories::reported(),
        Some("compacted") => stories::compacted(),
        Some("removed" | "controls") => stories::removed(),
        Some("repaired") => removed_before_restart()?,
        Some("blink") => stories::without_questions()
            .into_iter()
            .find(|s| s.name == "blink, no questions")
            .ok_or("missing blink")?,
        _ => {
            return Err(
                "expected controls, before, after, detach, crash, blink, history, joined, reported, compacted, removed or repaired".into(),
            );
        }
    };
    // In removal cases the queued exchange must never reach the model or tool.
    let expected = story
        .exchanges
        .iter()
        .filter(|(id, _)| id.as_str() != "late")
        .map(|(_, e)| e.calls.len())
        .sum::<usize>();
    let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
    let world = World::new(&story, 1);
    println!("world epoch seconds: {:.6}", epoch.as_secs_f64());
    let service = Service::start(
        &world,
        vec![Tool::shell("deploy"), Tool::idle("notes", "read")],
    )?;
    let mut nodes = BTreeMap::new();
    for (node, _) in story.nodes() {
        let agent = story.agents().find(|agent| agent.node == node);
        let context = agent.map(|it| world.context(it)).unwrap_or_default();
        // Ollama appends /v1 to the daemon URL for chat completions.
        let api = service.model_url(node);
        let daemon = api.strip_suffix("/v1").ok_or("missing v1 endpoint")?;
        let mut env = BTreeMap::from([
            ("OLLAMA_API_BASE_URL", daemon.to_owned()),
            ("NODES_SECRET", world.secret(node)),
        ]);
        if agent.is_some_and(|it| world.granted(it).iter().any(|tool| tool == "deploy")) {
            env.extend(service.environment(node));
            env.insert(
                "PATH",
                format!("{}/port:{}", std::env::var("LAB")?, std::env::var("PATH")?),
            );
        }
        nodes.insert(
            node,
            json!({"env":env, "model":format!("ollama/{MODEL}"), "context":context}),
        );
    }
    let mut driver = Terminals::new()?;
    driver.observe::<()>(json!({"op":"setup", "nodes":nodes}));
    let limits = (Words::RIG, Duration::from_secs(30));
    let (judged, evidence) = play_on(&story, &world, driver, limits, Pace::REAL);
    let lab = std::env::var("LAB")?;
    std::fs::write(
        Path::new(&lab).join("evidence.json"),
        serde_json::to_vec(&evidence)?,
    )?;
    println!("{}", serde_json::to_string(&judged)?);
    let mut arrivals = 0;
    let mut effects = 0;
    let mut last = BTreeMap::new();
    for fact in &evidence.0 {
        match &fact.what {
            What::Seen(windows) => {
                for window in windows {
                    last.insert(&window.name, window);
                }
                continue;
            }
            What::Arrived { .. } => arrivals += 1,
            What::Applied { .. } => effects += 1,
            What::Helped { agent, .. } => {
                println!("{}us helper model called for {agent}", fact.at);
                continue;
            }
            What::Asked { agent, request } => {
                println!("{}us tools for {agent}: {:?}", fact.at, request.tools);
                continue;
            }
            What::Read { .. } => continue,
            _ => {}
        }
        println!("{}us {:?}", fact.at, fact.what);
    }
    for (name, window) in last {
        println!("last {name}:\n{}", window.visible.join("\n").trim());
    }
    println!("arrivals={arrivals} effects={effects}");
    if !judged.passed() || arrivals != expected || effects != expected {
        return Err("story did not pass".into());
    }
    if std::env::args().nth(1).as_deref() == Some("controls") {
        controls(&story, &world, &evidence)?;
    }
    Ok(())
}
