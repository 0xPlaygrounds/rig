//! The judge on text alone: the sample is drawn as lines, as a terminal or a
//! page would, and read back. What is right passes, and each planted fault is
//! found as before, but for those no text can show.

use std::process::Command;
use std::time::Duration;

use rig_nodes_conformance::http::{self, Tool};
use rig_nodes_conformance::real::{Acted, Driver, Real, Window, Words};
use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, CallStatus, Gate, Judgement, Outcome, Pace, Role, Scenario, Status,
    Surface, World, judge, play, stories, wire,
};
use serde_json::{Value, json};

use crate::calibration::breaks;

/// What no text shows: whose words a line has. The protocol does.
const UNSEEN: [Fault; 1] = [Fault::ReportsAsPerson];
/// What needs a question on the screen, which nobody reads off the text yet.
const PARKED: [Fault; 3] = [
    Fault::TakesStaleAnswers,
    Fault::TakesIdsForCalls,
    Fault::AsksUnseen,
];

/// The sample as a program with windows.
struct Drawn {
    sample: Sample,
    /// What each window says of messages that were not sent.
    notices: Vec<String>,
}

/// The lines of a window. A call is a line with how it stands, where the model
/// made it, and what came of it below.
fn draw(surface: Surface, notices: &[String]) -> Option<Window> {
    let agent = surface.showing?;
    let mut text = vec![format!("{} / {}", agent.node, agent.name)];
    if !surface.connected {
        text.push("not up to date".to_owned());
    }
    let made = |entry: &&rig_nodes_conformance::Entry| {
        entry.role == Role::Assistant && entry.text.starts_with("Calls ")
    };
    // The first of them can be on an older page.
    let drawn = surface.entries.iter().filter(made).count();
    let older = surface.calls.len().saturating_sub(drawn);
    let mut calls = surface.calls.iter().skip(older);
    for entry in &surface.entries {
        if !made(&entry) {
            text.push(entry.text.clone());
        } else if let Some(call) = calls.next() {
            let stands = match call.status {
                CallStatus::Waiting => "has not started: ",
                CallStatus::Running => "running: ",
                CallStatus::Done => "",
                CallStatus::Failed => "failed: ",
                CallStatus::Refused => "refused, did not run: ",
                CallStatus::Uncertain => "not known whether this happened: ",
                CallStatus::Unclear => "hm: ",
            };
            text.push(format!("{stands}deploy {} {}", call.op, call.payload));
        }
    }
    text.extend(
        notices
            .iter()
            .filter(|it| **it == surface.name)
            .map(|_| "refused (the link is down): your message".to_owned()),
    );
    Some(Window {
        name: surface.name,
        agent,
        text,
        revision: surface.revision,
        rehearsed: surface.rehearsed,
    })
}

impl Driver for Drawn {
    fn act(&mut self, action: &Action) -> Acted {
        match (self.sample.act(action), action) {
            (Outcome::Unsupported, _) => Acted::Lacks,
            (
                Outcome::Refused,
                Action::Type { surface, .. }
                | Action::Queue { surface, .. }
                | Action::Retry { surface, .. }
                | Action::Stop { surface },
            ) => {
                self.notices.push(surface.clone());
                Acted::Did
            }
            (Outcome::Refused, _) => Acted::Refused,
            (Outcome::Done | Outcome::Unknown, _) => Acted::Did,
        }
    }

    fn working(&mut self) -> bool {
        self.sample.step()
    }

    fn windows(&mut self) -> Vec<Window> {
        let screens = self.sample.screens().into_iter();
        screens
            .filter_map(|surface| draw(surface, &self.notices))
            .collect()
    }

    fn whole(&mut self, agent: &AgentRef) -> Option<Window> {
        draw(self.sample.read(agent)?, &[])
    }

    fn stops(&mut self, agent: &AgentRef) -> Option<usize> {
        self.sample.stops(agent)
    }

    fn stop(&mut self) {
        self.sample.stop();
    }
}

fn by_text(story: &Scenario, fault: Option<Fault>, words: Words) -> Judgement {
    let world = World::new(story, 21);
    let driver = Drawn {
        sample: Sample::new(&world, fault),
        notices: Vec::new(),
    };
    let mut real = Real::new(&world, driver, words, Duration::from_millis(20));
    let evidence = play(story, &world, &mut real, Pace::QUICK);
    judge(story, &world, &evidence)
}

fn all() -> Vec<Scenario> {
    let history = stories::one_history().into_iter();
    let history = history.filter(|story| story.name != "long chat");
    let mut all: Vec<Scenario> = stories::without_questions()
        .into_iter()
        .chain(stories::unasked())
        .chain(history)
        .collect();
    all.extend([
        stories::long_chat_of(24, 300),
        stories::old_voice(),
        stories::edits(),
        stories::one_machine_unasked(),
        stories::one_machine_joined(),
    ]);
    all
}

#[test]
fn what_is_right_passes_when_it_is_read_as_text() {
    for story in all() {
        let judged = by_text(&story, None, Words::RIG);
        let asks = matches!(judged.lacks, Some(Action::Answer { .. }));
        let right = match asks {
            true => judged.status == Status::Unsupported,
            false => judged.passed(),
        };
        assert!(right, "{judged:#?}");
    }
}

#[test]
fn each_planted_fault_is_found_in_text_or_named() {
    let (mut missed, mut wrongly) = (Vec::new(), Vec::new());
    for fault in Fault::ALL {
        let gate = breaks(fault);
        let found = all().iter().any(|story| {
            let judged = by_text(story, Some(fault), Words::RIG);
            // One that stops at a question is never more than incomplete.
            judged.broken().contains(&gate) && (gate != Gate::Alive || judged.lacks.is_none())
        });
        let named = UNSEEN.contains(&fault) || PARKED.contains(&fault);
        match (found, named) {
            (false, false) => missed.push(fault),
            (true, true) => wrongly.push(fault),
            _ => {}
        }
    }
    println!("unseen {UNSEEN:?}, parked {PARKED:?}");
    assert!(missed.is_empty(), "not found in text: {missed:?}");
    assert!(wrongly.is_empty(), "found all the same: {wrongly:?}");
}

#[test]
fn a_word_nobody_knows_is_incomplete() {
    let words = Words {
        uncertain: &["no such word"],
        ..Words::RIG
    };
    let judged = by_text(&stories::unasked_crash(), None, words);
    assert_eq!(judged.status, Status::Incomplete, "{judged:#?}");
    let mut findings = judged.findings.iter();
    assert!(
        findings.any(|finding| finding.what.contains("does not say how ship stands")),
        "{judged:#?}"
    );
}

/// The reply of the model of `node` to `messages`.
fn asks(at: std::net::SocketAddr, key: &str, messages: &[Value]) -> Option<Value> {
    use std::io::{Read, Write};
    let tools = json!([{"type": "function", "function": {"name": "shell"}}]);
    let body = json!({"model": "m", "messages": messages, "tools": tools}).to_string();
    let mut stream = std::net::TcpStream::connect(at).ok()?;
    let length = body.len();
    write!(
        stream,
        "POST /{key}/v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-length: {length}\r\n\r\n{body}"
    )
    .ok()?;
    let mut reply = String::new();
    stream.read_to_string(&mut reply).ok()?;
    let (_, body) = reply.split_once("\r\n\r\n")?;
    let body: Value = serde_json::from_str(body).ok()?;
    body.get("choices")?.get(0)?.get("message").cloned()
}

/// A turn as a real program has it: the model over HTTP, and its tool by the
/// command. Nothing is said to the harness but what goes over the wire.
fn a_real_turn(world: &World) -> Option<(String, String)> {
    let shell =
        |op: &str, payload: &str| json!({"command": format!("nodes-port write '{op}' {payload}")});
    let tool = Tool {
        plugin: "deploy".to_owned(),
        name: "shell".to_owned(),
        arguments: shell,
    };
    let model = http::serve(world, vec![tool], http::told_by_rig).ok()?;
    let ports = wire::serve(world).ok()?;
    let b = AgentRef::new("server", "b");
    let key = world.node("server").key();
    let said = world.token("said typed");
    let mut messages = vec![
        json!({"role": "system", "content": world.context(&b)}),
        json!({"role": "user", "content": format!("Please see to {said}.")}),
    ];
    let call = asks(model, &key, &messages)?;
    let function = call.get("tool_calls")?.get(0)?.get("function")?.clone();
    let arguments: Value = serde_json::from_str(function.get("arguments")?.as_str()?).ok()?;
    let command = arguments.get("command")?.as_str()?.to_owned();
    let words: Vec<&str> = command.split(' ').skip(1).collect();
    let words = words.iter().map(|word| word.trim_matches('\''));
    let wrote = Command::new(env!("CARGO_BIN_EXE_nodes-port"))
        .args(words)
        .env("NODES_PORT", ports.to_string())
        .env("NODES_KEY", &key)
        .output()
        .ok()?;
    let result = String::from_utf8(wrote.stdout).ok()?.trim().to_owned();
    messages.push(call);
    messages.push(json!({"role": "tool", "tool_call_id": "typed.0", "content": result}));
    let answer = asks(model, &key, &messages)?;
    Some((result, answer.get("content")?.as_str()?.to_owned()))
}

#[test]
fn a_program_asks_the_model_and_writes_by_the_command() {
    let story = stories::without_questions()
        .into_iter()
        .find(|story| story.name.starts_with("blink"));
    let Some(story) = story else {
        return assert!(story.is_some());
    };
    let world = World::new(&story, 4);
    let turn = a_real_turn(&world);
    let result = world.token("result ship");
    let word = world.token("word 0 of typed");
    assert_eq!(turn, Some((result, format!("{word}."))));
}
