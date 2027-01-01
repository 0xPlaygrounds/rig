//! The judge on text alone: the sample is drawn as lines, as a terminal or a
//! page would, and read back. What is right passes, and each planted fault is
//! found as before, but for those no text can show.

use std::process::Command;
use std::time::Duration;

use rig_nodes_conformance::http::{Service, Tool};
use rig_nodes_conformance::real::{Acted, Driver, Window, Words, play_on, saved_stops};
use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, CallStatus, Gate, Judgement, ModelReply, Outcome, Pace, Role, Said,
    Scenario, Status, Step, Surface, World, stories,
};
use serde_json::{Value, json};

use crate::calibration::breaks;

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
    world: World,
    /// Whether it counts who is at work, and how many more than there are.
    counts: Option<usize>,
    /// How many looks a window elsewhere takes to have what is so after a crash.
    /// Half of them it does not know of the crash.
    lag: usize,
    /// The looks left, and the windows as they were.
    late: (usize, Vec<Window>),
}

impl Drawn {
    /// What the model says for `agent` to a request with `raw` in it and `typed`
    /// by the person.
    fn asks(&self, agent: &AgentRef, raw: &str, typed: &str) -> Option<String> {
        let typed = Said {
            role: Role::User,
            call: None,
            text: typed.to_owned(),
            status: None,
        };
        match self.world.node(&agent.node).help(raw, &[typed])? {
            ModelReply::Say { words } => Some(words.join(" ")),
            ModelReply::Calls(_) | ModelReply::Fails => None,
            ModelReply::Call { op, tool, .. } => (tool == "task").then_some(op),
        }
    }

    /// What a helper of `agent` reports that the person had it start by `typed`.
    fn helper(&self, agent: &AgentRef, typed: &str) -> Option<String> {
        let prompt = self.asks(agent, "", typed)?;
        self.asks(agent, "", &prompt)
    }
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
            if entry.role == Role::Report {
                text.push("⤶ agent below".to_owned());
            }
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
        // The sample has no helper and no way to ask for a summary. So the
        // driver asks the model as they do, and gives it what comes back.
        let own = match action {
            Action::Report { agent, text } => Some(Action::Report {
                agent: agent.clone(),
                text: self.helper(agent, text).unwrap_or_default(),
            }),
            Action::Compact { agent, .. } => Some(Action::Compact {
                agent: agent.clone(),
                text: self
                    .asks(agent, "You are a context summarization assistant.", "")
                    .unwrap_or_default(),
            }),
            _ => None,
        };
        if matches!(action, Action::Crash { .. } | Action::PowerCut { .. }) {
            self.late = (self.lag, self.windows());
        }
        let action = own.as_ref().unwrap_or(action);
        match (self.sample.act(action), action) {
            (Outcome::Unsupported, _) => Acted::Lacks("no such thing".to_owned()),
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

    fn at_work(&mut self) -> Option<usize> {
        let more = self.counts?;
        // It moves only when it is asked, and is not at rest while it does.
        let moved = if self.sample.step() { 1_000 } else { 0 };
        Some(self.sample.at_work() + more + moved)
    }

    fn windows(&mut self) -> Vec<Window> {
        let screens = self.sample.screens().into_iter();
        let mut windows: Vec<Window> = screens
            .filter_map(|surface| draw(surface, &self.notices))
            .collect();
        let (left, was) = &mut self.late;
        if *left > 0 {
            *left -= 1;
            for window in &mut windows {
                let Some(old) = was.iter().find(|old| old.name == window.name) else {
                    continue;
                };
                window.text.clone_from(&old.text);
                if *left < self.lag / 2 {
                    window.text.push("not up to date".to_owned());
                }
            }
        }
        windows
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
    counting(story, fault, words, None)
}

fn counting(
    story: &Scenario,
    fault: Option<Fault>,
    words: Words,
    counts: Option<usize>,
) -> Judgement {
    late(story, fault, words, (counts, 0), Duration::from_millis(20))
}

fn late(
    story: &Scenario,
    fault: Option<Fault>,
    words: Words,
    (counts, lag): (Option<usize>, usize),
    patience: Duration,
) -> Judgement {
    let world = World::new(story, 21);
    let driver = Drawn {
        sample: Sample::new(&world, fault),
        notices: Vec::new(),
        world: world.clone(),
        counts,
        lag,
        late: (0, Vec::new()),
    };
    play_on(story, &world, driver, (words, patience), Pace::QUICK).0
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
    let mut wrong = Vec::new();
    for story in all() {
        let judged = by_text(&story, None, Words::RIG);
        let asks = matches!(judged.lacks, Some(Action::Answer { .. }));
        let right = match asks {
            true => judged.status == Status::Unsupported,
            false => judged.passed(),
        };
        if !right {
            wrong.push((judged.scenario, judged.status, judged.findings));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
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
        let named = PARKED.contains(&fault);
        match (found, named) {
            (false, false) => missed.push(fault),
            (true, true) => wrongly.push(fault),
            _ => {}
        }
    }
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

/// An agent whose call the harness holds is at work all the time, as Rig rightly
/// says. The run rests all the same, and not when one more is at work.
#[test]
fn a_held_call_is_no_unrest_and_another_agent_at_work_is() {
    let mut stories = stories::without_questions();
    stories.extend([
        stories::waited(),
        stories::joined(),
        stories::one_machine_joined(),
    ]);
    let held = |story: &&Scenario| {
        let mut steps = story.steps.iter();
        steps.any(|step| matches!(step, Step::Release { .. }))
    };
    let stories: Vec<&Scenario> = stories.iter().filter(held).collect();
    assert!(stories.len() > 3, "{stories:#?}");
    for story in stories {
        let right = counting(story, None, Words::RIG, Some(0));
        assert!(right.passed(), "{right:#?}");
        let busy = counting(story, None, Words::RIG, Some(1));
        assert_eq!(busy.status, Status::Incomplete, "{busy:#?}");
        let mut findings = busy.findings.iter();
        assert!(
            findings.any(|finding| finding.what.contains("always had more to do")),
            "{busy:#?}"
        );
    }
}

/// After a crash a window elsewhere is as it was for a while, then says that it
/// is old, and then has what is so. One that stays as it was is found.
#[test]
fn a_window_may_take_a_while_to_know_its_link_and_not_for_ever() {
    for story in [stories::unasked_crash(), stories::removed_after_restart()] {
        let patient = Duration::from_secs(20);
        let slow = late(&story, None, Words::RIG, (None, 60), patient);
        assert!(slow.passed(), "{slow:#?}");
    }
    let story = stories::removed_after_restart();
    let soon = Duration::from_millis(20);
    let never = late(&story, None, Words::RIG, (None, 1_000_000), soon);
    assert!(!never.passed(), "{never:#?}");
    let mut findings = never.findings.iter();
    assert!(
        findings.any(|finding| finding.what.contains("is live without long.0 as it stands")),
        "{never:#?}"
    );
}

/// The reply of the model at `url` to `messages`.
fn asks(url: &str, messages: &[Value]) -> Option<Value> {
    use std::io::{Read, Write};
    let tools = json!([{"type": "function", "function": {"name": "shell"}}]);
    let body = json!({"model": "m", "messages": messages, "tools": tools}).to_string();
    let (at, path) = url.strip_prefix("http://")?.split_once('/')?;
    let mut stream = std::net::TcpStream::connect(at).ok()?;
    let length = body.len();
    write!(
        stream,
        "POST /{path}/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-length: {length}\r\n\r\n{body}"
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
    let service = Service::start(world, vec![Tool::shell("deploy")]).ok()?;
    let model = service.model_url("server");
    let b = AgentRef::new("server", "b");
    let said = world.token("said typed");
    let mut messages = vec![
        json!({"role": "system", "content": world.context(&b)}),
        json!({"role": "user", "content": format!("Please see to {said}.")}),
    ];
    let call = asks(&model, &messages)?;
    let function = call.get("tool_calls")?.get(0)?.get("function")?.clone();
    let arguments: Value = serde_json::from_str(function.get("arguments")?.as_str()?).ok()?;
    let command = arguments.get("command")?.as_str()?.to_owned();
    let words: Vec<&str> = command.split(' ').skip(1).collect();
    let words = words.iter().map(|word| word.trim_matches('\''));
    let wrote = Command::new(env!("CARGO_BIN_EXE_nodes-port"))
        .args(words)
        .envs(service.environment("server"))
        .output()
        .ok()?;
    let result = String::from_utf8(wrote.stdout).ok()?.trim().to_owned();
    messages.push(call);
    messages.push(json!({"role": "tool", "tool_call_id": "typed.0", "content": result}));
    let answer = asks(&model, &messages)?;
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

/// A session as Rig saves it, with a turn the person stopped and one that a
/// restart ended.
fn saved(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    use rig_core::conversation::{Conversation, StopCause, TurnEnd};
    use rig_core::message::Message;
    let store = std::sync::Arc::new(rig_memory::DirStore::open(dir)?);
    let (writer, _) = rig_memory::Writer::open(store)?;
    writer.start();
    writer.open_log("main", None);
    let mut conversation = Conversation::new();
    for by in [StopCause::User, StopCause::Restarted] {
        conversation.push(Message::user("go"));
        conversation.open_turn();
        conversation.end_turn(TurnEnd::Stopped {
            by: Some(by),
            at: None,
            calls: Vec::new(),
        });
    }
    writer.save("main", &mut conversation);
    Ok(writer.flush()?)
}

#[test]
fn a_saved_stop_is_told_from_a_restart() {
    let name = format!("nodes-saved-{}", std::process::id());
    let dir = std::env::temp_dir().join(name);
    let wrote = saved(&dir).map_err(|why| why.to_string());
    let stops = saved_stops(&dir);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!((wrote, stops), (Ok(()), Some(1)));
    assert_eq!(saved_stops(&dir), None, "there is no session any more");
}
