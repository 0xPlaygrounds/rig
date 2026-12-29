//! Runs written by hand that break a law, for the laws whose worth no fault
//! planted in the kernel has shown yet: the only proof that they can fail.

use std::sync::Arc;

use rig_core::completion::CompletionRequest;
use rig_core::conversation::Conversation;
use rig_core::message::{AssistantContent, CallId, Message, ToolCall, ToolFunction, ToolName};

use super::LAWS;
use crate::case::Mode;
use crate::plugins::prompt_of;
use crate::timeline::{Closed, Ends, Fact, Id, Kind, Planned, Timeline};

const ONE: Id = Id(1, 1);
const TWO: Id = Id(1, 2);

fn started() -> Fact {
    Fact::Started {
        id: ONE,
        turn: None,
        restored: false,
        against: Vec::new(),
    }
}

fn spawned(id: Id, kind: Kind, text: &str) -> Fact {
    Fact::Spawned {
        id,
        kind,
        agent: "main".to_owned(),
        text: text.to_owned(),
        call: None,
        restored: false,
    }
}

fn settled(says: &str) -> Fact {
    Fact::Settled {
        id: ONE,
        held: false,
        superseded: false,
        cut: false,
        known: true,
        says: Some(says.to_owned()),
    }
}

fn ran() -> Fact {
    Fact::Ran {
        id: ONE,
        tool: "run",
        call: "c1;".to_owned(),
        given: Vec::new(),
    }
}

/// After these facts, `main` is sent `text`.
fn sent(mut facts: Vec<Fact>, text: &str) -> Timeline {
    facts.push(spawned(TWO, Kind::Model, ""));
    let mut request = CompletionRequest::new(text);
    let prompt = Message::system(prompt_of("main"));
    request.chat_history.insert(0, Arc::new(prompt));
    facts.push(Fact::Sent {
        id: TWO,
        nth: 0,
        mind: "mind",
        at: std::time::Duration::ZERO,
        reply: Planned {
            streams: String::new(),
            asks: Vec::new(),
            ends: Ends::Well,
        },
    });
    Timeline {
        facts,
        requests: vec![Arc::new(request)],
        ..Timeline::default()
    }
}

#[test]
fn a_law_goes_off_on_a_run_that_breaks_it() {
    let facts = |facts| Timeline {
        facts,
        ..Timeline::default()
    };
    let again = spawned(TWO, Kind::Message, "m1;");
    let back = Fact::Started {
        id: TWO,
        turn: None,
        restored: true,
        against: Vec::new(),
    };
    let said = Fact::Said {
        word: "m1;".to_owned(),
        to: "main".to_owned(),
        mode: Mode::Steer,
    };
    let message = spawned(ONE, Kind::Message, "m1;");
    let held = || vec![said.clone(), message.clone(), Fact::Frame { epoch: 1 }];
    // It was held as the app crashed, and is nowhere afterwards.
    let lost = [held(), vec![Fact::Gone { exit: false }]].concat();
    // Or it comes back started, and into the conversation.
    let mut unasked = facts([lost.clone(), vec![again, back]].concat());
    let mut log = Conversation::new();
    log.push(Message::user("m1;"));
    unasked.agents = vec![("main".to_owned(), log)];
    let broken = [
        ("no message is lost", facts(lost)),
        ("a restart lets no message", unasked),
        (
            "an effect runs once",
            facts(vec![started(), settled(""), ran()]),
        ),
        (
            "an effect settles once",
            facts(vec![settled(""), Fact::Frame { epoch: 1 }]),
        ),
        (
            "a reply that settled",
            facts(vec![spawned(ONE, Kind::Model, ""), settled("a1;")]),
        ),
        (
            "what is written to an agent",
            sent(vec![said, message, started()], "so"),
        ),
        ("a tool runs only as", facts(vec![ran()])),
    ];
    for (name, run) in &broken {
        let law = LAWS.iter().find(|law| law.name.starts_with(name));
        let verdict = law.map(|law| (law.judge)(run));
        assert!(matches!(verdict, Some(Err(_))), "`{name}`: {verdict:?}");
    }
}

/// A reviewer edits the answer of a call, which never settles, and the next
/// request answers the call in the kernel's words, with `before` the edit,
/// `between` the two and `after` the request.
fn edited(before: &[Fact], between: &[Fact], after: &[Fact]) -> Timeline {
    let mut asked = spawned(ONE, Kind::Tool, "run");
    if let Fact::Spawned { call, .. } = &mut asked {
        *call = Some("c1;".to_owned());
    }
    let edit = Fact::Edited {
        id: ONE,
        says: "x1;".to_owned(),
    };
    let facts = [&[asked], before, &[edit], between].concat();
    let mut run = sent(facts, "go");
    run.facts.extend_from_slice(after);
    let id = CallId::from_wire("c1");
    if let (Ok(name), Some(request)) = (ToolName::new("run"), run.requests.first_mut()) {
        let function = ToolFunction::parse(name.clone(), r#"{"n":"c1;"}"#);
        let call = AssistantContent::ToolCall(ToolCall::new(id.clone(), function));
        let result = Message::tool_result(id, name, "There is no tool named `run`.");
        let history = &mut Arc::make_mut(request).chat_history;
        history.extend([Arc::new(call.into()), Arc::new(result)]);
    }
    run
}

/// Only a crash between an edit that did not settle and the request excuses
/// that the model does not read the edit.
#[test]
fn an_edit_is_lost_to_a_crash_alone() {
    let gone = |exit| [Fact::Gone { exit }];
    let judge = |run: &Timeline| {
        let law = LAWS
            .iter()
            .find(|it| it.name.starts_with("a result reaches"));
        law.map(|law| (law.judge)(run))
    };
    let crashed = judge(&edited(&[], &gone(false), &[]));
    assert!(matches!(crashed, Some(Ok(_))), "{crashed:?}");
    let broken = [
        ("no end", edited(&[], &[], &[])),
        ("a clean exit", edited(&[], &gone(true), &[])),
        ("a crash before the edit", edited(&gone(false), &[], &[])),
        ("a crash after the request", edited(&[], &[], &gone(false))),
        (
            "it settled before the crash",
            edited(&[], &[&[settled("x1;")][..], &gone(false)].concat(), &[]),
        ),
    ];
    for (name, run) in &broken {
        let verdict = judge(run);
        assert!(matches!(verdict, Some(Err(_))), "{name}: {verdict:?}");
    }
}

/// `main` was promised the result of a background call, no message about it
/// is in its conversation, and the one that brought it met `facts`.
fn promised(facts: &[Fact]) -> Timeline {
    let mut log = Conversation::new();
    let id = CallId::from_wire("c1");
    if let Ok(name) = ToolName::new("run") {
        let function = ToolFunction::parse(name.clone(), "{}");
        log.push(Message::user("go"));
        let call = AssistantContent::ToolCall(ToolCall::new(id.clone(), function));
        log.push(Message::from(call));
        let receipt = format!("{} It is `effect:4`.", super::RECEIPT);
        log.push(Message::tool_result(id, name, receipt));
    }
    let brings = spawned(
        ONE,
        Kind::Message,
        "Background call `effect:4` (`run`) finished:",
    );
    Timeline {
        facts: [&[brings], facts].concat(),
        agents: vec![("main".to_owned(), log)],
        ..Timeline::default()
    }
}

/// Only an exit that comes between the answer someone gave in the agent's
/// place and its settling excuses that the agent never hears of its call.
#[test]
fn a_promised_result_is_lost_only_to_who_took_it_over() {
    let judge = |facts: &[Fact]| {
        let law = LAWS.iter().find(|it| it.name.starts_with("a receipt is"));
        law.map(|law| (law.judge)(&promised(facts)))
    };
    let exit = Fact::Gone { exit: true };
    let decided = |won| Fact::Decided {
        id: ONE,
        by: "p0".to_owned(),
        won,
        says: "d1;".to_owned(),
    };
    let admitted = Fact::Admitted {
        id: ONE,
        turn: None,
    };
    let broke = Fact::Broke(Closed::Prepare);
    for taken in [
        vec![decided(true), exit.clone()],
        vec![Fact::Pass, admitted.clone(), broke.clone(), exit.clone()],
    ] {
        let verdict = judge(&taken);
        assert!(matches!(verdict, Some(Ok(_))), "{taken:?}: {verdict:?}");
    }
    for lost in [
        vec![],
        vec![exit.clone()],
        vec![decided(true)],
        vec![decided(false), exit.clone()],
        vec![exit.clone(), decided(true)],
        vec![decided(true), settled("delivered"), exit.clone()],
        vec![Fact::Pass, admitted.clone(), exit.clone()],
        vec![admitted, Fact::Pass, broke, exit],
    ] {
        let verdict = judge(&lost);
        assert!(matches!(verdict, Some(Err(_))), "{lost:?}: {verdict:?}");
    }
}
