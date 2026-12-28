//! Runs written by hand that break a law, for the laws whose worth no fault
//! planted in the kernel has shown yet: the only proof that they can fail.

use std::sync::Arc;

use rig_core::completion::CompletionRequest;
use rig_core::message::Message;

use super::LAWS;
use crate::case::Mode;
use crate::plugins::prompt_of;
use crate::timeline::{Ends, Fact, Id, Kind, Planned, Timeline};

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
    let said = Fact::Said {
        word: "m1;".to_owned(),
        to: "main".to_owned(),
        mode: Mode::Steer,
    };
    let message = spawned(ONE, Kind::Message, "m1;");
    let broken = [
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

/// Temporary: a receipt that no steer in its request accounts for.
#[test]
fn receipts_need_a_steer_that_came_with_them() {
    use rig_core::message::{
        AssistantContent, ToolCall, ToolFunction, ToolName, ToolResultContent,
    };

    let steer = |recalled: bool| {
        let said = Fact::Said {
            word: "m1;".to_owned(),
            to: "main".to_owned(),
            mode: Mode::Steer,
        };
        let message = Fact::Spawned {
            id: ONE,
            kind: Kind::Message,
            agent: "main".to_owned(),
            text: "m1;".to_owned(),
            call: None,
            restored: false,
        };
        let mut run = sent(vec![said, message, started()], "so");
        let Some(first) = run.requests.first().cloned() else {
            return run;
        };
        let back = Fact::Recalled {
            agent: "main".to_owned(),
            text: "m1;".to_owned(),
        };
        // Either the user got it back, or it went with the next request.
        let mut later = (*first).clone();
        let Ok(name) = ToolName::new("look") else {
            return run;
        };
        let call = ToolCall::from_wire(
            "c",
            ToolFunction::new(name, serde_json::json!({"n": "c1;"})),
        );
        let receipt = ToolResultContent::text("Not finished yet. It goes on.");
        let result = Message::tool_results(vec![call.result(vec![receipt])]);
        later
            .chat_history
            .push(Arc::new(AssistantContent::ToolCall(call).into()));
        later.chat_history.push(Arc::new(result));
        if recalled {
            run.facts.insert(3, back);
        } else {
            later.chat_history.push(Arc::new(Message::user("m1;")));
            // It was accepted after the first request was built.
            let sent = run.facts.remove(run.facts.len() - 1);
            let at = run
                .facts
                .iter()
                .position(|it| matches!(it, Fact::Started { .. }));
            run.facts.insert(at.unwrap_or(0), sent);
        }
        let three = Id(1, 3);
        run.facts.push(Fact::Spawned {
            id: three,
            kind: Kind::Model,
            agent: "main".to_owned(),
            text: String::new(),
            call: None,
            restored: false,
        });
        let mut again = run
            .facts
            .iter()
            .find(|it| matches!(it, Fact::Sent { .. }))
            .cloned();
        if let Some(Fact::Sent { id, nth, .. }) = &mut again {
            (*id, *nth) = (three, 1);
        }
        run.facts.extend(again);
        run.requests.push(Arc::new(later));
        run
    };
    let law = LAWS
        .iter()
        .find(|law| law.name.starts_with("what is written to an agent"));
    let judge = |run: &Timeline| law.map(|law| (law.judge)(run));
    let (wrong, right) = (judge(&steer(true)), judge(&steer(false)));
    eprintln!("PROBE recalled before: {wrong:?}\nPROBE came with it: {right:?}");
    let caught = matches!(&wrong, Some(Err(why)) if why.contains("unsteered"));
    assert!(caught && matches!(right, Some(Ok(_))));
}
