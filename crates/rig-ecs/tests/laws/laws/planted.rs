//! Runs written by hand that break a law, for the laws whose worth no fault
//! planted in the kernel has shown yet: the only proof that they can fail.

use std::sync::Arc;

use rig_core::completion::CompletionRequest;
use rig_core::conversation::Conversation;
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
