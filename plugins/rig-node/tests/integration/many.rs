//! Several agents in one session, and several machines that reach it.

use super::{run, trial};
use rig_harness::prelude::Conversation;
use rig_nodes::{CallStatus, Op, Origin, Reader, Reply, Request, RowKind};
use rig_nodes_conformance::{
    Action, AgentRef, Call, CallStatus as Shown, Evidence, Exchange, Fault, Gate, Grant, Scenario,
    Step, Until, What, World,
};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const AGENTS: [&str; 4] = ["a", "b", "c", "d"];

/// What is there. Without it the test fails.
fn need<T>(value: Option<T>, what: &str) -> T {
    assert!(value.is_some(), "{what}");
    value.unwrap_or_else(|| std::process::abort())
}

pub(super) fn agent(name: &str) -> AgentRef {
    AgentRef::new("server", name)
}

/// Each agent writes once. The writes of `a` and `b` are held at the same
/// time, and the others come to their end meanwhile.
pub(super) fn story() -> Scenario {
    let exchange = |name: &str| Exchange {
        calls: vec![Call {
            op: format!("op {name}"),
            tool: "deploy".into(),
            // Every agent's model gives this same id.
            id: Some("call_0".into()),
            ..Call::default()
        }],
        words: 1,
        pad: 0,
    };
    let node = |node: &str, headless| {
        Step::Do(Action::StartNode {
            node: node.into(),
            plugins: vec!["deploy".into()],
            headless,
        })
    };
    let answered = |name: &str| {
        Step::Wait(Until::Answered {
            exchange: name.into(),
        })
    };
    let arrived = |name: &str| {
        Step::Wait(Until::Arrived {
            op: format!("op {name}"),
        })
    };
    let release = |name: &str| Step::Release {
        op: format!("op {name}"),
    };
    let mut steps = vec![node("laptop", false), node("server", true)];
    for name in AGENTS {
        steps.push(Step::Do(Action::AddAgent { agent: agent(name) }));
    }
    for name in AGENTS {
        let (surface, node) = (name.to_owned(), "laptop".to_owned());
        steps.push(Step::Do(Action::OpenSurface { surface, node }));
        let (surface, agent) = (name.to_owned(), agent(name));
        steps.push(Step::Do(Action::Watch { surface, agent }));
    }
    for name in ["a", "b"] {
        let (op, fault) = (format!("op {name}"), Fault::HoldBefore);
        steps.push(Step::Arm { op, fault });
    }
    for name in AGENTS {
        let (surface, text) = (name.to_owned(), name.to_owned());
        steps.push(Step::Do(Action::Type { surface, text }));
    }
    steps.extend([arrived("a"), arrived("b"), answered("c"), answered("d")]);
    // `a` is stuck still.
    steps.extend([release("b"), answered("b"), release("a"), answered("a")]);
    steps.push(Step::Settle);
    Scenario {
        name: "many".into(),
        family: "several agents".into(),
        exchanges: AGENTS.map(|name| (name.to_owned(), exchange(name))).into(),
        steps,
        grants: AGENTS
            .map(|name| Grant {
                agent: agent(name),
                tool: "deploy".into(),
            })
            .into(),
        rewrites: false,
        tests: vec![Gate::Exchanges, Gate::Apart],
    }
}

/// Where in the run `found` first holds.
fn at(evidence: &Evidence, found: impl Fn(&What) -> bool) -> Option<usize> {
    evidence.0.iter().position(|fact| found(&fact.what))
}

#[test]
fn a_stuck_agent_holds_up_no_other_of_its_session() {
    let story = story();
    let world = World::new(&story, 1);
    let evidence = run(&story, &world);
    for fact in &evidence.0 {
        assert!(
            !matches!(&fact.what, What::Missed { .. } | What::Restless { .. }),
            "{:?}",
            fact.what
        );
    }
    let applied = |op: &'static str| {
        at(
            &evidence,
            |what| matches!(what, What::Applied { op: it, .. } if it == op),
        )
    };
    let (a, b) = (applied("op a"), applied("op b"));
    let (c, d) = (applied("op c"), applied("op d"));
    assert!(a.is_some() && b.is_some() && c.is_some() && d.is_some());
    assert!(c < b && d < b && b < a, "{a:?} {b:?} {c:?} {d:?}");
    for name in AGENTS {
        let read = evidence.0.iter().find_map(|fact| match &fact.what {
            What::Read { agent, surface } if agent.name == name => surface.as_ref(),
            _ => None,
        });
        // One call each, its own, though their provider ids are the same.
        assert!(
            read.is_some_and(|read| {
                let [call] = read.calls.as_slice() else {
                    return false;
                };
                call.op == format!("op {name}") && call.status == Shown::Done
            }),
            "{name}: {read:?}"
        );
    }
}

/// Another agent starts, and one machine is taken out and in again, while the
/// links of the others stay and go on.
#[test]
fn a_new_agent_and_a_removed_machine_cost_no_other_link() {
    let story = story();
    let world = World::new(&story, 1);
    let mut trial = trial(&world);
    let network = need(trial.network.as_mut(), "no network");
    for node in ["laptop", "tablet", "server"] {
        assert!(network.start(node, &[]).is_ok());
    }
    assert!(network.add(&world, &agent("a")).is_ok());
    assert!(network.add(&world, &agent("b")).is_ok());
    let read = |network: &super::Network, from: &str, name: &str| {
        let target = network.target(&agent(name))?;
        let op = Op::Read { after: None };
        network.send(from, Request { target, op })
    };
    let seen = |reply: Option<Reply>| matches!(reply, Some(Reply::Snapshot { .. }));
    for from in ["laptop", "tablet"] {
        assert!(seen(read(network, from, "a")) && seen(read(network, from, "b")));
    }
    assert!(network.unpair("tablet").is_ok());
    assert!(read(network, "tablet", "a").is_none());
    network.reconnect();
    assert!(read(network, "tablet", "a").is_none(), "it came back");
    assert!(seen(read(network, "laptop", "a")));
    assert!(network.pair("tablet"));
    network.reconnect();
    assert!(seen(read(network, "tablet", "b")));
}

/// A machine is taken out while its requests are in the queue of a session, and
/// taken in again before the session gets to them. None of them may be done,
/// kept or answered. What it had been promised before is done, once.
#[test]
fn what_a_removed_machine_has_in_the_queue_stays_dead() {
    let story = story();
    let world = World::new(&story, 1);
    let mut trial = trial(&world);
    let network = need(trial.network.as_mut(), "no network");
    for node in ["laptop", "tablet", "server"] {
        assert!(network.start(node, &["deploy".into()]).is_ok());
    }
    assert!(network.add(&world, &agent("a")).is_ok());
    let target = need(network.target(&agent("a")), "no agent");
    let (writes, queued) = need(network.watch("server"), "no session");
    let request = |op: Op| {
        let target = target.clone();
        Request { target, op }
    };
    let say = |id: &str, text: String| Op::Submit {
        attached: Vec::new(),
        continues: None,
        id: id.into(),
        text,
        from: Origin::Person,
        queue: false,
    };
    let read = |network: &super::Network, from: &str| {
        let mut reader = Reader::new(target.clone());
        let asked = reader.next();
        let reply = need(network.send(from, asked.clone()), "no reply");
        assert!(reader.take(&asked, reply).is_some());
        reader
    };
    let until = |network: &super::Network, what: &str, holds: &dyn Fn(&Reader) -> bool| {
        let began = Instant::now();
        loop {
            let reader = read(network, "laptop");
            if holds(&reader) {
                return reader;
            }
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "no {what}: {reader:?}"
            );
        }
    };
    let status = |reader: &Reader| {
        let mut calls = reader.rows().iter().filter_map(|row| row.call.as_ref());
        calls.next_back().map(|call| call.status)
    };

    // The tablet is promised this one, and its tool is at work.
    writes.hold(true);
    let promised = say("promised", world.token("said a"));
    let taken = network.send("tablet", request(promised.clone()));
    assert!(matches!(taken, Some(Reply::Accepted { .. })), "{taken:?}");
    let works = until(network, "running call", &|reader| {
        status(reader) == Some(CallStatus::Running)
    });

    // Told again it is the one that it is.
    let again = network.send("tablet", request(promised));
    assert!(matches!(again, Some(Reply::Accepted { .. })), "{again:?}");
    assert_eq!(read(network, "laptop").rows(), works.rows());

    // These wait in the queue.
    let held = need(network.hold("server").ok(), "the session is not held");
    let before = queued.load(Ordering::SeqCst);
    let stop = Op::Cancel {
        id: "late stop".into(),
        turn: need(works.turn(), "no turn runs"),
    };
    let late = say("late words", "from the removed tablet".into());
    let asked = [late.clone(), stop, Op::Read { after: None }];
    let asked = asked.map(|op| {
        let sent = network.send_off(("tablet", "server"), request(op));
        need(sent, "no link")
    });
    let began = Instant::now();
    while queued.load(Ordering::SeqCst) < before + 3 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "they did not arrive"
        );
        std::thread::yield_now();
    }
    assert!(network.unpair("tablet").is_ok());
    assert!(network.pair("tablet"));
    network.reconnect();
    // A new request of the same machine, behind the old ones.
    let fresh = request(Op::Read { after: None });
    let fresh = need(network.send_off(("tablet", "server"), fresh), "no link");
    while queued.load(Ordering::SeqCst) < before + 4 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "it did not arrive"
        );
        std::thread::yield_now();
    }
    drop(held);

    assert!(matches!(network.came(fresh), Some(Reply::Snapshot { .. })));
    for asked in asked {
        assert_eq!(network.came(asked), None);
    }
    let after = read(network, "laptop");
    assert_eq!(after.rows(), works.rows());
    assert_eq!(after.turn(), works.turn());
    let (send, kept) = std::sync::mpsc::channel();
    let looked = network.order("server", move |app| {
        let world = app.world_mut();
        let mut conversations = world.query::<&Conversation>();
        for conversation in conversations.iter(world) {
            let _ = send.send(serde_json::to_string(&conversation.0).unwrap_or_default());
        }
    });
    assert!(looked.is_ok());
    let kept: String = kept.iter().collect();
    assert!(kept.contains("promised"));
    assert!(
        !kept.contains("late words") && !kept.contains("late stop"),
        "{kept}"
    );

    writes.hold(false);
    let over = until(network, "answer", &|reader| reader.turn().is_none());
    assert_eq!(status(&over), Some(CallStatus::Done));
    assert!(over.rows().iter().all(|row| row.kind != RowKind::Notice));
    assert_eq!(writes.made(), 1);
    // What was not taken is new when the machine says it anew.
    let anew = network.send("tablet", request(late));
    assert!(matches!(anew, Some(Reply::Accepted { .. })), "{anew:?}");
    assert_eq!(writes.made(), 1);
}

/// A read that gets no answer closes the link, here while a message is under way
/// on it. The message is sent again over the next link, and its tool runs once.
#[test]
fn a_message_on_a_link_that_a_read_closes_is_done_once() {
    let story = story();
    let world = World::new(&story, 1);
    let mut trial = trial(&world);
    let network = need(trial.network.as_mut(), "no network");
    for node in ["laptop", "server"] {
        assert!(network.start(node, &["deploy".into()]).is_ok());
    }
    assert!(network.add(&world, &agent("a")).is_ok());
    let target = need(network.target(&agent("a")), "no agent");
    let (writes, queued) = need(network.watch("server"), "no session");
    let request = |op: Op| {
        let target = target.clone();
        Request { target, op }
    };
    let text = world.token("said a");
    let message = request(Op::Submit {
        attached: Vec::new(),
        continues: None,
        id: "once".into(),
        text: text.clone(),
        from: Origin::Person,
        queue: false,
    });
    writes.hold(true);

    let held = need(network.hold("server").ok(), "the session is not held");
    let before = queued.load(Ordering::SeqCst);
    let asked = [request(Op::Read { after: None }), message.clone()].map(|asked| {
        let sent = network.send_off(("laptop", "server"), asked);
        need(sent, "no link")
    });
    let began = Instant::now();
    while queued.load(Ordering::SeqCst) < before + 2 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "they did not arrive"
        );
        std::thread::yield_now();
    }
    // As `Link::request` does for a read without an answer.
    assert!(network.cut("laptop"));
    for asked in asked {
        assert_eq!(network.came(asked), None, "the link is there still");
    }
    drop(held);
    assert!(network.heal("laptop"));
    network.reconnect();

    let accepted = |reply| matches!(reply, Some(Reply::Accepted { .. }));
    assert!(accepted(network.send("laptop", message.clone())));
    let until = |what: &str, wanted: CallStatus| {
        let began = Instant::now();
        loop {
            let mut reader = Reader::new(target.clone());
            let asked = reader.next();
            let reply = need(network.send("laptop", asked.clone()), "no reply");
            assert!(reader.take(&asked, reply).is_some());
            let calls = reader.rows().iter().filter_map(|row| row.call.as_ref());
            let calls: Vec<_> = calls.map(|call| call.status).collect();
            let over = wanted == CallStatus::Running || reader.turn().is_none();
            if calls == [wanted] && over {
                return reader;
            }
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "no {what}: {reader:?}"
            );
        }
    };
    until("running call", CallStatus::Running);
    // Once more while its tool is at work, and once it is done.
    assert!(accepted(network.send("laptop", message.clone())));
    writes.hold(false);
    until("answer", CallStatus::Done);
    assert!(accepted(network.send("laptop", message)));
    let over = until("answer", CallStatus::Done);
    let said = over.rows().iter().filter(|row| row.text == text).count();
    assert_eq!((said, writes.made()), (1, 1));
}
