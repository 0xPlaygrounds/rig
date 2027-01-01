//! Several agents in one session of a remote node, and a window whose look is
//! changed while it works.

use super::{run, trial};
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, Call, CallStatus, Evidence, Exchange, Fault, Gate, Grant, Outcome,
    Role, Scenario, Step, Until, What, World,
};
use rig_nodes_transport::{Op, Reject, Reply, Request};
use std::time::{Duration, Instant};

const AGENTS: [&str; 4] = ["a", "b", "c", "d"];

fn agent(name: &str) -> AgentRef {
    AgentRef::new("server", name)
}

/// Each agent writes once. The writes of `a` and `b` are held at the same
/// time, and the others come to their end meanwhile.
fn story() -> Scenario {
    let exchange = |name: &str| Exchange {
        calls: vec![Call {
            op: format!("op {name}"),
            tool: "deploy".into(),
            // Every agent's model gives this same id.
            id: Some("call_0".into()),
            ..Call::default()
        }],
        words: 1,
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
                call.op == format!("op {name}") && call.status == CallStatus::Done
            }),
            "{name}: {read:?}"
        );
    }
}

/// Both of the page's ways to another version, with a conversation going on.
#[test]
fn a_page_is_changed_refused_and_taken_back_while_it_is_used() {
    let story = story();
    let world = World::new(&story, 1);
    let mut trial = trial(&world);
    let window = || "window".to_owned();
    let edit = |revision, broken| Action::Edit {
        surface: window(),
        revision,
        broken,
    };
    for action in [
        Action::StartNode {
            node: "server".into(),
            plugins: vec!["deploy".into()],
            headless: false,
        },
        Action::AddAgent { agent: agent("a") },
        Action::OpenSurface {
            surface: window(),
            node: "laptop".into(),
        },
        Action::Watch {
            surface: window(),
            agent: agent("a"),
        },
        edit(1, false),
        edit(2, false),
    ] {
        assert_eq!(trial.act(&action), Outcome::Done, "{action:?}");
    }
    let drawn = |trial: &mut super::Trial<'_>| {
        let screens = trial.screens();
        screens
            .first()
            .map(|shown| (shown.revision, shown.connected))
    };
    assert_eq!(drawn(&mut trial), Some((2, true)));
    assert_eq!(trial.act(&edit(3, true)), Outcome::Refused);
    assert_eq!(drawn(&mut trial), Some((2, true)));

    let went = match (&trial.network, trial.screens.get_mut("window")) {
        (Some(network), Some(screen)) => {
            let web = screen.web.as_mut();
            web.map(|web| web.go_back(|it| network.send(Some("laptop"), it)))
        }
        _ => None,
    };
    assert!(matches!(went, Some(Ok(()))), "{went:?}");
    assert_eq!(drawn(&mut trial), Some((1, true)));

    let typed = Action::Type {
        surface: window(),
        text: "still here".into(),
    };
    assert_eq!(trial.act(&typed), Outcome::Done);
    let began = Instant::now();
    let answered = loop {
        trial.step();
        let screens = trial.screens();
        let entries = screens.iter().flat_map(|shown| &shown.entries);
        let roles: Vec<_> = entries.map(|entry| entry.role).collect();
        if roles == [Role::User, Role::Assistant] {
            break true;
        }
        if began.elapsed() > Duration::from_secs(30) {
            break false;
        }
    };
    assert!(answered, "the page that came back does not work");
    trial.stop();
}

/// Another agent starts, and the first one is taken from the workstation and
/// given back, over the one link the workstation made.
#[test]
fn grants_change_over_a_link_that_stays() {
    let story = story();
    let world = World::new(&story, 1);
    let mut trial = trial(&world);
    let Some(network) = &mut trial.network else {
        panic!("no network")
    };
    let made = network
        .start("server", &["deploy".into()])
        .and_then(|()| network.add(&world, &agent("a")));
    assert!(made.is_ok(), "{made:?}");
    assert_eq!(network.links(), 1);
    let read = |network: &super::Network, name: &str| {
        let target = network.target(&agent(name))?;
        let op = Op::Read { after: None };
        network.send(Some("laptop"), Request { target, op })
    };
    let seen = |reply: &Option<Reply>| matches!(reply, Some(Reply::Snapshot { .. }));
    let denied = Some(Reply::Rejected(Reject::Denied));

    assert!(seen(&read(network, "a")));
    assert!(network.add(&world, &agent("b")).is_ok());
    assert!(seen(&read(network, "a")) && seen(&read(network, "b")));

    // The session is idle, and nothing but reads arrives.
    assert!(network.allow(&agent("a"), false).is_ok());
    for _ in 0..3 {
        assert_eq!(read(network, "a"), denied);
    }
    assert!(seen(&read(network, "b")), "the other agent went too");
    assert!(network.allow(&agent("a"), true).is_ok());
    assert!(seen(&read(network, "a")));
    assert_eq!(network.links(), 1, "a grant cost a link");
}
