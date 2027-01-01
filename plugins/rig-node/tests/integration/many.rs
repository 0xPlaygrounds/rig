//! Several agents in one session, and several machines that reach it.

use super::{run, trial};
use rig_nodes::{Op, Reply, Request};
use rig_nodes_conformance::{
    Action, AgentRef, Call, CallStatus, Evidence, Exchange, Fault, Gate, Grant, Scenario, Step,
    Until, What, World,
};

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

/// Another agent starts, and one machine is taken out and in again, while the
/// links of the others stay and go on.
#[test]
fn a_new_agent_and_a_removed_machine_cost_no_other_link() {
    let story = story();
    let world = World::new(&story, 1);
    let mut trial = trial(&world);
    let Some(network) = &mut trial.network else {
        panic!("no network")
    };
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
