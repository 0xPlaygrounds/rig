//! The ports over loopback do what they do in this process.

use rig_nodes_conformance::wire::{PortAsk, PortSays, Request, ask, serve};
use rig_nodes_conformance::{PortRefused, World, Written, stories};

#[test]
fn a_node_writes_over_the_wire_with_its_own_key_only() {
    let story = stories::acceptance();
    let world = World::new(&story, 1);
    let served = serve(&world);
    assert!(served.is_ok(), "{served:?}");
    let Ok(at) = served else { return };
    let send = |key: String, what: PortAsk| ask(at, &Request { key, ask: what }).ok();
    let write = PortAsk::Write {
        agent: "b".into(),
        call: "typed.0".into(),
        op: "ship".into(),
        payload: "p".into(),
    };
    let stranger = send("no key".into(), write.clone());
    assert_eq!(stranger, Some(PortSays::Refused(PortRefused::UnknownNode)));
    let key = world.node("server").key();
    let op = || PortAsk::LookUp { op: "ship".into() };
    assert_eq!(send(key.clone(), op()), Some(PortSays::Found(None)));
    let ticket = send(key.clone(), write);
    assert!(matches!(ticket, Some(PortSays::Ticket(_))), "{ticket:?}");
    let Some(PortSays::Ticket(ticket)) = ticket else {
        return;
    };
    let written = send(key.clone(), PortAsk::Poll(ticket));
    assert!(
        matches!(written, Some(PortSays::Written(Written::Done { .. }))),
        "{written:?}"
    );
    let found = send(key, op());
    assert!(matches!(found, Some(PortSays::Found(Some(_)))), "{found:?}");
}
