use super::*;
use crate::tab::tests::{Seat, seat};
use crate::tests::need;

fn desk(seat: &Seat, held: Option<&str>) -> Desk {
    Desk {
        node: seat.node.clone(),
        tab: Ok(seat.tab.clone()),
        client: seat.running.client(),
        runtime: seat.running.runtime.handle().clone(),
        session: "session".to_owned(),
        working: Arc::new(AtomicUsize::new(2)),
        held: held.map(str::to_owned),
    }
}

/// What the Rig at the socket of `home` answers, as `rig node` hears it.
fn said(home: &Home, request: &str) -> (Kind, String) {
    let line = Line::connect(home).and_then(|mut line| {
        line.say(Kind::Ask, request)?;
        line.hear()
    });
    need(line.ok(), "nobody answers")
}

/// A Rig that was started as usual never passes for the one that `rig node`
/// holds, and the held one says which start it is of.
#[test]
fn only_the_rig_that_is_held_says_so() {
    let seat = seat();
    let home = Home::at(seat.dir.path());
    for (held, wanted) in [(None, Kind::Failed), (Some("start-7"), Kind::Done)] {
        assert!(desk(&seat, held).open(&home).is_ok());
        let (kind, text) = said(&home, "held");
        assert_eq!(kind, wanted, "{text}");
        match held {
            Some(_) => assert_eq!(text, "start-7 2"),
            None => assert!(text.contains(&std::process::id().to_string()), "{text}"),
        }
        assert_eq!(said(&home, "status").0, Kind::Done);
    }
}

/// A code that is given in the wrong place is in no answer.
#[test]
fn a_request_that_is_not_known_is_not_said_again() {
    let seat = seat();
    let home = Home::at(seat.dir.path());
    assert!(desk(&seat, None).open(&home).is_ok());
    for request in ["pair SECRETCODE", "SECRETCODE", "invite SECRETCODE"] {
        let (kind, text) = said(&home, request);
        assert_eq!(kind, Kind::Failed, "{text}");
        assert!(!text.contains("SECRETCODE"), "{text}");
    }
}
