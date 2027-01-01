mod fuzz;

use super::*;
use crate::tab::tests::{Seat, seat};
use crate::tests::ordinary::Paired;
use crate::tests::{Running, Runs, need};
use rig_harness::companion::{Companion, Partner};
use rig_harness::rig_core::Model;
use rig_harness::rig_core::completion::Message;
use rig_harness_test_support::{MemoryStore, app_on, first_agent, reply};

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

/// An agent elsewhere was picked, and this Rig has no links, so nobody can pick again
/// on the page. The command goes back to agent 33 all the same, and for good.
#[test]
fn the_command_goes_back_to_33_without_the_links() {
    let store = MemoryStore::default();
    let start = || {
        let model = Model::from_stream_turns([reply("here")]);
        Running::boot_as(app_on(&store), &model, &Runs::default(), RigNodePlugin)
    };
    let picked = |running: &Running| {
        let companion = running.app.world().resource::<Companion>();
        companion.partner().cloned()
    };
    let elsewhere = Partner {
        node: "server".to_owned(),
        ..Partner::default()
    };
    let mut running = start();
    let agent = need(first_agent(running.app.world_mut()), "no agent");
    let conversation = running.app.world_mut().get_mut::<Conversation>(agent);
    let typed = Message::user("something, so that the session is kept");
    need(conversation, "no conversation").push(typed);
    let mut companion = running.app.world_mut().resource_mut::<Companion>();
    companion.pick(Some(elsewhere.clone()));
    running.app.update();
    running.app.update();
    drop(running);

    let mut running = start();
    assert!(!running.app.world().contains_resource::<Links>());
    assert_eq!(picked(&running), Some(elsewhere));
    let agent = need(first_agent(running.app.world_mut()), "no agent");
    let back = RunCommand::new(agent, "talk-to-33".to_owned());
    running.app.world_mut().trigger(back);
    running.app.update();
    running.app.update();
    assert_eq!(picked(&running), None);
    drop(running);
    assert_eq!(picked(&start()), None, "it is forgotten as Rig restarts");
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

/// Who is paired cannot be saved, so the command says that it failed. Still nothing that
/// the machine has waiting is taken from then on.
#[test]
fn a_machine_is_out_though_that_cannot_be_saved() {
    use std::os::unix::fs::PermissionsExt;
    let (seat, paired) = (seat(), Paired::new());
    let home = Home::at(seat.dir.path());
    let desk = Desk {
        node: paired.open("home"),
        ..desk(&seat, None)
    };
    assert!(desk.open(&home).is_ok());
    let own = paired.home().join("self");
    let may_write = |mode| {
        let mode = fs::Permissions::from_mode(mode);
        assert!(fs::set_permissions(&own, mode).is_ok());
    };
    may_write(0o500);
    let (kind, text) = said(&home, "unpair tablet");
    may_write(0o700);
    assert_eq!(kind, Kind::Failed, "{text}");
    let senders = seat.running.client().senders();
    let may = ["laptop", "tablet"].map(|peer| senders.may(peer));
    assert_eq!(may, [Some(true), Some(false)]);
}
