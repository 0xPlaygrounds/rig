//! Contract tests for explicit reports: addressing, privacy, bounds.

#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

use std::path::PathBuf;

use rig_session_protocol::{Agent, CLIENT_LINE_LIMIT, ClientLine, Op, State, Versioned};

use super::{Ask, IMAGE_BYTES, TEXT_BYTES, compose, encode, op, parse, send, shot_refusal, target};
use crate::client::Client;
use crate::client::draft::Recipient;
use crate::client::keys::ClientUi;
use crate::client::link::{Event, FakeLink, SessionInfo};
use crate::client::panes::{Axis, Buffer, Panes};

fn info(id: &str, host: &str) -> SessionInfo {
    SessionInfo {
        id: id.to_owned(),
        label: format!("{id}-label"),
        project: PathBuf::from("/p"),
        host: host.to_owned(),
        attachable: true,
    }
}

fn agent(id: &str, name: &str, main: bool) -> Agent {
    Agent {
        id: id.to_owned(),
        name: name.to_owned(),
        parent: None,
        main,
        working: false,
        turn: None,
        model: None,
        queued: Vec::new(),
        items: Vec::new(),
        earlier: 0,
        live: None,
    }
}

/// A client attached to `(id, host, main agent name)` sessions.
fn attached(sessions: &[(&str, &str, &str)]) -> (Client, Vec<FakeLink>) {
    let mut client = Client::default();
    let mut links = Vec::new();
    for (id, host, name) in sessions {
        let link = FakeLink::default();
        link.push(Event::Welcome {
            session: (*id).to_owned(),
            incarnation: "inc1".to_owned(),
        });
        link.push(Event::State {
            incarnation: "inc1".to_owned(),
            seq: 1,
            state: State {
                agents: vec![agent("main", name, true)],
                agents_omitted: 0,
                operations: Vec::new(),
                commands: Vec::new(),
                pickers: Vec::new(),
                notices: Vec::new(),
            },
        });
        client.attach(info(id, host), Box::new(link.clone()));
        links.push(link);
    }
    assert!(client.poll());
    (client, links)
}

fn to(session: &str) -> Recipient {
    Recipient {
        session: session.to_owned(),
        agent: "main".to_owned(),
    }
}

fn pin(client: &mut Client, session: &str) {
    client.dev_target = Some(to(session));
    client.dev_incarnation = Some("inc1".to_owned());
}

fn transcript(session: &str) -> Buffer {
    Buffer::Transcript {
        session: session.to_owned(),
        agent: "main".to_owned(),
    }
}

/// Incompressible pixels, the same for the same seed.
fn noise(width: u32, height: u32, seed: u64) -> image::RgbImage {
    let mut state = seed | 1;
    image::RgbImage::from_fn(width, height, |_, _| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let [r, g, b, ..] = state.to_le_bytes();
        image::Rgb([r, g, b])
    })
}

#[test]
fn parse_reads_the_flag_and_requires_a_description() {
    let shot = parse("  the picker flickers ").expect("parsed");
    assert_eq!(
        shot,
        Ask {
            description: "the picker flickers".to_owned(),
            shot: true
        }
    );
    let plain = parse("--no-shot  keys lag").expect("parsed");
    assert!(!plain.shot);
    assert_eq!(plain.description, "keys lag");
    assert!(parse("--no-shotty is text").expect("parsed").shot);
    assert!(parse("").is_err());
    assert!(parse("--no-shot").is_err());
}

#[test]
fn target_requires_a_current_local_pin() {
    let (mut client, _links) = attached(&[("dev", "local", "dev"), ("far", "peer", "far")]);
    assert!(target(&client).is_err(), "nothing pinned, nothing targeted");

    pin(&mut client, "dev");
    assert_eq!(
        target(&client).expect("pinned"),
        (to("dev"), "inc1".to_owned())
    );

    client.dev_incarnation = Some("inc0".to_owned());
    assert!(target(&client).is_err(), "another owner run");

    pin(&mut client, "far");
    assert!(target(&client).is_err(), "remote owner");

    client.dev_target = Some(Recipient {
        session: "dev".to_owned(),
        agent: "gone".to_owned(),
    });
    assert!(target(&client).is_err(), "unknown agent");
}

#[test]
fn report_goes_only_to_the_pinned_agent_of_the_pinned_run() {
    let (mut client, links) = attached(&[("dev", "local", "dev"), ("other", "local", "other")]);
    pin(&mut client, "dev");
    client.panes = Some(Panes::new(transcript("other")));

    let report = op(&to("dev"), "it broke".to_owned(), None);
    send(&mut client, &to("dev"), "inc1", report.clone());
    assert!(
        links[1].sent().is_empty(),
        "the focused session got nothing"
    );
    let sent = links[0].sent();
    assert_eq!(sent.len(), 1);
    assert!(matches!(
        &sent[0].1,
        Op::Report { agent, text, images } if agent == "main" && text == "it broke" && images.is_empty()
    ));

    // A pin changed between composing and sending sends nothing.
    send(&mut client, &to("dev"), "inc0", report);
    assert_eq!(links[0].sent().len(), 1);
    assert!(links[1].sent().is_empty());
}

#[test]
fn screenshot_is_refused_while_anything_outside_the_pin_shows() {
    let (mut client, _links) = attached(&[("dev", "local", "dev"), ("other", "local", "other")]);
    let ui = ClientUi::default();
    let dev = to("dev");

    client.panes = Some(Panes::new(transcript("dev")));
    assert_eq!(shot_refusal(&client, &ui, &dev), None);

    let panes = client.panes.as_mut().expect("panes");
    panes.split(Axis::Columns);
    panes.visit(transcript("other"));
    assert!(
        shot_refusal(&client, &ui, &dev).is_some(),
        "another session"
    );

    client.panes = Some(Panes::new(Buffer::Sessions));
    assert!(
        shot_refusal(&client, &ui, &dev).is_some(),
        "overview of two"
    );

    let (mut alone, _links) = attached(&[("dev", "local", "dev")]);
    alone.panes = Some(Panes::new(Buffer::Sessions));
    assert_eq!(shot_refusal(&alone, &ui, &dev), None, "overview of one");
}

#[test]
fn facts_name_only_the_pinned_session_and_stay_bounded() {
    let (mut client, _links) =
        attached(&[("dev", "local", "devname"), ("other", "local", "hidden")]);
    pin(&mut client, "dev");
    let mut panes = Panes::new(transcript("dev"));
    panes.split(Axis::Columns);
    panes.visit(transcript("other"));
    client.panes = Some(panes);
    let ui = ClientUi::default();
    let ask = Ask {
        description: "pane titles swap".to_owned(),
        shot: false,
    };

    let text = compose(&client, &ui, &to("dev"), &ask);
    assert!(text.contains("pane titles swap"));
    assert!(text.contains("devname, pinned"));
    assert!(
        !text.contains("hidden"),
        "another session's agent was named"
    );
    assert!(!text.contains("other-label"), "another session was named");

    let long = Ask {
        description: "é".repeat(TEXT_BYTES),
        shot: true,
    };
    assert!(compose(&client, &ui, &to("dev"), &long).len() <= TEXT_BYTES);
}

#[test]
fn encoding_fits_a_line_scaling_only_when_needed() {
    let small = encode(noise(64, 48, 7)).expect("encoded");
    assert!(!small.scaled);
    assert_eq!((small.width, small.height), (64, 48));
    assert!(small.png.starts_with(b"\x89PNG\r\n\x1a\n"));

    let big = encode(noise(1024, 1024, 7)).expect("encoded");
    assert!(big.scaled);
    assert!(big.png.len() <= IMAGE_BYTES);
    assert!(big.width < 1024 && big.width > 0);

    let again = encode(noise(1024, 1024, 7)).expect("encoded");
    assert_eq!(big.png, again.png, "same input, same encoding");

    assert!(encode(image::RgbImage::new(0, 0)).is_err());
}

#[test]
fn the_largest_report_fits_one_client_line_and_round_trips() {
    let encoded = super::Encoded {
        png: vec![0xff; IMAGE_BYTES],
        width: 1,
        height: 1,
        scaled: false,
    };
    // Quotes escape to two bytes each: the worst text a cut leaves.
    let text = "\"".repeat(TEXT_BYTES);
    let report = op(&to("dev"), text, Some(&encoded));
    let line = Versioned::new(ClientLine::Request {
        id: "r".repeat(128),
        incarnation: "i".repeat(128),
        op: report,
    });
    let json = serde_json::to_string(&line).expect("serialized");
    assert!(json.len() <= CLIENT_LINE_LIMIT, "{} bytes", json.len());
    let back: Versioned<ClientLine> = serde_json::from_str(&json).expect("parsed");
    assert_eq!(back, line);

    let plain = op(&to("dev"), "text only".to_owned(), None);
    let json = serde_json::to_string(&plain).expect("serialized");
    assert!(!json.contains("images"), "no image field when none is sent");
}
