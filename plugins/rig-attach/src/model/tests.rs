#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
use super::*;
use rig_session_protocol::{Command, Picker, PickerItem};

fn agent(id: &str, name: &str, main: bool) -> Agent {
    Agent {
        id: id.into(),
        name: name.into(),
        parent: None,
        main,
        working: false,
        turn: None,
        model: None,
        queued: vec![],
        items: vec![],
        earlier: 0,
        live: None,
    }
}

fn state() -> State {
    State {
        agents: vec![agent("a1", "main", true), agent("a2", "helper", false)],
        commands: vec![
            Command {
                name: "model".into(),
                help: String::new(),
                args: CommandArgs::Text,
            },
            Command {
                name: "new".into(),
                help: String::new(),
                args: CommandArgs::None,
            },
        ],
        ..State::default()
    }
}

fn client(state: State) -> Client {
    let mut c = Client::new("t".into());
    c.apply(Event::State {
        incarnation: "i".into(),
        seq: 1,
        state,
    });
    c
}

fn submit(c: &mut Client, text: &str) -> Action {
    c.draft.set(text);
    let a = c.submit();
    c.local(a)
}

#[test]
fn text_is_always_a_literal_message_to_the_viewed_agent() {
    let mut c = client(state());
    for (typed, sent) in [
        ("hi /model x", "hi /model x"),
        ("//model x", "/model x"),
        ("::q", ":q"),
    ] {
        match submit(&mut c, typed) {
            Action::Send {
                op:
                    Op::Message {
                        agent,
                        text,
                        literal,
                        ..
                    },
                ..
            } => assert!(agent == "a1" && text == sent && literal),
            other => panic!("{typed}: {other:?}"),
        }
        assert!(c.draft.is_empty());
    }
}

#[test]
fn slash_runs_only_catalog_commands_and_keeps_refused_drafts() {
    let mut c = client(state());
    assert_eq!(
        submit(&mut c, "/model openai/x"),
        Action::Send {
            what: "/model".into(),
            op: Op::Command {
                agent: "a1".into(),
                line: "model openai/x".into()
            }
        }
    );
    for bad in ["/mdoel x", "/new now", ":frobnicate", ":stop", ":pick 1"] {
        assert!(matches!(submit(&mut c, bad), Action::Note(_)), "{bad}");
        assert_eq!(c.draft.text(), bad, "a refused draft is kept");
    }
}

#[test]
fn client_ops_switch_view_and_detach_without_sending() {
    let mut c = client(state());
    assert!(matches!(submit(&mut c, ":agent helper"), Action::Note(_)));
    assert_eq!(c.viewed().unwrap().id, "a2");
    match submit(&mut c, "yo") {
        Action::Send {
            op: Op::Message { agent, .. },
            ..
        } => assert_eq!(agent, "a2"),
        other => panic!("{other:?}"),
    }
    assert_eq!(submit(&mut c, ":detach"), Action::Detach);
    // A vanished agent falls back to the main one.
    let mut s = state();
    s.agents.truncate(1);
    c.apply(Event::State {
        incarnation: "i".into(),
        seq: 2,
        state: s,
    });
    assert_eq!(c.viewed().unwrap().id, "a1");
}

#[test]
fn stop_and_pick_name_what_the_user_saw() {
    let mut s = state();
    s.agents[0].working = true;
    s.agents[0].turn = Some("t7".into());
    let item = |l: &str| PickerItem {
        label: l.into(),
        detail: None,
        more: None,
        checked: false,
        parent: None,
    };
    s.pickers.push(Picker {
        id: "p".into(),
        revision: 4,
        agent: Some("a1".into()),
        title: "Model".into(),
        body: String::new(),
        items: vec![item("x"), item("y")],
        selected: 0,
        free_text: false,
        multiple: false,
        secret: false,
        truncated: false,
    });
    let mut c = client(s);
    assert!(matches!(
        submit(&mut c, ":stop"),
        Action::Send { op: Op::Stop { turn: Some(t), .. }, .. } if t == "t7"
    ));
    assert!(matches!(
        submit(&mut c, ":pick 2"),
        Action::Send { op: Op::Pick { revision: 4, ref items, text: None, .. }, .. } if items == &[1]
    ));
    for bad in [":pick 3", ":pick 1,2", ":pick 1 typed"] {
        assert!(matches!(submit(&mut c, bad), Action::Note(_)), "{bad}");
    }
    assert!(matches!(
        submit(&mut c, ":close"),
        Action::Send {
            op: Op::ClosePicker { revision: 4, .. },
            ..
        }
    ));
}

#[test]
fn outcomes_correlate_by_request_and_stay_bounded() {
    let mut c = client(state());
    for i in 0..10 {
        c.sent(format!("r{i}"), "m".into());
    }
    assert_eq!(c.tracked.len(), TRACKED);
    c.apply(Event::Outcome {
        request: "r9".into(),
        result: Outcome::Completed,
    });
    c.apply(Event::Outcome {
        request: "r0".into(),
        result: Outcome::Completed,
    });
    c.apply(Event::Outcome {
        request: "r8".into(),
        result: Outcome::Unknown,
    });
    let got: Vec<_> = c
        .tracked
        .iter()
        .map(|t| (t.id.as_str(), t.outcome.clone()))
        .collect();
    assert_eq!(got.last().unwrap(), &("r9", Some(Outcome::Completed)));
    assert_eq!(got[got.len() - 2], ("r8", Some(Outcome::Unknown)));
    assert!(got.iter().all(|(id, _)| *id != "r0"));
}

#[test]
fn invoke_names_the_published_revision_only() {
    let mut s = state();
    let op =
        |name: &str, revision, unavailable: Option<&str>| rig_session_protocol::Operation {
            scope: "view".into(),
            name: name.into(),
            help: String::new(),
            revision,
            params: serde_json::json!({}),
            result: serde_json::json!({}),
            unavailable: unavailable.map(Into::into),
        };
    s.operations = vec![op("scroll", 3, None), op("off", 1, Some("no display"))];
    let mut c = client(s);
    assert_eq!(
        submit(&mut c, r#":invoke view/scroll@3 {"rows": 2}"#),
        Action::Send {
            what: ":invoke view/scroll@3".into(),
            op: Op::Invoke {
                agent: "a1".into(),
                scope: "view".into(),
                name: "scroll".into(),
                revision: 3,
                params: serde_json::json!({"rows": 2}),
            }
        }
    );
    for bad in [
        ":invoke view/scroll@2",
        ":invoke view/off@1",
        ":invoke view/nope@1",
        ":invoke view/scroll@3 {bad",
        ":invoke scroll",
    ] {
        assert!(matches!(submit(&mut c, bad), Action::Note(_)), "{bad}");
        assert_eq!(c.draft.text(), bad);
    }
    assert_eq!(
        returned_text(&serde_json::json!({"fallback": "ok ✓", "n": 1})),
        "ok ✓"
    );
    assert_eq!(returned_text(&serde_json::json!({"n": 1})), r#"{"n":1}"#);
}

#[test]
fn tab_completes_a_unique_command() {
    let mut c = client(state());
    c.draft.set("/mo");
    c.complete();
    assert_eq!(c.draft.text(), "/model ");
    c.draft.set("/");
    c.complete();
    assert_eq!(c.draft.text(), "/", "ambiguous prefixes stay");
}
