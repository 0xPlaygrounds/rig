use serde_json::json;

use super::*;

/// A running bridge for `code` with the tools `read` and `run_js`, the
/// worker ready and `Exec` sent.
fn running(limits: Limits) -> Option<Bridge> {
    let tools = vec!["read".to_owned(), RUN_JS.to_owned()];
    let mut bridge = Bridge::new(limits, "return 1".to_owned(), tools).ok()?;
    let exec = bridge.on_message(r#"{"type":"ready"}"#);
    let sent = matches!(exec.as_slice(), [Action::Post(HostToWorker::Exec { tools, .. })] if tools == &["read"]);
    sent.then_some(bridge)
}

fn call(id: u64, name: &str) -> String {
    json!({ "type": "call_tool", "id": id, "name": name, "args": {} }).to_string()
}

/// The error the bridge answered the call `id` with, if it refused it.
fn refusal(actions: &[Action], id: u64) -> Option<String> {
    match actions {
        [
            Action::Post(HostToWorker::ToolReply {
                id: replied,
                result: ToolReply::Error { message },
            }),
        ] if *replied == id => Some(message.clone()),
        _ => None,
    }
}

fn broke(actions: &[Action]) -> Option<&Violation> {
    match actions {
        [Action::End(Ended::Broke(violation))] => Some(violation),
        _ => None,
    }
}

#[test]
fn a_call_is_made_answered_once_and_a_late_or_unknown_reply_is_dropped() {
    let bridge = running(Limits::default());
    assert!(bridge.is_some());
    let Some(mut bridge) = bridge else { return };
    let made = bridge.on_message(&call(1, "read"));
    assert!(
        matches!(made.as_slice(), [Action::CallTool { id: 1, name, .. }] if name == "read"),
        "{made:?}"
    );
    assert_eq!(bridge.in_flight(), 1);
    let ok = || ToolReply::Ok {
        text: "x".to_owned(),
    };
    assert!(bridge.on_reply(7, ok()).is_empty());
    let answered = bridge.on_reply(1, ok());
    assert_eq!(
        answered,
        [Action::Post(HostToWorker::ToolReply {
            id: 1,
            result: ok()
        })]
    );
    assert!(bridge.on_reply(1, ok()).is_empty(), "answered once");
}

#[test]
fn a_forged_reused_or_skipped_id_ends_the_run() {
    let cases: [(&[u64], u64, u64); 4] =
        [(&[1, 1], 1, 1), (&[1, 3], 3, 1), (&[0], 0, 0), (&[2], 2, 0)];
    for (ids, id, last) in cases {
        let bridge = running(Limits::default());
        assert!(bridge.is_some());
        let Some(mut bridge) = bridge else { return };
        let mut actions = Vec::new();
        for sent in ids {
            actions = bridge.on_message(&call(*sent, "read"));
        }
        let expected = Violation::IdOutOfOrder { id, last };
        assert_eq!(broke(&actions), Some(&expected), "{ids:?}");
        assert!(bridge.is_ended());
        assert!(
            bridge
                .on_message(r#"{"type":"log","text":"late"}"#)
                .is_empty()
        );
        assert!(
            bridge
                .on_reply(
                    1,
                    ToolReply::Ok {
                        text: String::new()
                    }
                )
                .is_empty()
        );
    }
}

#[test]
fn run_js_and_tools_it_was_not_given_are_refused_to_the_program() {
    let bridge = running(Limits::default());
    assert!(bridge.is_some());
    let Some(mut bridge) = bridge else { return };
    let recursive = refusal(&bridge.on_message(&call(1, RUN_JS)), 1);
    assert_eq!(recursive, Some(format!("a program cannot call {RUN_JS}")));
    let unknown = refusal(&bridge.on_message(&call(2, "shell")), 2);
    assert_eq!(unknown, Some("`shell` is not one of your tools".to_owned()));
    assert_eq!(bridge.in_flight(), 0);
    assert!(!bridge.is_ended());
}

#[test]
fn calls_past_the_limits_are_refused_and_a_freed_slot_takes_the_next() {
    let limits = Limits {
        max_calls: 3,
        max_in_flight: 2,
        ..Limits::default()
    };
    let bridge = running(limits);
    assert!(bridge.is_some());
    let Some(mut bridge) = bridge else { return };
    bridge.on_message(&call(1, "read"));
    bridge.on_message(&call(2, "read"));
    let busy = refusal(&bridge.on_message(&call(3, "read")), 3);
    assert!(busy.is_some_and(|why| why.starts_with("too many tool calls at once")));
    bridge.on_reply(
        1,
        ToolReply::Ok {
            text: String::new(),
        },
    );
    let third = bridge.on_message(&call(4, "read"));
    assert!(
        matches!(third.as_slice(), [Action::CallTool { id: 4, .. }]),
        "{third:?}"
    );
    bridge.on_reply(
        2,
        ToolReply::Ok {
            text: String::new(),
        },
    );
    let spent = refusal(&bridge.on_message(&call(5, "read")), 5);
    assert_eq!(spent, Some("too many tool calls: 3 at most".to_owned()));
}

#[test]
fn a_malformed_oversized_early_or_contradictory_message_ends_the_run() {
    let limits = Limits {
        max_message_bytes: 64,
        ..Limits::default()
    };
    let booting = || Bridge::new(limits, String::new(), Vec::new()).ok();
    let mut early = booting();
    let early = early
        .as_mut()
        .map(|bridge| bridge.on_message(&call(1, "read")));
    assert_eq!(early.as_deref().and_then(broke), Some(&Violation::NotReady));
    let long = json!({ "type": "log", "text": "x".repeat(64) }).to_string();
    for (message, violation) in [
        (
            long.as_str(),
            Some(Violation::TooLarge {
                bytes: long.len(),
                max: 64,
            }),
        ),
        (r#"{"type":"ready"}"#, Some(Violation::ReadyTwice)),
        (
            r#"{"type":"done","ok":true,"value":"a","error":"b"}"#,
            Some(Violation::ContradictoryDone),
        ),
        (
            r#"{"type":"done","ok":false,"value":null,"error":null}"#,
            Some(Violation::ContradictoryDone),
        ),
        ("not json", None),
    ] {
        let bridge = running(limits);
        assert!(bridge.is_some());
        let Some(mut bridge) = bridge else { return };
        let actions = bridge.on_message(message);
        match violation {
            Some(violation) => assert_eq!(broke(&actions), Some(&violation), "{message}"),
            None => assert!(
                matches!(broke(&actions), Some(Violation::Malformed(_))),
                "{actions:?}"
            ),
        }
    }
}

#[test]
fn code_over_its_limit_never_runs() {
    let limits = Limits {
        max_code_bytes: 4,
        ..Limits::default()
    };
    let refused = Bridge::new(limits, "return 1".to_owned(), Vec::new());
    assert_eq!(refused.err(), Some(CodeTooLarge { bytes: 8, max: 4 }));
}

#[test]
fn the_log_and_the_value_are_cut_on_a_character_boundary() {
    let limits = Limits {
        max_output_bytes: 5,
        ..Limits::default()
    };
    let bridge = running(limits);
    assert!(bridge.is_some());
    let Some(mut bridge) = bridge else { return };
    for text in ["ab", "édé", "ignored"] {
        bridge.on_message(&json!({ "type": "log", "text": text }).to_string());
    }
    let done = r#"{"type":"done","ok":true,"value":"ééé","error":null}"#;
    let ended = bridge.on_message(done);
    let ended = match ended.as_slice() {
        [Action::End(ended)] => Some(ended.clone()),
        _ => None,
    };
    assert_eq!(ended, Some(Ended::Returned("ééé".to_owned())));
    let result = bridge.result(&Ended::Returned("ééé".to_owned()));
    let text = result.output().render();
    assert!(result.is_success());
    assert!(text.contains("ab\né\n[log cut at 5 bytes]"), "{text}");
    assert!(text.contains("éé\n[cut at 5 bytes]"), "{text}");
}

#[test]
fn ending_twice_ends_once() {
    let bridge = running(Limits::default());
    assert!(bridge.is_some());
    let Some(mut bridge) = bridge else { return };
    assert_eq!(bridge.end(Ended::TimedOut), [Action::End(Ended::TimedOut)]);
    assert!(bridge.end(Ended::Cancelled).is_empty());
    assert!(!bridge.result(&Ended::TimedOut).is_success());
}
