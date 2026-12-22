use super::*;
use crate::engine::Provider;
use std::path::PathBuf;
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "rig-voice-script-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_config(trace_path: &Path, instructions: &str) -> Config {
    Config {
        provider: Provider::OpenAi,
        model: "test".to_owned(),
        voice: None,
        key: String::new(),
        instructions: instructions.to_owned(),
        tools: Vec::new(),
        source: crate::engine::Source::Script(PathBuf::new()),
        wire_out: None,
        speaker: false,
        barge_in: false,
        echo_cancel: false,
        gate: 0,
        idle_close: None,
        trace: Trace::open(trace_path),
        record: None,
        turn_detection: None,
        recover_bursts: false,
    }
}

fn read_trace(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .collect()
}

#[test]
fn missing_and_malformed_scripts_return_error_naming_line() {
    let dir = TempDir::new("errors");
    let cfg = test_config(&dir.path().join("debug.jsonl"), "");
    let (_tx, rx) = channel::<Down>();

    let missing = run(&dir.path().join("nope.jsonl"), &cfg, &rx, &|_| {});
    assert!(missing.is_err());

    let bad_json = dir.path().join("bad-json.jsonl");
    std::fs::write(&bad_json, "{\"heard\": \"hi\"}\n{not json\n").expect("write");
    let err = run(&bad_json, &cfg, &rx, &|_| {}).expect_err("must fail");
    assert!(err.contains("line 2"), "unexpected err: {err}");

    let bad_regex = dir.path().join("bad-regex.jsonl");
    std::fs::write(
        &bad_regex,
        "\n# comment\n{\"await_note\": \"[broken\", \"timeout_ms\": 50}\n",
    )
    .expect("write");
    let err = run(&bad_regex, &cfg, &rx, &|_| {}).expect_err("must fail");
    assert!(err.contains("line 3"), "unexpected err: {err}");

    let bad_key = dir.path().join("bad-key.jsonl");
    std::fs::write(&bad_key, "{\"heard\": \"ok\", \"extra\": 1}\n").expect("write");
    let err = run(&bad_key, &cfg, &rx, &|_| {}).expect_err("must fail");
    assert!(err.contains("line 1"), "unexpected err: {err}");
}

#[test]
fn plays_steps_buffers_notes_captures_ids_and_stops_cleanly() {
    let dir = TempDir::new("full");
    let script_path = dir.path().join("s.jsonl");
    let trace_path = dir.path().join("debug.jsonl");
    std::fs::write(
        &script_path,
        concat!(
            "# full flow test\n",
            "{\"expect_instructions\": \"Agent 1.*main\"}\n",
            "{\"heard\": \"switch to two\"}\n",
            "{\"call\": {\"name\": \"switch_agent\", \"arguments\": {\"agent\": 2}}, \"expect\": \"Agent 2 \\\\(api\\\\)\"}\n",
            "{\"said\": \"Switched to two.\"}\n",
            "{\"mark\": \"after_switch\"}\n",
            "{\"await_note\": \"Agent 2.*asks question\", \"timeout_ms\": 2000, \"capture\": {\"qid\": \"question ([a-z0-9-]+)\"}}\n",
            "{\"call\": {\"name\": \"answer_question\", \"arguments\": {\"question\": \"{{qid}}\", \"choice\": \"allow\"}}, \"expect\": \"Answered q-77\"}\n",
            "{\"await_note\": \"Agent 2.*finished\", \"timeout_ms\": 2000}\n",
            "{\"no_note\": \"Agent 3.*finished\", \"for_ms\": 40}\n",
        ),
    )
    .expect("write");

    let cfg = test_config(&trace_path, "Roster:\nAgent 1 (main) [selected]\n");
    let (down_tx, down_rx) = channel::<Down>();
    let (up_tx, up_rx) = channel::<Up>();

    let cfg_clone = cfg.clone();
    let script_clone = script_path.clone();
    let handle = std::thread::spawn(move || {
        run(&script_clone, &cfg_clone, &down_rx, &|up| {
            let _ = up_tx.send(up);
        })
    });

    assert_eq!(
        up_rx.recv_timeout(Duration::from_secs(2)).ok(),
        Some(Up::Listening)
    );
    assert_eq!(
        up_rx.recv_timeout(Duration::from_secs(2)).ok(),
        Some(Up::Heard("switch to two".to_owned()))
    );

    // First call: switch_agent. Send TWO notes BEFORE sending the result
    // to prove notes arriving while waiting for a result are buffered in order.
    let call1 = up_rx.recv_timeout(Duration::from_secs(2)).expect("call1");
    let Up::Call {
        id: id1,
        name,
        arguments,
    } = call1
    else {
        panic!("expected Call, got {call1:?}");
    };
    assert_eq!(name, "switch_agent");
    assert!(arguments.contains("\"agent\":2"));
    down_tx
        .send(Down::Note(
            "Agent 2 (api) asks question q-77: Allow?".to_owned(),
        ))
        .expect("send note 1");
    down_tx
        .send(Down::Note("Agent 2 (api) finished its turn.".to_owned()))
        .expect("send note 2");
    down_tx
        .send(Down::Result {
            id: id1,
            output: "Selected: Agent 2 (api) — idle.".to_owned(),
        })
        .expect("send result 1");

    assert_eq!(
        up_rx.recv_timeout(Duration::from_secs(2)).ok(),
        Some(Up::Said("Switched to two.".to_owned()))
    );

    // Second call must have interpolated `{{qid}}` = "q-77".
    let call2 = up_rx.recv_timeout(Duration::from_secs(2)).expect("call2");
    let Up::Call {
        id: id2,
        name,
        arguments,
    } = call2
    else {
        panic!("expected Call, got {call2:?}");
    };
    assert_eq!(name, "answer_question");
    assert_ne!(id1, id2);
    let args: Value = serde_json::from_str(&arguments).expect("json");
    assert_eq!(args.get("question").and_then(Value::as_str), Some("q-77"));
    down_tx
        .send(Down::Result {
            id: id2,
            output: "Answered q-77.".to_owned(),
        })
        .expect("send result 2");

    // Wait briefly for `no_note` (40ms) to finish and trace `script_done`.
    std::thread::sleep(Duration::from_millis(120));
    down_tx.send(Down::Stop).expect("stop");
    assert_eq!(handle.join().expect("join"), Ok(()));

    let records = read_trace(&trace_path);
    let done = records
        .iter()
        .find(|r| r.get("t").and_then(Value::as_str) == Some("script_done"))
        .expect("script_done");
    assert_eq!(done.get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(done.get("failed").and_then(Value::as_u64), Some(0));
    assert_eq!(done.get("passed").and_then(Value::as_u64), Some(9));
}

#[test]
fn queued_notes_preserve_fifo_order_for_same_pattern() {
    let dir = TempDir::new("fifo");
    let script_path = dir.path().join("fifo.jsonl");
    let trace_path = dir.path().join("debug.jsonl");
    std::fs::write(
        &script_path,
        concat!(
            "{\"sleep_ms\": 40}\n",
            "{\"await_note\": \"finished\", \"timeout_ms\": 500, \"capture\": {\"first\": \"Agent (\\\\d+)\"}}\n",
            "{\"await_note\": \"finished\", \"timeout_ms\": 500, \"capture\": {\"second\": \"Agent (\\\\d+)\"}}\n",
            "{\"said\": \"{{first}}-{{second}}\"}\n",
        ),
    )
    .expect("write");

    let cfg = test_config(&trace_path, "");
    let (down_tx, down_rx) = channel::<Down>();
    let (up_tx, up_rx) = channel::<Up>();
    let cfg_clone = cfg.clone();
    let script_clone = script_path.clone();
    let handle = std::thread::spawn(move || {
        run(&script_clone, &cfg_clone, &down_rx, &|up| {
            let _ = up_tx.send(up);
        })
    });

    assert_eq!(
        up_rx.recv_timeout(Duration::from_secs(2)).ok(),
        Some(Up::Listening)
    );
    down_tx
        .send(Down::Note("Agent 2 finished".to_owned()))
        .expect("n1");
    down_tx
        .send(Down::Note("Agent 4 finished".to_owned()))
        .expect("n2");

    assert_eq!(
        up_rx.recv_timeout(Duration::from_secs(2)).ok(),
        Some(Up::Said("2-4".to_owned()))
    );
    down_tx.send(Down::Stop).expect("stop");
    assert_eq!(handle.join().expect("join"), Ok(()));
}

#[test]
fn records_failed_expectations_unmistakably() {
    let dir = TempDir::new("fail");
    let script_path = dir.path().join("fail.jsonl");
    let trace_path = dir.path().join("debug.jsonl");
    std::fs::write(
        &script_path,
        concat!(
            "{\"call\": {\"name\": \"list_agents\"}, \"expect\": \"Agent 99\"}\n",
            "{\"no_note\": \"forbidden\", \"for_ms\": 200}\n",
        ),
    )
    .expect("write");

    let cfg = test_config(&trace_path, "");
    let (down_tx, down_rx) = channel::<Down>();
    let (up_tx, up_rx) = channel::<Up>();
    let cfg_clone = cfg.clone();
    let script_clone = script_path.clone();
    let handle = std::thread::spawn(move || {
        run(&script_clone, &cfg_clone, &down_rx, &|up| {
            let _ = up_tx.send(up);
        })
    });

    assert_eq!(
        up_rx.recv_timeout(Duration::from_secs(2)).ok(),
        Some(Up::Listening)
    );
    let Up::Call { id, .. } = up_rx.recv_timeout(Duration::from_secs(2)).expect("call") else {
        panic!("expected Call");
    };
    down_tx
        .send(Down::Note("a forbidden event".to_owned()))
        .expect("note");
    down_tx
        .send(Down::Result {
            id,
            output: "Agent 1 (main) [selected]".to_owned(),
        })
        .expect("result");

    std::thread::sleep(Duration::from_millis(80));
    down_tx.send(Down::Stop).expect("stop");
    assert_eq!(handle.join().expect("join"), Ok(()));

    let records = read_trace(&trace_path);
    let failed_steps: Vec<&Value> = records
        .iter()
        .filter(|r| {
            r.get("t").and_then(Value::as_str) == Some("script_step")
                && r.get("pass").and_then(Value::as_bool) == Some(false)
        })
        .collect();
    assert_eq!(failed_steps.len(), 2, "records: {records:?}");
    let done = records
        .iter()
        .find(|r| r.get("t").and_then(Value::as_str) == Some("script_done"))
        .expect("script_done");
    assert_eq!(done.get("ok").and_then(Value::as_bool), Some(false));
    assert_eq!(done.get("failed").and_then(Value::as_u64), Some(2));
}

#[test]
fn reacts_to_stop_promptly_during_sleep_and_wait() {
    let dir = TempDir::new("stop");
    let script_path = dir.path().join("stop.jsonl");
    let trace_path = dir.path().join("debug.jsonl");
    std::fs::write(&script_path, "{\"sleep_ms\": 10000}\n").expect("write");

    let cfg = test_config(&trace_path, "");
    let (down_tx, down_rx) = channel::<Down>();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen);
    let cfg_clone = cfg.clone();
    let script_clone = script_path.clone();

    let began = Instant::now();
    let handle = std::thread::spawn(move || {
        run(&script_clone, &cfg_clone, &down_rx, &|up| {
            if let Ok(mut guard) = seen_clone.lock() {
                guard.push(up);
            }
        })
    });

    std::thread::sleep(Duration::from_millis(50));
    down_tx.send(Down::Stop).expect("stop");
    assert_eq!(handle.join().expect("join"), Ok(()));
    assert!(
        began.elapsed() < Duration::from_secs(1),
        "took too long to stop: {:?}",
        began.elapsed()
    );
}

/// A failed step tells the holder nothing, records why, and the script goes
/// on; what a failed check captured is still there for later steps.
#[test]
fn a_failed_step_records_its_reason_and_the_script_goes_on() {
    let dir = TempDir::new("failed-steps");
    let trace = dir.path().join("debug.jsonl");
    let script = dir.path().join("script.jsonl");
    let steps = [
        r#"{"heard": "{{missing}}"}"#,
        r#"{"said": "{{missing}}"}"#,
        r#"{"expect_instructions": "nowhere", "reject": "be", "capture": {"who": "be (\\w+)"}}"#,
        r#"{"said": "{{who}}"}"#,
    ];
    std::fs::write(&script, steps.join("\n")).expect("write");
    let (tx, rx) = channel::<Down>();
    // No step here waits, so this is read only once the script is done.
    tx.send(Down::Stop).expect("open");
    let told = Mutex::new(Vec::new());
    let tell = |up: Up| match up {
        Up::Heard(text) => told.lock().expect("told").push(format!("heard {text}")),
        Up::Said(text) => told.lock().expect("told").push(format!("said {text}")),
        _ => {}
    };
    run(&script, &test_config(&trace, "be brief"), &rx, &tell).expect("the script runs");
    assert_eq!(*told.lock().expect("told"), ["said brief"]);

    let events = read_trace(&trace);
    let steps: Vec<_> = events.iter().filter(|e| e["t"] == "script_step").collect();
    let passed: Vec<_> = steps.iter().map(|step| step["pass"].as_bool()).collect();
    assert_eq!(passed, [Some(false), Some(false), Some(false), Some(true)]);
    for step in &steps[..2] {
        assert!(
            step["reason"]
                .as_str()
                .expect("a reason")
                .contains("missing")
        );
    }
    let reason = steps[2]["reason"].as_str().expect("a reason");
    assert!(reason.contains("did not match expect"), "{reason}");
    assert!(reason.contains("; matched forbidden reject"), "{reason}");
    assert_eq!(steps[2]["captured"], json!({"who": "brief"}));
    assert!(steps[3].get("reason").is_none());
}

/// Past its deadline a wait ends without taking a message that is there.
#[test]
fn an_expired_wait_leaves_the_message_for_the_next_step() {
    let dir = TempDir::new("expired");
    let config = test_config(&dir.path().join("debug.jsonl"), "");
    let (tx, rx) = channel::<Down>();
    let runner = Runner {
        trace: &config.trace,
        instructions: "",
        downs: &rx,
        tell: &|_| {},
        next_call_id: 0,
        pending_notes: VecDeque::new(),
        vars: BTreeMap::new(),
        passed: 0,
        failed: 0,
    };
    tx.send(Down::Note("kept".to_owned())).expect("open");
    let expired = runner.recv_until(Instant::now());
    assert!(matches!(expired, Err(RecvTimeoutError::Timeout)));
    let next = runner.recv_until(Instant::now() + Duration::from_secs(5));
    assert!(matches!(next, Ok(Down::Note(text)) if text == "kept"));
}
