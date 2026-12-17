//! Matrix for raw provider response capture through Ollama's agent surfaces.

use std::sync::{Arc, Mutex};

use rig::completion::Message;
use rig::tool::Tool;
use serde_json::Value;

use super::super::support::with_ollama_cassette;
use crate::cassettes::recorded_interaction_bodies;
use crate::provider_support::sse_json_frames;
use crate::raw_capture_suites::{RawProbe, drain_agent_raw_stream};
use crate::support::{Adder, TOOLS_PREAMBLE};

const PROVIDER: &str = "ollama";
const MODEL: &str = "qwen3:4b";
const TEXT_PROMPT: &str = "Reply with exactly the single word: pong";
const TOOL_PROMPT: &str = "Use the add tool to add 2 and 3, then state the result.";
const FINGERPRINT_FIELDS: [&str; 3] = [
    "/usage/prompt_tokens",
    "/usage/completion_tokens",
    "/usage/total_tokens",
];

fn recorded_documents(response: &str) -> Vec<Value> {
    if let Ok(body) = serde_json::from_str::<Value>(response) {
        return vec![body];
    }
    sse_json_frames(response)
}

fn recorded_completed_records(scenario: &str, streamed: bool) -> Vec<Value> {
    let records: Vec<Value> = recorded_interaction_bodies(PROVIDER, scenario)
        .iter()
        .map(|(_, response)| {
            let docs = recorded_documents(response);
            assert_eq!(docs.len() > 1, streamed, "{scenario}: recorded mode");
            docs.into_iter()
                .rfind(|doc| doc.get("usage").is_some_and(Value::is_object))
                .unwrap_or_else(|| panic!("{scenario}: recorded reply should report usage"))
        })
        .collect();
    assert!(!records.is_empty());
    for record in &records {
        for field in FINGERPRINT_FIELDS {
            assert!(record.pointer(field).is_some_and(|v| !v.is_null()));
        }
    }
    records
}

fn fingerprint(payload: &Value) -> Vec<(&'static str, Value)> {
    FINGERPRINT_FIELDS
        .iter()
        .map(|f| (*f, payload.pointer(f).cloned().unwrap_or(Value::Null)))
        .collect()
}

fn fingerprints(payloads: &[Value]) -> Vec<Vec<(&'static str, Value)>> {
    payloads.iter().map(fingerprint).collect()
}

fn recorded_add_call_turns(scenario: &str) -> Vec<bool> {
    recorded_interaction_bodies(PROVIDER, scenario)
        .iter()
        .map(|(_, response)| {
            recorded_documents(response).into_iter().any(|rec| {
                [
                    "/choices/0/message/tool_calls",
                    "/choices/0/delta/tool_calls",
                ]
                .into_iter()
                .filter_map(|p| rec.pointer(p))
                .filter_map(Value::as_array)
                .any(|calls| {
                    calls.iter().any(|c| {
                        c.pointer("/function/name") == Some(&Value::String(Adder::NAME.to_string()))
                    })
                })
            })
        })
        .collect()
}

#[tokio::test]
async fn hooks_observe_raw_streamed() {
    let scenario = "raw_capture_agent_matrix/hooks_observe_raw_streamed";
    let probe = RawProbe::default();
    let hook = probe.clone();
    with_ollama_cassette(
        "raw_capture_agent_matrix/hooks_observe_raw_streamed",
        move |client| async move {
            let agent = rig::AgentBuilder::new(client.completion(MODEL))
                .max_tokens(64)
                .reasoning(rig::completion::Reasoning::Off)
                .add_hook(hook)
                .build();
            let run =
                drain_agent_raw_stream(agent.prompt(Message::user(TEXT_PROMPT)).stream()).await;
            assert!(run.output.is_some());
        },
    )
    .await;
    let events = probe.response_events();
    let responses = probe.completion_raws();
    let turns = probe.turn_raws();
    assert_eq!(responses.len(), 1);
    assert_eq!(
        events.iter().map(|e| e.streaming).collect::<Vec<_>>(),
        [true]
    );
    assert_eq!(turns.len(), 1);
    let raw = &responses[0];
    assert!(!raw.is_null());
    assert_eq!(&turns[0], raw);
    assert!(raw.get("usage").is_some_and(Value::is_object));
    assert_eq!(raw["object"], "chat.completion");
    assert!(
        raw.pointer("/choices/0/message")
            .is_some_and(Value::is_object)
    );
    let records = recorded_completed_records(scenario, true);
    assert_eq!(records.len(), 1);
    assert_eq!(fingerprints(&responses), fingerprints(&records));
    assert_eq!(raw["model"], records[0]["model"]);
}

#[tokio::test]
async fn multi_turn_tool_run_records_distinct_raw_blocking() {
    let scenario = "raw_capture_agent_matrix/multi_turn_tool_run_records_distinct_raw_blocking";
    let probe = RawProbe::default();
    let hook = probe.clone();
    let observed: Arc<Mutex<Vec<Value>>> = Default::default();
    let sink = observed.clone();
    with_ollama_cassette(
        "raw_capture_agent_matrix/multi_turn_tool_run_records_distinct_raw_blocking",
        move |client| async move {
            let agent = rig::AgentBuilder::new(client.completion(MODEL))
                .preamble(TOOLS_PREAMBLE)
                .reasoning(rig::completion::Reasoning::Off)
                .tool(Adder)
                .add_hook(hook)
                .build();
            let response = agent
                .prompt(TOOL_PROMPT)
                .max_turns(3)
                .await
                .expect("tool run");
            assert_eq!(response.completion_calls.len(), 2);
            *sink.lock().expect("sink") = response
                .completion_calls
                .iter()
                .map(|c| c.raw.clone())
                .collect();
        },
    )
    .await;
    let raws = observed.lock().expect("sink").clone();
    assert!(raws.iter().all(|r| !r.is_null()));
    assert_ne!(raws[0], raws[1]);
    let records = recorded_completed_records(scenario, false);
    assert_eq!(records.len(), 2);
    assert_ne!(fingerprint(&records[0]), fingerprint(&records[1]));
    assert_eq!(fingerprints(&raws), fingerprints(&records));
    assert_eq!(recorded_add_call_turns(scenario), [true, false]);
    assert_eq!(
        raws[0].pointer("/choices/0/message/tool_calls/0/function/name"),
        Some(&Value::String(Adder::NAME.to_string()))
    );
    assert_eq!(
        raws[0].pointer("/choices/0/message/tool_calls/0/function/arguments"),
        records[0].pointer("/choices/0/message/tool_calls/0/function/arguments")
    );
    assert!(
        raws[1]
            .pointer("/choices/0/message/tool_calls")
            .is_none_or(|c| c.as_array().is_some_and(Vec::is_empty))
    );
    assert_eq!(probe.completion_raws(), raws);
    assert_eq!(
        probe
            .response_events()
            .iter()
            .map(|e| e.tool_call)
            .collect::<Vec<_>>(),
        [true, false]
    );
    assert_eq!(probe.turn_raws(), raws);
}
