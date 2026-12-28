//! Raw provider response capture through OpenAI's agent surfaces.

use rig::agent::AgentBuilder;
use serde_json::Value;

use super::super::support::{OpenAiCassette, sse_json_frames, with_openai_cassette};
use crate::raw_capture_suites::{RawProbe, StreamedAgentRun, drain_agent_raw_stream};
use crate::support::{Observed, assert_matches_recorded_token};

const PROVIDER: &str = "openai";
const MODEL: &str = "gpt-4.1-nano";
const TEXT_PROMPT: &str = "Reply with exactly the single word: pong";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Chat,
    Responses,
}

impl Route {
    fn builder(self, client: OpenAiCassette) -> AgentBuilder {
        match self {
            Route::Chat => AgentBuilder::new(client.chat.completion(MODEL)),
            Route::Responses => AgentBuilder::new(client.openai.completion(MODEL)),
        }
    }

    fn id_prefix(self) -> &'static str {
        match self {
            Route::Chat => "chatcmpl",
            Route::Responses => "resp_",
        }
    }

    fn recorded_id(self, body: &str, streamed: bool) -> String {
        if !streamed {
            let doc: Value = serde_json::from_str(body).expect("recorded JSON");
            return doc["id"].as_str().expect("body id").to_owned();
        }
        let frames = sse_json_frames(body);
        let last = frames.last().expect("stream frames");
        match self {
            Route::Chat => {
                assert!(last["usage"].is_object());
                last["id"].as_str().expect("chat chunk id").to_owned()
            }
            Route::Responses => {
                assert_eq!(last["type"], "response.completed");
                last["response"]["id"]
                    .as_str()
                    .expect("response id")
                    .to_owned()
            }
        }
    }
}

fn raw_id(raw: &Value) -> Option<&str> {
    raw["id"].as_str().or_else(|| raw["response_id"].as_str())
}

fn assert_hooks_see_raw(
    scenario: &str,
    route: Route,
    streamed: bool,
    probe: &RawProbe,
    obs: StreamedAgentRun,
) {
    let recorded: Vec<String> = crate::cassettes::recorded_interaction_bodies(PROVIDER, scenario)
        .iter()
        .map(|(_, body)| route.recorded_id(body, streamed))
        .collect();
    assert_eq!(recorded.len(), 1);
    assert_eq!(obs.calls.len(), recorded.len());
    for (index, (call, recorded_id)) in obs.calls.iter().zip(&recorded).enumerate() {
        assert!(!call.raw.is_null(), "{scenario}: call[{index}] raw");
        assert!(raw_id(&call.raw).is_some_and(|id| id.starts_with(route.id_prefix())));
        assert_matches_recorded_token(raw_id(&call.raw), Some(recorded_id), scenario);
        assert_matches_recorded_token(
            call.identity.response_id.as_deref(),
            Some(recorded_id),
            scenario,
        );
    }
    let call_raw = obs.calls[0].raw.clone();
    let responses = probe.response_events();
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].streaming, streamed);
    assert_eq!(responses[0].raw, call_raw);
    assert_eq!(
        responses[0].identity.response_id,
        obs.calls[0].identity.response_id
    );
    let turns = probe.turns();
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].1, call_raw);
    if !streamed {
        assert_eq!(turns[0].0.response_id, obs.calls[0].identity.response_id);
    } else {
        assert_eq!(obs.stream_calls, vec![call_raw]);
    }
}

#[tokio::test]
async fn chat_streamed_hooks_see_raw() {
    const SCENARIO: &str = "raw_capture_agent_matrix/chat_streamed_hooks_see_raw";
    let (probe, obs) = (RawProbe::default(), Observed::default());
    let (hook, sink) = (probe.clone(), obs.clone());
    with_openai_cassette(
        "raw_capture_agent_matrix/chat_streamed_hooks_see_raw",
        move |c| async move {
            let agent = Route::Chat
                .builder(c)
                .temperature(0.0)
                .add_hook(hook)
                .build();
            sink.put(drain_agent_raw_stream(agent.prompt(TEXT_PROMPT).max_turns(3).stream()).await);
        },
    )
    .await;
    assert_hooks_see_raw(SCENARIO, Route::Chat, true, &probe, obs.take());
}

#[tokio::test]
async fn responses_blocking_hooks_see_raw() {
    const SCENARIO: &str = "raw_capture_agent_matrix/responses_blocking_hooks_see_raw";
    let (probe, obs) = (RawProbe::default(), Observed::default());
    let (hook, sink) = (probe.clone(), obs.clone());
    with_openai_cassette(
        "raw_capture_agent_matrix/responses_blocking_hooks_see_raw",
        move |c| async move {
            let agent = Route::Responses
                .builder(c)
                .temperature(0.0)
                .add_hook(hook)
                .build();
            let response = agent
                .prompt(TEXT_PROMPT)
                .max_turns(3)
                .await
                .expect("agent run");
            let output = response.output();
            sink.put(StreamedAgentRun {
                calls: response.completion_calls,
                output: Some(output),
                ..Default::default()
            });
        },
    )
    .await;
    assert_hooks_see_raw(SCENARIO, Route::Responses, false, &probe, obs.take());
}

#[tokio::test]
async fn responses_streamed_hooks_see_raw() {
    const SCENARIO: &str = "raw_capture_agent_matrix/responses_streamed_hooks_see_raw";
    let (probe, obs) = (RawProbe::default(), Observed::default());
    let (hook, sink) = (probe.clone(), obs.clone());
    with_openai_cassette(
        "raw_capture_agent_matrix/responses_streamed_hooks_see_raw",
        move |c| async move {
            let agent = Route::Responses
                .builder(c)
                .temperature(0.0)
                .add_hook(hook)
                .build();
            sink.put(drain_agent_raw_stream(agent.prompt(TEXT_PROMPT).max_turns(3).stream()).await);
        },
    )
    .await;
    assert_hooks_see_raw(SCENARIO, Route::Responses, true, &probe, obs.take());
}
