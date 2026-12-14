//! Offline observations checked against the public consumers before measurement.

use super::Input;
use bytes::Bytes;
use futures::StreamExt as _;
use rig_core::completion::CompletionRequest;
use rig_core::decision::{Answer, ChoiceOption, ChoiceValue, DecisionRequest, Question};
use rig_core::kit::{Manual, Memory};
use rig_core::link::Recv;
use rig_core::live::{LiveEvent, LiveLane, LiveSetup, LiveSocket};
use rig_core::providers::anthropic::AnthropicConfig;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{Delegation, GptLive, GptLiveEvent};
use rig_core::session::LinkSession;
use rig_core::test_utils::{RecordingHttpClient, SequencedStreamingHttpClient};
use rig_core::wire::{Mode, WireFrame, decode_reply};
use std::ops::ControlFlow;
use std::task::{Context, Poll, Waker};

fn observed(frames: Vec<Bytes>, target: usize, location: &str, field: &str) -> Input {
    Input {
        queries: 1, frames, target, location: location.into(), field: field.into(),
        complete: true, limit: usize::MAX,
    }
}

async fn decisions() -> (Input, Input) {
    let questions = vec![
        Question::predicate(Some("p".into()), "Ready?"),
        Question::choice(Some("c".into()), "Pick", vec![ChoiceOption::new(true), ChoiceOption::new(false)]),
    ];
    let body = r#"{ "answers": [
        {"type":"choice","name":"c","choice":"true","vendor/~":[null,"PRIV\u0041TE"]},
        {"type":"predicate","name":"p","probability":0.0,"vendor/~":[null,"wrong"]} ] }"#;
    let model = OpenAIConfig::new("offline").connect(RecordingHttpClient::new(body)).decisions("gpt-6-luna");
    let Ok(reply) = model.call(DecisionRequest::new("state", questions.clone())).await else {
        panic!("Decisions HTTP failed");
    };
    assert!(matches!(reply.answers.as_slice(),
        [Answer::Predicate { .. }, Answer::Choice { choice, .. }] if choice == &ChoiceValue::from(true)));

    assert!(reply.answers.get(1).is_some_and(|a| a.extra().get("vendor/~")
        .and_then(|v| v.get(1)).and_then(|v| v.as_str()) == Some("PRIVATE")));
    let machine = GptLive::new(LiveSetup {
        model: "gpt-live-1".into(), voice: Some("marin".into()), ..LiveSetup::default()
    }).with_delegation(Delegation::Decisions { model: "gpt-6-luna".into(), questions });
    let link = Memory::<LiveSocket>::default();
    let clock = Manual::default();
    let mut session = LinkSession::from_opened(machine, link.folded());
    let mut turn = || {
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(session.poll_turn(&mut cx, &clock), Poll::Ready(Ok(ControlFlow::Continue(())))));
    };
    turn();
    let frames = [
        r#"{"type":"session.started","session":{"id":"s","model":"gpt-live-1"}}"#.to_owned(),
        r#"{"type":"session.delegation.created","delegation":{"id":"d","target":"decisions"}}"#.to_owned(),
        format!(r#"{{"type":"decision.event","delegation_id":"d","event":{{"type":"decision.completed","decision":{body}}}}}"#),
    ];
    for frame in &frames {
        link.script().inbound.push_back(Recv::Frame(LiveLane::Control, frame.clone()));
        turn();
    }
    assert!(std::iter::from_fn(|| session.event()).any(|event| matches!(event,
        LiveEvent::Native(GptLiveEvent::Decided { decision, .. }) if decision.answers == reply.answers)));
    // Original position of c, not its index in the aligned reply.
    let field = "/vendor~1~0/1";
    (
        observed(vec![Bytes::from_static(body.as_bytes())], 0, "/answers/0", field),
        observed(frames.into_iter().map(Bytes::from).collect(), 2, "/event/decision/answers/0", field),
    )
}

fn batch_tool() -> Input {
    let body = r#"{ "type":"message","id":"msg_1","role":"assistant","model":"claude-sonnet-4-6",
        "content":[{"type":"text","text":"Looking."},
        {"type":"tool_use","id":"toolu_1","name":"read","input":{"path":"a.rs"},"trace":"PRIVATE-tool"}],
        "stop_reason":"tool_use","usage":{"input_tokens":12,"output_tokens":7}}"#;
    let wire = AnthropicConfig::new("offline").completion("claude-sonnet-4-6");
    let Ok(reply) = decode_reply(&wire, &CompletionRequest::new("read a.rs"), Mode::Unary,
        [WireFrame::Bytes(body.as_bytes().to_vec())]) else { panic!("Messages batch decode failed") };
    assert_eq!(reply.text(), "Looking.");
    assert!(reply.tool_calls().any(|call| call.function.arguments.get("path").and_then(|v| v.as_str()) == Some("a.rs")));
    observed(vec![Bytes::from_static(body.as_bytes())], 0, "/content/1", "/trace")
}

async fn interrupted() -> Vec<Bytes> {
    let mut frames: Vec<_> = (0..512).map(|i| format!(
        r#"{{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{{"index":0,"delta":{{"content":"x"}},"finish_reason":null}}],"trace":"PRIVATE-{i}"}}"#
    )).collect();
    frames.push(r#"{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"add","arguments":"{\"x\":481"},"trace":"PRIVATE-cut"}]},"finish_reason":null}]}"#.into());
    let mut chunks: Vec<_> = frames.iter().map(|f| Ok(Bytes::from(format!("data: {f}\n\n")))).collect();
    chunks.push(Err(rig_core::http_client::Error::permanent("scripted disconnect")));
    let model = OpenAIConfig::new("offline").connect(SequencedStreamingHttpClient::new(chunks)).chat("m");
    let Ok(mut stream) = model.stream(CompletionRequest::new("partial")) else { panic!("SSE open failed") };
    use rig_core::streaming::{Item, StreamEvent};
    let mut failed = false;
    let mut args = String::new();
    while let Some(item) = stream.next().await {
        assert!(!failed);
        match item {
            Ok(Item::Event(StreamEvent::Arguments { json, .. })) => args.push_str(&json),
            Err(_) => failed = true,
            _ => {}
        }
    }
    let partial = stream.partial();
    assert!(failed && partial.finish_reason().is_none());
    assert_eq!(partial.text(), "x".repeat(512));
    assert_eq!(args, r#"{"x":481"#);
    frames.into_iter().map(Bytes::from).collect()
}

pub(super) async fn cases() -> Vec<(&'static str, super::Input, Option<&'static str>)> {
    let (http, live) = decisions().await;
    let frames = interrupted().await;
    let limit = frames.iter().take(16).map(Bytes::len).sum();
    let mut prefix = observed(frames.clone(), 15, "", "/trace");
    prefix.limit = limit;
    prefix.complete = false;
    let mut cut = observed(frames.clone(), 512, "/choices/0/delta/tool_calls/0", "/trace");
    cut.complete = false;
    let mut lost = observed(frames, 512, "/choices/0/delta/tool_calls/0", "/trace");
    lost.limit = limit;
    lost.complete = false;
    vec![
        ("decisions_http", http, Some("PRIVATE")),
        ("decisions_live", live, Some("PRIVATE")),
        ("batch_tool", batch_tool(), Some("PRIVATE-tool")),
        ("sse_partial", cut, Some("PRIVATE-cut")),
        ("sse_prefix", prefix, Some("PRIVATE-15")),
        ("sse_overflow", lost, None),
    ]
}
