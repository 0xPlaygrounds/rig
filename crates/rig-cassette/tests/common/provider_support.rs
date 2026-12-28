//! Shared cassette runner plumbing and stream/header helpers for provider suites.

use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::Path;

use futures::{FutureExt, StreamExt as _};
use rig::completion::{CompletionResponse, FinishReason};
use rig::message::{AssistantContent, ToolCall};
use rig::operation::Completion;
use rig::providers::openai::wire::{Dialect, OpenAIConfig};
use rig::streaming::{Item, StreamEvent};
use rig_test_support::cassette_models::OpenAiModels;

use crate::cassettes::{CassetteClock, CassetteSpec, ProviderCassette};

pub(crate) async fn start_cassette(
    provider: &'static str,
    spec: impl Into<CassetteSpec>,
    upstream: &str,
) -> ProviderCassette {
    ProviderCassette::start(&crate::cassettes::cassette_root(), provider, spec, upstream).await
}

pub(crate) fn openai_models(
    dialect: &Dialect,
    api_key: impl Into<String>,
    base_url: String,
) -> OpenAiModels {
    OpenAiModels::new(
        OpenAIConfig::with_key(dialect, api_key.into()).with_base_url(base_url),
        rig_test_support::cassettes::local_http(),
    )
}

pub(crate) async fn finish_started<C, F, Fut>(cassette: ProviderCassette, client: C, test_body: F)
where
    F: FnOnce(C) -> Fut,
    Fut: Future<Output = ()>,
{
    let result = AssertUnwindSafe(test_body(client)).catch_unwind().await;
    cassette.finish_after_test(result).await;
}

pub(crate) async fn finish_started_result<C, F, Fut, E>(
    cassette: ProviderCassette,
    client: C,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(C) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    let result = AssertUnwindSafe(test_body(client)).catch_unwind().await;
    cassette.finish_after_test_result(result).await
}

pub(crate) async fn finish_openai_started<F, Fut>(
    cassette: ProviderCassette,
    dialect: &Dialect,
    api_key: &str,
    test_body: F,
) where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    let models = openai_models(dialect, api_key, cassette.base_url());
    finish_started(cassette, models, test_body).await;
}

pub(crate) async fn finish_openai_started_result<F, Fut, E>(
    cassette: ProviderCassette,
    dialect: &Dialect,
    api_key: &str,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    let models = openai_models(dialect, api_key, cassette.base_url());
    finish_started_result(cassette, models, test_body).await
}

pub(crate) async fn run_cassette<C, F, Fut>(
    provider: &'static str,
    spec: impl Into<CassetteSpec>,
    upstream: &str,
    checkpoint: bool,
    build: impl FnOnce(&ProviderCassette) -> C,
    test_body: F,
) where
    F: FnOnce(C) -> Fut,
    Fut: Future<Output = ()>,
{
    let spec = spec.into();
    let cassette = start_cassette(provider, spec, upstream).await;
    let client = build(&cassette);
    let result = AssertUnwindSafe(test_body(client)).catch_unwind().await;
    if checkpoint {
        crate::cassettes::checkpoint_attempt(&cassette, provider, spec.scenario()).await;
    }
    cassette.finish_after_test(result).await;
}

pub(crate) async fn run_cassette_returning<C, F, Fut, R>(
    provider: &'static str,
    spec: impl Into<CassetteSpec>,
    upstream: &str,
    checkpoint: bool,
    build: impl FnOnce(&ProviderCassette) -> C,
    test_body: F,
) -> R
where
    F: FnOnce(C, CassetteClock) -> Fut,
    Fut: Future<Output = R>,
{
    let spec = spec.into();
    let cassette = start_cassette(provider, spec, upstream).await;
    let client = build(&cassette);
    let clock = cassette.clock();
    let result = AssertUnwindSafe(test_body(client, clock))
        .catch_unwind()
        .await;
    if checkpoint {
        crate::cassettes::checkpoint_attempt(&cassette, provider, spec.scenario()).await;
    }
    match result {
        Ok(value) => {
            cassette.finish_after_test(Ok(())).await;
            value
        }
        Err(payload) => {
            cassette.finish_after_test(Err(payload)).await;
            unreachable!("finishing a failed session resumes its panic")
        }
    }
}

pub(crate) async fn run_cassette_result<C, F, Fut, E>(
    provider: &'static str,
    spec: impl Into<CassetteSpec>,
    upstream: &str,
    checkpoint: bool,
    build: impl FnOnce(&ProviderCassette) -> C,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(C) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    let spec = spec.into();
    let cassette = start_cassette(provider, spec, upstream).await;
    let client = build(&cassette);
    let result = AssertUnwindSafe(test_body(client)).catch_unwind().await;
    if checkpoint {
        crate::cassettes::checkpoint_attempt(&cassette, provider, spec.scenario()).await;
    }
    cassette.finish_after_test_result(result).await
}

pub(crate) async fn run_cassette_checked<C, F, Fut>(
    provider: &'static str,
    spec: impl Into<CassetteSpec>,
    upstream: &str,
    build: impl FnOnce(&ProviderCassette) -> C,
    test_body: F,
    check: impl FnOnce(&Path, &str),
) where
    F: FnOnce(C) -> Fut,
    Fut: Future<Output = ()>,
{
    let spec = spec.into();
    let cassette = start_cassette(provider, spec, upstream).await;
    let client = build(&cassette);
    let result = AssertUnwindSafe(test_body(client)).catch_unwind().await;
    crate::cassettes::checkpoint_attempt(&cassette, provider, spec.scenario()).await;
    crate::cassettes::finish_checked(cassette, provider, spec.scenario(), result, check).await;
}

pub(crate) async fn run_direct_cassette<C, F, Fut>(
    provider: &'static str,
    spec: impl Into<CassetteSpec>,
    upstream: &str,
    build: impl FnOnce(&ProviderCassette) -> C,
    test_body: F,
) where
    F: FnOnce(C) -> Fut,
    Fut: Future<Output = ()>,
{
    let cassette = ProviderCassette::start_via(
        rig_cassette::http::RecordVia::Direct,
        &crate::cassettes::cassette_root(),
        provider,
        spec,
        upstream,
    )
    .await;
    let client = build(&cassette);
    finish_started(cassette, client, test_body).await;
}

pub(crate) async fn run_openai_cassette<F, Fut>(
    provider: &'static str,
    spec: impl Into<CassetteSpec>,
    upstream: &str,
    dialect: &Dialect,
    env_var: &str,
    checkpoint: bool,
    test_body: F,
) where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_cassette(
        provider,
        spec,
        upstream,
        checkpoint,
        |c| openai_models(dialect, c.api_key(env_var), c.base_url()),
        test_body,
    )
    .await;
}

pub(crate) async fn run_openai_cassette_result<F, Fut, E>(
    provider: &'static str,
    spec: impl Into<CassetteSpec>,
    upstream: &str,
    dialect: &Dialect,
    env_var: &str,
    checkpoint: bool,
    test_body: F,
) -> Result<(), E>
where
    F: FnOnce(OpenAiModels) -> Fut,
    Fut: Future<Output = Result<(), E>>,
{
    run_cassette_result(
        provider,
        spec,
        upstream,
        checkpoint,
        |c| openai_models(dialect, c.api_key(env_var), c.base_url()),
        test_body,
    )
    .await
}

pub(crate) fn recorded_request_id_headers(
    provider: &str,
    scenario: &str,
    header_name: &str,
) -> Vec<Option<String>> {
    crate::cassettes::recorded_response_header_pairs(provider, scenario)
        .into_iter()
        .map(|headers| {
            headers
                .into_iter()
                .find(|(name, _)| name == header_name)
                .map(|(_, value)| value)
        })
        .collect()
}

pub(crate) fn sse_json_frames(body: &str) -> Vec<serde_json::Value> {
    body.lines()
        .filter_map(|line| line.trim().strip_prefix("data:"))
        .map(str::trim)
        .filter(|payload| *payload != "[DONE]")
        .map(|payload| {
            serde_json::from_str(payload)
                .unwrap_or_else(|err| panic!("recorded SSE frame should be JSON: {err}"))
        })
        .collect()
}

/// Everything one raw completion stream produced, in arrival order.
pub(crate) struct RawStreamOutcome {
    pub(crate) text: String,
    pub(crate) tool_calls: Vec<ToolCall>,
    pub(crate) reasoning: String,
    pub(crate) order: Vec<&'static str>,
    pub(crate) final_record: Option<CompletionResponse>,
    pub(crate) errors: Vec<String>,
}

impl RawStreamOutcome {
    pub(crate) fn finish_reason(&self) -> Option<FinishReason> {
        self.final_record
            .as_ref()
            .and_then(|record| record.finish_reason().clone())
    }

    pub(crate) fn tool_call_names(&self) -> Vec<&str> {
        self.tool_calls
            .iter()
            .map(|call| call.function.name.as_str())
            .collect()
    }
}

pub(crate) async fn collect_raw_stream_outcome(
    mut stream: rig::streaming::Streamed<Completion>,
) -> RawStreamOutcome {
    let mut outcome = RawStreamOutcome {
        text: String::new(),
        tool_calls: Vec::new(),
        reasoning: String::new(),
        order: Vec::new(),
        final_record: None,
        errors: Vec::new(),
    };

    fn note(order: &mut Vec<&'static str>, kind: &'static str) {
        if order.last() != Some(&kind) {
            order.push(kind);
        }
    }

    while let Some(item) = stream.next().await {
        match item {
            Ok(Item::Event(StreamEvent::Text { text, .. })) => {
                outcome.text.push_str(&text);
                note(&mut outcome.order, "text");
            }
            Ok(Item::Event(StreamEvent::End {
                content: AssistantContent::ToolCall(tool_call),
                ..
            })) => {
                outcome.tool_calls.push(tool_call);
                note(&mut outcome.order, "tool_call");
            }
            Ok(Item::Event(StreamEvent::Arguments { .. })) => {}
            Ok(Item::Event(StreamEvent::End {
                content: AssistantContent::Reasoning(reasoning),
                ..
            })) => {
                outcome.reasoning.push_str(&reasoning.text);
                note(&mut outcome.order, "reasoning");
            }
            Ok(Item::Event(StreamEvent::Reasoning {
                text: reasoning, ..
            })) => {
                outcome.reasoning.push_str(&reasoning);
                note(&mut outcome.order, "reasoning");
            }
            Ok(
                Item::Unknown(_)
                | Item::Event(StreamEvent::Start { .. })
                | Item::Event(StreamEvent::End { .. }),
            ) => {}
            Err(error) => outcome.errors.push(error.to_string()),
        }
    }
    if let Ok(record) = stream.finish().await {
        outcome.final_record = Some(record);
    }

    outcome
}

// ---------------------------------------------------------------------------
// Shared streaming-grammar drain + conformance validator
// ---------------------------------------------------------------------------

pub(crate) struct StreamRun {
    pub(crate) text: String,
    pub(crate) text_chunks: usize,
    pub(crate) reasoning_blocks: Vec<rig::message::Reasoning>,
    pub(crate) reasoning_delta: String,
    pub(crate) tool_calls: Vec<ToolCall>,
    pub(crate) choice: Vec<AssistantContent>,
    pub(crate) response: Option<CompletionResponse>,
}

impl StreamRun {
    pub(crate) fn head(&self) -> rig::message::AssistantMessage {
        self.response
            .as_ref()
            .map(CompletionResponse::head)
            .unwrap_or_default()
    }
}

pub(crate) async fn drain_stream(mut stream: rig::streaming::Streamed<Completion>) -> StreamRun {
    let mut run = StreamRun {
        text: String::new(),
        text_chunks: 0,
        reasoning_blocks: Vec::new(),
        reasoning_delta: String::new(),
        tool_calls: Vec::new(),
        choice: vec![AssistantContent::text("")],
        response: None,
    };
    let mut raw_items = Vec::new();
    while let Some(item) = stream.next().await {
        let item = item.expect("stream item should be ok");
        raw_items.push(Ok(item.clone()));
        match item {
            Item::Event(StreamEvent::Text { text, .. }) => {
                run.text.push_str(&text);
                run.text_chunks += 1;
            }
            Item::Event(StreamEvent::End {
                content: AssistantContent::Reasoning(reasoning),
                ..
            }) => run.reasoning_blocks.push(reasoning),
            Item::Event(StreamEvent::Reasoning { text, .. }) => run.reasoning_delta.push_str(&text),
            Item::Event(StreamEvent::End {
                content: AssistantContent::ToolCall(tool_call),
                ..
            }) => run.tool_calls.push(tool_call),
            _ => {}
        }
    }
    let response = stream.finish().await.expect("the stream ends");
    run.choice = response.choice.clone();
    rig_core::test_utils::streaming_conformance::assert_valid_event_stream(&raw_items, &run.choice);
    run.response = Some(response);
    run
}

pub(crate) fn assert_terminal_usage(
    run: &StreamRun,
    expected_finish: FinishReason,
) -> &CompletionResponse {
    let terminal = run
        .response
        .as_ref()
        .expect("aggregated stream should retain the terminal record");
    assert_eq!(
        terminal.finish_reason(),
        Some(expected_finish),
        "unexpected finish reason"
    );
    assert!(
        terminal.usage.total_tokens.is_some_and(|n| n > 0),
        "terminal record should carry non-zero usage, got {:?}",
        terminal.usage
    );
    terminal
}

pub(crate) fn aggregated_text(choice: &[AssistantContent]) -> String {
    choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::Text(t) => Some(t.text.as_str()),
            _ => None,
        })
        .collect()
}

pub(crate) fn aggregated_tool_calls(choice: &[AssistantContent]) -> Vec<&ToolCall> {
    choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::ToolCall(tc) => Some(tc),
            _ => None,
        })
        .collect()
}
