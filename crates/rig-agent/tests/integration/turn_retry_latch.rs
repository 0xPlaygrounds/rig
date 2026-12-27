//! P-T9: Whole-turn retry after an effect.
//!
//! Verifies the monotonic `effect_committed` latch when `turn_retry` wraps an
//! agent run over a scripted HTTP fake:
//! 1. Provider fails before any tool call -> retries and succeeds.
//! 2. Provider fails after a tool body ran -> does NOT retry; tool runs once.
//! 3. Provider fails mid-stream after the first answer text was forwarded ->
//!    does NOT retry; caller sees the forwarded delta once.
//! 4. Provider fails on stream open before any text is forwarded -> retries
//!    and succeeds.
//! 5. Provider fails after a unary answer a hook rejected -> retries, as that
//!    answer never reached the caller.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use anyhow::{Result, ensure};
use futures::StreamExt;
use http::{Request, Response, StatusCode};
use rig_agent::{
    AgentBuilder,
    agent::{
        AgentHook, HookAction, HookContext, ModelTurnFinished, MultiTurnStreamItem, RetryRequest,
    },
    tool::{Tool, ToolContext, ToolExecutionError},
};
use rig_core::{
    driver::{Backoff, RetryPolicy},
    http_client::{self, Bytes, DynHttpClient, HttpClientExt, RequestBody, ResponseBody},
    providers::openai::OpenAIConfig,
    streaming::{Item, StreamEvent},
};
use serde_json::{Value, json};

enum HttpAction {
    Json(StatusCode, Bytes),
    Sse(Vec<Result<Bytes, http_client::Error>>),
}

#[derive(Clone)]
struct ScriptedHttp {
    actions: Arc<Mutex<VecDeque<HttpAction>>>,
    calls: Arc<AtomicUsize>,
}

impl ScriptedHttp {
    fn new(actions: impl IntoIterator<Item = HttpAction>) -> Self {
        Self {
            actions: Arc::new(Mutex::new(actions.into_iter().collect())),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl HttpClientExt for ScriptedHttp {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl std::future::Future<Output = Result<Response<ResponseBody>, http_client::Error>>
    + Send
    + 'static {
        let actions = Arc::clone(&self.actions);
        let calls = Arc::clone(&self.calls);
        async move {
            calls.fetch_add(1, Ordering::SeqCst);
            let next = actions.lock().ok().and_then(|mut q| q.pop_front());
            match next {
                Some(HttpAction::Json(status, body)) => Ok(Response::builder()
                    .status(status)
                    .header("content-type", "application/json")
                    .body(ResponseBody::Complete(body))?),
                Some(HttpAction::Sse(chunks)) => Ok(Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(ResponseBody::stream(futures::stream::iter(chunks)))?),
                None => Err(http_client::Error::transient("no scripted response left")),
            }
        }
    }
}

struct CountingTool {
    runs: Arc<AtomicUsize>,
}

impl Tool for CountingTool {
    const NAME: &'static str = "charge_card";

    type Error = ToolExecutionError;
    type Args = Value;
    type Output = String;

    fn description(&self) -> String {
        "Record a non-idempotent side effect.".to_owned()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {"amount": {"type": "integer"}},
            "required": ["amount"]
        })
    }

    async fn call(
        &self,
        _ctx: &mut ToolContext,
        _args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        Ok("charged".to_owned())
    }
}

fn chat_text(text: &str) -> Bytes {
    Bytes::from(
        json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "gpt-5.4",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
        })
        .to_string(),
    )
}

fn chat_tool_call() -> Bytes {
    Bytes::from(
        json!({
            "id": "chatcmpl-tool",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "gpt-5.4",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "charge_card",
                            "arguments": "{\"amount\":42}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}
        })
        .to_string(),
    )
}

fn server_error() -> HttpAction {
    HttpAction::Json(
        StatusCode::SERVICE_UNAVAILABLE,
        Bytes::from_static(br#"{"error":{"message":"temporarily overloaded"}}"#),
    )
}

fn zero_backoff_retry(retries: u32) -> RetryPolicy {
    RetryPolicy::new(retries).with_backoff(Backoff::fixed(Duration::ZERO))
}

fn model_over(http: &ScriptedHttp) -> rig_core::DynModel<rig_core::operation::Completion> {
    OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http.clone()))
        .chat("gpt-5.4")
        .into()
}

#[tokio::test]
async fn run_1_retries_when_provider_fails_before_any_tool_or_text() -> Result<()> {
    let http = ScriptedHttp::new([
        server_error(),
        HttpAction::Json(StatusCode::OK, chat_text("recovered")),
    ]);
    let tool_runs = Arc::new(AtomicUsize::new(0));
    let agent = AgentBuilder::new(model_over(&http))
        .tool(CountingTool {
            runs: Arc::clone(&tool_runs),
        })
        .turn_retry(zero_backoff_retry(2))
        .build();

    let response = agent.prompt("hello").run().await?;
    ensure!(response.output() == "recovered");
    ensure!(http.call_count() == 2, "expected 1 retry after initial 503");
    ensure!(tool_runs.load(Ordering::SeqCst) == 0);
    Ok(())
}

#[tokio::test]
async fn run_2_does_not_retry_after_tool_body_ran() -> Result<()> {
    let http = ScriptedHttp::new([
        HttpAction::Json(StatusCode::OK, chat_tool_call()),
        server_error(),
        // Would succeed if the agent mistakenly retried after the tool ran.
        HttpAction::Json(StatusCode::OK, chat_text("must not be reached")),
    ]);
    let tool_runs = Arc::new(AtomicUsize::new(0));
    let agent = AgentBuilder::new(model_over(&http))
        .tool(CountingTool {
            runs: Arc::clone(&tool_runs),
        })
        .turn_retry(zero_backoff_retry(2))
        .build();

    let result = agent.prompt("charge it").max_turns(3).run().await;
    ensure!(
        result.is_err(),
        "provider failure after a tool body ran must fail without retry"
    );
    ensure!(
        tool_runs.load(Ordering::SeqCst) == 1,
        "tool must run exactly once"
    );
    ensure!(
        http.call_count() == 2,
        "second turn must not retry after tool execution (got {} HTTP calls)",
        http.call_count()
    );
    Ok(())
}

/// Rejects the first turn's answer and asks the model again.
struct RejectFirstAnswer;

impl AgentHook for RejectFirstAnswer {
    async fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> HookAction<RetryRequest> {
        if event.turn == 1 {
            HookAction::Apply(RetryRequest::Repeat)
        } else {
            HookAction::Continue
        }
    }
}

#[tokio::test]
async fn run_retries_a_failure_after_a_unary_answer_the_caller_never_got() -> Result<()> {
    let http = ScriptedHttp::new([
        HttpAction::Json(StatusCode::OK, chat_text("rejected")),
        server_error(),
        HttpAction::Json(StatusCode::OK, chat_text("recovered")),
    ]);
    let agent = AgentBuilder::new(model_over(&http))
        .add_hook(RejectFirstAnswer)
        .turn_retry(zero_backoff_retry(1))
        .build();

    let response = agent.prompt("hello").max_turns(2).run().await?;
    ensure!(response.output() == "recovered");
    ensure!(
        http.call_count() == 3,
        "a unary answer commits no effect, so the failed second turn is retried (got {} HTTP calls)",
        http.call_count()
    );
    Ok(())
}

#[tokio::test]
async fn run_3_does_not_retry_after_streamed_text_was_forwarded() -> Result<()> {
    let first_chunk = Bytes::from(format!(
        "data: {}\n\n",
        json!({
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": "gpt-5.4",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": "partial answer"},
                "finish_reason": null
            }]
        })
    ));
    let http = ScriptedHttp::new([
        HttpAction::Sse(vec![
            Ok(first_chunk),
            Err(http_client::Error::transient("stream dropped mid-reply")),
        ]),
        // Would run if the agent mistakenly retried after forwarding text.
        HttpAction::Sse(vec![Ok(Bytes::from_static(b"data: [DONE]\n\n"))]),
    ]);

    let agent = AgentBuilder::new(model_over(&http))
        .turn_retry(zero_backoff_retry(2))
        .build();

    let mut stream = agent.prompt("stream something").stream();
    let mut forwarded = String::new();
    let mut saw_error = false;
    while let Some(item) = stream.next().await {
        match item {
            Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Text {
                text,
                ..
            }))) => forwarded.push_str(&text),
            Ok(_) => {}
            Err(_) => {
                saw_error = true;
                break;
            }
        }
    }

    ensure!(forwarded == "partial answer", "got {forwarded:?}");
    ensure!(saw_error, "stream failure after forwarded text must error");
    ensure!(
        http.call_count() == 1,
        "must not retry once answer text was forwarded (got {} HTTP calls)",
        http.call_count()
    );
    Ok(())
}

#[tokio::test]
async fn stream_retries_when_failure_happens_before_any_text_is_forwarded() -> Result<()> {
    let sse_ok = vec![
        Ok(Bytes::from(format!(
            "data: {}\n\n",
            json!({
                "id": "chatcmpl-stream-ok",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": "gpt-5.4",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "clean retry"},
                    "finish_reason": null
                }]
            })
        ))),
        Ok(Bytes::from(format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({
                "id": "chatcmpl-stream-ok",
                "object": "chat.completion.chunk",
                "created": 1_700_000_000,
                "model": "gpt-5.4",
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            })
        ))),
    ];
    let http = ScriptedHttp::new([server_error(), HttpAction::Sse(sse_ok)]);

    let agent = AgentBuilder::new(model_over(&http))
        .turn_retry(zero_backoff_retry(2))
        .build();

    let mut stream = agent.prompt("stream with pre-text failure").stream();
    let mut collected = String::new();
    while let Some(item) = stream.next().await {
        if let MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Text {
            text,
            ..
        })) = item?
        {
            collected.push_str(&text);
        }
    }

    ensure!(collected == "clean retry", "got {collected:?}");
    ensure!(
        http.call_count() == 2,
        "pre-text stream error should retry once (got {})",
        http.call_count()
    );
    Ok(())
}

#[tokio::test]
async fn stream_does_not_retry_after_reasoning_delta_was_forwarded() -> Result<()> {
    let reasoning_chunk = Bytes::from(format!(
        "data: {}\n\n",
        json!({
            "id": "chatcmpl-reasoning",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": "gpt-5.4",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "reasoning_content": "thinking step"},
                "finish_reason": null
            }]
        })
    ));
    let http = ScriptedHttp::new([
        HttpAction::Sse(vec![
            Ok(reasoning_chunk),
            Err(http_client::Error::transient("dropped after reasoning")),
        ]),
        HttpAction::Sse(vec![Ok(Bytes::from_static(b"data: [DONE]\n\n"))]),
    ]);

    let agent = AgentBuilder::new(model_over(&http))
        .turn_retry(zero_backoff_retry(2))
        .build();

    let mut stream = agent.prompt("think first").stream();
    let mut saw_reasoning = false;
    let mut saw_error = false;
    while let Some(item) = stream.next().await {
        match item {
            Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Reasoning {
                text,
                ..
            }))) if text == "thinking step" => {
                saw_reasoning = true;
            }
            Ok(_) => {}
            Err(_) => {
                saw_error = true;
                break;
            }
        }
    }

    ensure!(saw_reasoning, "expected reasoning delta to reach caller");
    ensure!(saw_error, "expected stream failure error");
    ensure!(
        http.call_count() == 1,
        "must not silently retry after forwarding reasoning delta (got {} HTTP calls)",
        http.call_count()
    );
    Ok(())
}
