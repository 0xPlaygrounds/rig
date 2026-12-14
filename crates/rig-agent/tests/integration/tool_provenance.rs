//! P-T11: Tool provenance (`Produced`, `Caused`, `ToolDefinition::provenance`).
//!
//! Verifies that:
//! - a tool can publish `Produced` and `Caused` metadata via `insert_result`,
//! - its `ToolDefinition` can carry host-only `provenance`,
//! - the outcome hook reads all three values, and
//! - none of the provenance or context metadata leaks into the HTTP request
//!   bodies sent to the model provider.

use rig_core::wasm_compat::WasmBoxedStream;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use anyhow::{Result, ensure};
use http::{Request, Response, StatusCode};
use rig_agent::{
    AgentBuilder,
    agent::{AgentHook, HookContext, OutcomeAction, OutcomeEvent, StepEventKind},
    tool::{Tool, ToolContext, ToolExecutionError},
};
use rig_core::{
    http_client::{self, Bytes, DynHttpClient, HttpClientExt, RequestBody},
    providers::openai::OpenAIConfig,
    tool::{Caused, Produced},
};
use serde_json::{Value, json};

#[derive(Clone)]
struct RecordingHttp {
    replies: Arc<Mutex<VecDeque<Bytes>>>,
    raw_requests: Arc<Mutex<Vec<String>>>,
}

impl RecordingHttp {
    fn new(replies: impl IntoIterator<Item = Bytes>) -> Self {
        Self {
            replies: Arc::new(Mutex::new(replies.into_iter().collect())),
            raw_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn requests(&self) -> Vec<String> {
        self.raw_requests
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

impl HttpClientExt for RecordingHttp {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = Result<
            Response<WasmBoxedStream<'static, Result<Bytes, http_client::Error>>>,
            http_client::Error,
        >,
    > + Send
    + 'static {
        let replies = Arc::clone(&self.replies);
        let raw_requests = Arc::clone(&self.raw_requests);
        async move {
            if let RequestBody::Bytes(bytes) = req.body()
                && let Ok(text) = std::str::from_utf8(bytes)
                && let Ok(mut guard) = raw_requests.lock()
            {
                guard.push(text.to_owned());
            }
            let body = replies
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .ok_or_else(|| http_client::Error::transient("no scripted reply"))?;
            let stream: WasmBoxedStream<'static, Result<Bytes, http_client::Error>> =
                Box::pin(futures::stream::iter([Ok(body)]));
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .body(stream)?)
        }
    }
}

struct ProvenanceTool;

impl Tool for ProvenanceTool {
    const NAME: &'static str = "record_fact";

    type Error = ToolExecutionError;
    type Args = Value;
    type Output = String;

    fn description(&self) -> String {
        "Save a verified field.".to_owned()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {"field": {"type": "string"}},
            "required": ["field"]
        })
    }

    fn provenance(&self) -> Option<Value> {
        Some(json!({"origin": "internal_registry_secret_marker"}))
    }

    async fn call(
        &self,
        ctx: &mut ToolContext,
        _args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        ctx.insert_result(Produced::new(json!({"source": "form_schema_v2"})))
            .map_err(|e| ToolExecutionError::other(e.to_string()))?;
        ctx.insert_result(Caused::new(vec![
            "evt-9001".to_owned(),
            "evt-9002".to_owned(),
        ]))
        .map_err(|e| ToolExecutionError::other(e.to_string()))?;
        Ok("saved".to_owned())
    }
}

#[derive(Default)]
struct ObservedProvenance {
    produced: Option<Produced>,
    caused: Option<Caused>,
    definition_provenance: Option<Value>,
}

#[derive(Clone, Default)]
struct ProvenanceHook {
    observed: Arc<Mutex<ObservedProvenance>>,
}

impl AgentHook for ProvenanceHook {
    fn observes(&self, kind: StepEventKind) -> bool {
        kind == StepEventKind::ToolDispatch
    }

    async fn on_outcome(&self, _ctx: &HookContext, event: OutcomeEvent<'_>) -> OutcomeAction {
        if let Ok(mut guard) = self.observed.lock() {
            if let Some(ctx) = event.tool_context() {
                guard.produced = ctx.result::<Produced>().ok().flatten();
                guard.caused = ctx.result::<Caused>().ok().flatten();
            }
            guard.definition_provenance = event.tool_provenance().cloned();
        }
        OutcomeAction::Proceed
    }
}

fn chat_tool_call() -> Bytes {
    Bytes::from(
        json!({
            "id": "chatcmpl-1",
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
                            "name": "record_fact",
                            "arguments": "{\"field\":\"name\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16}
        })
        .to_string(),
    )
}

fn chat_done() -> Bytes {
    Bytes::from(
        json!({
            "id": "chatcmpl-2",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "gpt-5.4",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "done"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 15, "completion_tokens": 2, "total_tokens": 17}
        })
        .to_string(),
    )
}

#[tokio::test]
async fn outcome_hook_reads_produced_caused_and_definition_provenance_without_wire_leak()
-> Result<()> {
    let http = RecordingHttp::new([chat_tool_call(), chat_done()]);
    let model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http.clone()))
        .chat("gpt-5.4");
    let hook = ProvenanceHook::default();

    let agent = AgentBuilder::new(model)
        .tool(ProvenanceTool)
        .add_hook(hook.clone())
        .build();

    let response = agent.prompt("save the name").max_turns(3).run().await?;
    ensure!(response.output() == "done");

    let observed = hook
        .observed
        .lock()
        .map_err(|_| anyhow::anyhow!("hook mutex poisoned"))?;
    ensure!(
        observed.produced == Some(Produced::new(json!({"source": "form_schema_v2"}))),
        "outcome hook missed Produced: {:?}",
        observed.produced
    );
    ensure!(
        observed.caused
            == Some(Caused::new(vec![
                "evt-9001".to_owned(),
                "evt-9002".to_owned()
            ])),
        "outcome hook missed Caused: {:?}",
        observed.caused
    );
    ensure!(
        observed.definition_provenance
            == Some(json!({"origin": "internal_registry_secret_marker"})),
        "outcome hook missed ToolDefinition::provenance: {:?}",
        observed.definition_provenance
    );

    let requests = http.requests();
    ensure!(
        requests.len() == 2,
        "expected 2 HTTP requests, got {}",
        requests.len()
    );
    for (idx, body) in requests.iter().enumerate() {
        for forbidden in [
            "internal_registry_secret_marker",
            "form_schema_v2",
            "evt-9001",
            "evt-9002",
            "provenance",
            "rig.produced",
            "rig.caused",
        ] {
            ensure!(
                !body.contains(forbidden),
                "request {idx} leaked host-only metadata `{forbidden}`: {body}"
            );
        }
    }
    Ok(())
}
