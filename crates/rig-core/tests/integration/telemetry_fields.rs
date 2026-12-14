//! Proof `P-X3`: Content-free `provider_request` tracing span emitted for every
//! physical attempt (completions and Decisions) carrying provider, operation,
//! model, attempt, requested and served service tier, question count, status,
//! first_byte_ms, duration_ms, token counts, and outcome — with ZERO prompt,
//! answer, header, or body text anywhere in tracing output even at TRACE level.

use rig_core::wasm_compat::WasmBoxedStream;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use anyhow::{Result, ensure};
use bytes::Bytes;
use http::{Request, Response, StatusCode};
use rig_core::completion::{CompletionRequest, GenerationOptions, ServiceTier};
use rig_core::decision::{ChoiceOption, DecisionRequest, Question};
use rig_core::http_client::{DynHttpClient, Error, HttpClientExt, RequestBody};
use rig_core::providers::openai::OpenAIConfig;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::prelude::*;

#[derive(Clone, Debug, Default)]
struct CapturedSpan {
    name: String,
    fields: BTreeMap<String, String>,
}

#[derive(Clone, Default)]
struct SpanCollector {
    spans: Arc<Mutex<Vec<CapturedSpan>>>,
    events: Arc<Mutex<Vec<String>>>,
    by_id: Arc<Mutex<BTreeMap<u64, usize>>>,
}

impl SpanCollector {
    fn spans_named(&self, name: &str) -> Vec<CapturedSpan> {
        self.spans
            .lock()
            .map(|g| g.iter().filter(|s| s.name == name).cloned().collect())
            .unwrap_or_default()
    }

    fn all_rendered(&self) -> String {
        let mut out = String::new();
        if let Ok(g) = self.spans.lock() {
            for s in g.iter() {
                out.push_str(&format!("{s:?}\n"));
            }
        }
        if let Ok(g) = self.events.lock() {
            for e in g.iter() {
                out.push_str(e);
                out.push('\n');
            }
        }
        out
    }
}

struct FieldVisitor<'a>(&'a mut BTreeMap<String, String>);

impl Visit for FieldVisitor<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }
}

impl<S: tracing::Subscriber> Layer<S> for SpanCollector {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, _ctx: Context<'_, S>) {
        let mut fields = BTreeMap::new();
        attrs.record(&mut FieldVisitor(&mut fields));
        let span = CapturedSpan {
            name: attrs.metadata().name().to_owned(),
            fields,
        };
        if let (Ok(mut spans), Ok(mut by_id)) = (self.spans.lock(), self.by_id.lock()) {
            let idx = spans.len();
            spans.push(span);
            by_id.insert(id.into_u64(), idx);
        }
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, _ctx: Context<'_, S>) {
        if let (Ok(mut spans), Ok(by_id)) = (self.spans.lock(), self.by_id.lock())
            && let Some(&idx) = by_id.get(&id.into_u64())
            && let Some(span) = spans.get_mut(idx)
        {
            values.record(&mut FieldVisitor(&mut span.fields));
        }
    }

    fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
        let mut fields = BTreeMap::new();
        event.record(&mut FieldVisitor(&mut fields));
        if let Ok(mut g) = self.events.lock() {
            g.push(format!("{fields:?}"));
        }
    }
}

#[derive(Clone)]
struct TelemetryHttp {
    replies: Arc<Mutex<VecDeque<(StatusCode, Bytes)>>>,
}

impl TelemetryHttp {
    fn new(replies: Vec<(StatusCode, Bytes)>) -> Self {
        Self {
            replies: Arc::new(Mutex::new(VecDeque::from(replies))),
        }
    }
}

impl HttpClientExt for TelemetryHttp {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + Send
    + 'static {
        let replies = Arc::clone(&self.replies);
        async move {
            let (status, body) = replies
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or((StatusCode::INTERNAL_SERVER_ERROR, Bytes::new()));
            let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                Box::pin(futures::stream::iter([Ok(body)]));
            Ok(Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .header("x-secret-header", "CANARY_HEADER_VAL")
                .body(stream)?)
        }
    }
}

#[tokio::test]
async fn provider_request_span_records_tiers_tokens_question_count_and_zero_content() -> Result<()>
{
    let prompt_canary = "CANARY_PROMPT_SECRET_DO_NOT_LOG";
    let answer_canary = "CANARY_ANSWER_SECRET_DO_NOT_LOG";
    let key_canary = "sk-canary-telemetry-key-999";

    let completion_body = Bytes::from(
        serde_json::json!({
            "id": "chatcmpl-tel",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "gpt-4o-mini",
            "service_tier": "default",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer_canary},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 17,
                "completion_tokens": 9,
                "total_tokens": 26,
                "prompt_tokens_details": {"cached_tokens": 4}
            }
        })
        .to_string(),
    );

    let decisions_body = Bytes::from(
        serde_json::json!({
            "id": "dec-tel",
            "model": "gpt-6-luna",
            "service_tier": "priority",
            "answers": [
                {"type": "predicate", "name": "q1", "probability": 0.9},
                {"type": "choice", "name": "q2", "choice": "YES", "confidence": 0.8}
            ],
            "usage": {
                "input_tokens": 22,
                "output_tokens": 0,
                "total_tokens": 22,
                "input_tokens_details": {"cached_tokens": 10}
            }
        })
        .to_string(),
    );

    let http = TelemetryHttp::new(vec![
        (StatusCode::OK, completion_body),
        (StatusCode::OK, decisions_body),
    ]);
    let client = OpenAIConfig::new(key_canary)
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http));

    let collector = SpanCollector::default();
    let subscriber = tracing_subscriber::registry().with(collector.clone());
    let _guard = tracing::subscriber::set_default(subscriber);

    // 1. Completion requesting `ServiceTier::Priority`, served as `"default"`.
    let req = CompletionRequest::new(prompt_canary)
        .options(GenerationOptions::default().service_tier(ServiceTier::Priority));
    let chat_resp = client.chat("gpt-4o-mini").call(req).await?;
    ensure!(chat_resp.text() == answer_canary);

    // 2. Decisions call with 2 questions.
    let dec_req = DecisionRequest::new(
        prompt_canary,
        vec![
            Question::predicate(Some("q1".into()), "First question?"),
            Question::choice(
                Some("q2".into()),
                "Second?",
                vec![ChoiceOption::new("YES"), ChoiceOption::new("NO")],
            ),
        ],
    );
    let dec_resp = client.decisions("gpt-6-luna").call(dec_req).await?;
    ensure!(dec_resp.answers.len() == 2);

    let spans = collector.spans_named("provider_request");
    ensure!(
        spans.len() == 2,
        "expected 2 provider_request spans, got {}: {spans:?}",
        spans.len()
    );

    let chat_span = spans
        .first()
        .ok_or_else(|| anyhow::anyhow!("missing chat"))?;
    ensure!(chat_span.fields.get("provider").map(String::as_str) == Some("openai"));
    ensure!(chat_span.fields.get("operation").map(String::as_str) == Some("chat"));
    ensure!(chat_span.fields.get("model").map(String::as_str) == Some("gpt-4o-mini"));
    ensure!(chat_span.fields.get("attempt").map(String::as_str) == Some("1"));
    ensure!(chat_span.fields.get("requested_tier").map(String::as_str) == Some("priority"));
    ensure!(chat_span.fields.get("served_tier").map(String::as_str) == Some("default"));
    ensure!(chat_span.fields.get("status").map(String::as_str) == Some("200"));
    ensure!(chat_span.fields.contains_key("first_byte_ms"));
    ensure!(chat_span.fields.contains_key("duration_ms"));
    ensure!(chat_span.fields.get("input_tokens").map(String::as_str) == Some("17"));
    ensure!(chat_span.fields.get("output_tokens").map(String::as_str) == Some("9"));
    ensure!(
        chat_span
            .fields
            .get("cache_read_tokens")
            .map(String::as_str)
            == Some("4")
    );
    ensure!(chat_span.fields.get("outcome").map(String::as_str) == Some("ok"));

    let dec_span = spans
        .get(1)
        .ok_or_else(|| anyhow::anyhow!("missing decide"))?;
    ensure!(dec_span.fields.get("provider").map(String::as_str) == Some("openai"));
    ensure!(dec_span.fields.get("operation").map(String::as_str) == Some("decide"));
    ensure!(dec_span.fields.get("model").map(String::as_str) == Some("gpt-6-luna"));
    ensure!(dec_span.fields.get("attempt").map(String::as_str) == Some("1"));
    ensure!(dec_span.fields.get("question_count").map(String::as_str) == Some("2"));
    ensure!(dec_span.fields.get("served_tier").map(String::as_str) == Some("priority"));
    ensure!(dec_span.fields.get("status").map(String::as_str) == Some("200"));
    ensure!(dec_span.fields.get("input_tokens").map(String::as_str) == Some("22"));
    ensure!(dec_span.fields.get("cache_read_tokens").map(String::as_str) == Some("10"));
    ensure!(dec_span.fields.get("outcome").map(String::as_str) == Some("ok"));

    // ZERO prompt, answer, header, or API key text anywhere in tracing output!
    let rendered = collector.all_rendered();
    ensure!(
        !rendered.contains(prompt_canary)
            && !rendered.contains(answer_canary)
            && !rendered.contains(key_canary)
            && !rendered.contains("CANARY_HEADER_VAL"),
        "content or secret leaked into tracing output: {rendered}"
    );

    Ok(())
}

#[tokio::test]
async fn retried_attempt_records_response_on_call_span_and_rejects_untrusted_served_tier()
-> Result<()> {
    let err_body =
        Bytes::from_static(br#"{"error":{"message":"overloaded","type":"server_error"}}"#);
    let ok_body = Bytes::from(
        serde_json::json!({
            "id": "chatcmpl-retry-win",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "gpt-4o-mini",
            "service_tier": "untrusted tier with spaces and secret",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "won-on-retry"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}
        })
        .to_string(),
    );
    let http = TelemetryHttp::new(vec![
        (StatusCode::SERVICE_UNAVAILABLE, err_body),
        (StatusCode::OK, ok_body),
    ]);
    let model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http))
        .chat("gpt-4o-mini")
        .layer(
            rig_core::driver::RetryPolicy::new(2)
                .with_backoff(rig_core::driver::Backoff::fixed(std::time::Duration::ZERO)),
        );

    let collector = SpanCollector::default();
    let subscriber = tracing_subscriber::registry().with(collector.clone());
    let _guard = tracing::subscriber::set_default(subscriber);

    let resp = model
        .call(CompletionRequest::new("retry span test"))
        .await?;
    ensure!(resp.text() == "won-on-retry");

    let req_spans = collector.spans_named("provider_request");
    ensure!(req_spans.len() == 2, "expected 2 attempts: {req_spans:?}");
    let first = req_spans
        .first()
        .ok_or_else(|| anyhow::anyhow!("missing 1"))?;
    let second = req_spans
        .get(1)
        .ok_or_else(|| anyhow::anyhow!("missing 2"))?;
    ensure!(first.fields.get("attempt").map(String::as_str) == Some("1"));
    ensure!(first.fields.get("outcome").map(String::as_str) == Some("overloaded"));
    ensure!(second.fields.get("attempt").map(String::as_str) == Some("2"));
    ensure!(second.fields.get("outcome").map(String::as_str) == Some("ok"));
    ensure!(
        !second.fields.contains_key("served_tier"),
        "invalid served_tier string must be dropped: {:?}",
        second.fields
    );
    ensure!(
        !collector
            .all_rendered()
            .contains("untrusted tier with spaces"),
        "untrusted served_tier leaked into tracing"
    );

    // Exactly ONE GenAI completion span must exist, and it MUST carry the
    // winning retry's response id and token usage!
    let genai_spans: Vec<_> = collector
        .spans
        .lock()
        .map(|g| {
            g.iter()
                .filter(|s| s.fields.contains_key("gen_ai.operation.name"))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    ensure!(
        genai_spans.len() == 1,
        "expected exactly 1 GenAI span across retries, got {}",
        genai_spans.len()
    );
    let genai = genai_spans
        .first()
        .ok_or_else(|| anyhow::anyhow!("missing genai span"))?;
    ensure!(
        genai.fields.get("gen_ai.response.id").map(String::as_str) == Some("chatcmpl-retry-win"),
        "winning retry must record response_id on GenAI span: {:?}",
        genai.fields
    );
    ensure!(
        genai
            .fields
            .get("gen_ai.usage.input_tokens")
            .map(String::as_str)
            == Some("11"),
        "winning retry must record usage on GenAI span: {:?}",
        genai.fields
    );

    Ok(())
}
