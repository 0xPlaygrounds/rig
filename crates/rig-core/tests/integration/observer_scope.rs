//! Proof `P-X1` (rig-core scope): `observing` + `Observed<T>` across a
//! completion with retry after 503, a Decisions request, a spawned task with
//! its own scope, a dropped streamed response (`Interrupted`), and zero
//! header/key exposure or out-of-scope leakage.

use rig_core::wasm_compat::WasmBoxedStream;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, ensure};
use bytes::Bytes;
use futures::StreamExt as _;
use http::{Request, Response, StatusCode};
use rig_core::completion::CompletionRequest;
use rig_core::decision::{DecisionRequest, Question};
use rig_core::driver::{Backoff, RetryPolicy};
use rig_core::http_client::{DynHttpClient, Error, HttpClientExt, RequestBody};
use rig_core::observer::{CallId, Observation, Observed, Observer, observing};
use rig_core::providers::openai::OpenAIConfig;

#[derive(Debug, Clone)]
enum Recorded {
    Request {
        call: CallId,
        attempt: u32,
        body: String,
    },
    Status {
        call: CallId,
        attempt: u32,
        status: u16,
    },
    Chunk {
        call: CallId,
        attempt: u32,
        bytes: String,
    },
    Completed {
        call: CallId,
        attempt: u32,
    },
    Interrupted {
        call: CallId,
        attempt: u32,
    },
}

#[derive(Default)]
struct Recorder {
    events: Mutex<Vec<Recorded>>,
}

impl Recorder {
    fn snapshot(&self) -> Vec<Recorded> {
        self.events.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl Observer for Recorder {
    fn observe(&self, event: Observation<'_>) {
        let rec = match event {
            Observation::Request {
                call,
                attempt,
                body,
            } => Recorded::Request {
                call,
                attempt,
                body: String::from_utf8_lossy(body).into_owned(),
            },
            Observation::Status {
                call,
                attempt,
                status,
            } => Recorded::Status {
                call,
                attempt,
                status,
            },
            Observation::Chunk {
                call,
                attempt,
                bytes,
            } => Recorded::Chunk {
                call,
                attempt,
                bytes: String::from_utf8_lossy(bytes).into_owned(),
            },
            Observation::Completed { call, attempt } => Recorded::Completed { call, attempt },
            Observation::Interrupted { call, attempt } => Recorded::Interrupted { call, attempt },
        };
        if let Ok(mut g) = self.events.lock() {
            g.push(rec);
        }
    }
}

#[derive(Clone)]
struct ScriptedHttp {
    replies: Arc<Mutex<VecDeque<(StatusCode, Vec<Bytes>)>>>,
}

impl ScriptedHttp {
    fn new(replies: Vec<(StatusCode, Vec<Bytes>)>) -> Self {
        Self {
            replies: Arc::new(Mutex::new(VecDeque::from(replies))),
        }
    }
}

impl HttpClientExt for ScriptedHttp {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl std::future::Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + Send
    + 'static {
        let replies = Arc::clone(&self.replies);
        async move {
            let (status, chunks) = replies
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or((StatusCode::INTERNAL_SERVER_ERROR, vec![]));
            let is_sse = chunks
                .first()
                .is_some_and(|c| c.starts_with(b"event:") || c.starts_with(b"data:"));
            let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                Box::pin(futures::stream::iter(chunks.into_iter().map(Ok)));
            let mut builder = Response::builder()
                .status(status)
                .header("x-provider-secret", "SECRET_RESP_HDR_CANARY");
            if is_sse {
                builder = builder.header("content-type", "text/event-stream");
            } else {
                builder = builder.header("content-type", "application/json");
            }
            Ok(builder.body(stream)?)
        }
    }
}

fn openai_chat_ok(text: &str) -> Bytes {
    Bytes::from(
        serde_json::json!({
            "id": "chatcmpl-obs",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        })
        .to_string(),
    )
}

fn decisions_ok() -> Bytes {
    Bytes::from(
        serde_json::json!({
            "id": "dec-obs",
            "model": "gpt-6-luna",
            "answers": [{"type": "predicate", "name": "urgent", "probability": 0.9}],
            "usage": {"input_tokens": 4, "output_tokens": 0, "total_tokens": 4}
        })
        .to_string(),
    )
}

fn openai_chat_sse_two_chunks() -> Vec<Bytes> {
    let chunk1 = format!(
        "data: {}\n\n",
        serde_json::json!({
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "part-1"}, "finish_reason": null}]
        })
    );
    let chunk2 = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        serde_json::json!({
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "part-2"}, "finish_reason": "stop"}]
        })
    );
    vec![Bytes::from(chunk1), Bytes::from(chunk2)]
}

#[tokio::test]
async fn observing_scopes_completions_retries_decisions_spawned_tasks_and_drops() -> Result<()> {
    let api_key = "sk-canary-px1-header-secret-777";
    let http_main = ScriptedHttp::new(vec![
        // 1. Out-of-scope completion (must not be observed).
        (StatusCode::OK, vec![openai_chat_ok("outside")]),
        // 2. Observed completion: 503 (attempt 1) then 200 (attempt 2).
        (
            StatusCode::SERVICE_UNAVAILABLE,
            vec![Bytes::from_static(
                br#"{"error":{"message":"busy","type":"server_error"}}"#,
            )],
        ),
        (StatusCode::OK, vec![openai_chat_ok("after-retry")]),
        // 3. Observed Decisions call.
        (StatusCode::OK, vec![decisions_ok()]),
        // 4. Observed streamed completion dropped mid-stream -> Interrupted.
        (StatusCode::OK, openai_chat_sse_two_chunks()),
    ]);
    let http_spawned = ScriptedHttp::new(vec![(StatusCode::OK, vec![openai_chat_ok("spawned")])]);

    let make_client = |http: ScriptedHttp| {
        let observed = Observed::new(http);
        OpenAIConfig::new(api_key)
            .with_base_url("https://example.test/v1")
            .connect(DynHttpClient::new(observed))
    };

    let client_main = make_client(http_main);
    let client_spawned = make_client(http_spawned);

    let chat_model = client_main
        .chat("gpt-4o-mini")
        .layer(RetryPolicy::new(2).with_backoff(Backoff::fixed(Duration::ZERO)));
    let decide_model = client_main.decisions("gpt-6-luna");
    let spawned_model = client_spawned.chat("gpt-4o-mini");

    let obs_main = Arc::new(Recorder::default());
    let obs_spawned = Arc::new(Recorder::default());

    // 1. Outside `observing`: zero events recorded.
    let _ = chat_model.call(CompletionRequest::new("unscoped")).await?;
    ensure!(
        obs_main.snapshot().is_empty(),
        "calls outside `observing` must record nothing"
    );

    // 2. Inside `observing`: retry + Decisions + isolated spawned task + dropped stream.
    let obs_spawned_ref = Arc::clone(&obs_spawned);
    observing(Arc::clone(&obs_main) as Arc<dyn Observer>, async move {
        let resp = chat_model
            .call(CompletionRequest::new("main-completion"))
            .await?;
        ensure!(resp.text() == "after-retry");

        let decision = decide_model
            .call(DecisionRequest::new(
                "Caller asked for help.",
                vec![Question::predicate(
                    Some("urgent".into()),
                    "Is this urgent?",
                )],
            ))
            .await?;
        ensure!(decision.answers.len() == 1);

        let task = tokio::spawn(observing(
            Arc::clone(&obs_spawned_ref) as Arc<dyn Observer>,
            async move {
                spawned_model
                    .call(CompletionRequest::new("spawned-completion"))
                    .await
            },
        ));
        let spawned_resp = task.await??;
        ensure!(spawned_resp.text() == "spawned");

        let mut stream = chat_model.stream(CompletionRequest::new("dropped-stream"))?;
        let first = stream.next().await;
        ensure!(first.is_some());
        drop(stream);
        Ok::<(), anyhow::Error>(())
    })
    .await?;

    let main_events = obs_main.snapshot();
    let spawned_events = obs_spawned.snapshot();

    // Zero header or API key leaks anywhere.
    for ev in main_events.iter().chain(spawned_events.iter()) {
        let rendered = format!("{ev:?}");
        ensure!(
            !rendered.contains(api_key) && !rendered.contains("SECRET_RESP_HDR_CANARY"),
            "credential or header leaked into observation: {rendered}"
        );
    }

    // Spawned task isolated from main observer and vice versa.
    ensure!(!main_events.iter().any(
        |e| matches!(e, Recorded::Request { body, .. } if body.contains("spawned-completion"))
    ));
    ensure!(spawned_events.iter().any(
        |e| matches!(e, Recorded::Request { body, .. } if body.contains("spawned-completion"))
    ));
    ensure!(
        !spawned_events.iter().any(
            |e| matches!(e, Recorded::Request { body, .. } if body.contains("main-completion"))
        )
    );

    // Retry attempts share one CallId with distinct attempt ordinals (1 -> 503, 2 -> 200).
    let attempt1 = main_events.iter().find_map(|e| match e {
        Recorded::Request {
            call,
            attempt: 1,
            body,
        } if body.contains("main-completion") => Some(*call),
        _ => None,
    });
    let retry_call = attempt1.ok_or_else(|| anyhow::anyhow!("missing attempt 1"))?;
    ensure!(main_events.iter().any(|e| matches!(
        e,
        Recorded::Status {
            call,
            attempt: 1,
            status: 503
        } if *call == retry_call
    )));
    ensure!(main_events.iter().any(|e| matches!(
        e,
        Recorded::Request {
            call,
            attempt: 2,
            body
        } if *call == retry_call && body.contains("main-completion")
    )));
    ensure!(main_events.iter().any(|e| matches!(
        e,
        Recorded::Chunk { call, attempt: 2, bytes }
            if *call == retry_call && bytes.contains("after-retry")
    )));
    ensure!(main_events.iter().any(|e| matches!(
        e,
        Recorded::Completed { call, attempt: 2 } if *call == retry_call
    )));

    // Decisions call has its own distinct CallId and completes cleanly.
    let decide_call = main_events
        .iter()
        .find_map(|e| match e {
            Recorded::Request {
                call,
                attempt: 1,
                body,
            } if body.contains("Is this urgent?") => Some(*call),
            _ => None,
        })
        .ok_or_else(|| anyhow::anyhow!("missing Decisions observation"))?;
    ensure!(decide_call != retry_call);
    ensure!(main_events.iter().any(|e| matches!(
        e,
        Recorded::Completed { call, attempt: 1 } if *call == decide_call
    )));

    // Dropped stream has its own CallId and emits Interrupted (never Completed).
    let dropped_call = main_events
        .iter()
        .find_map(|e| match e {
            Recorded::Request {
                call,
                attempt: 1,
                body,
            } if body.contains("dropped-stream") => Some(*call),
            _ => None,
        })
        .ok_or_else(|| anyhow::anyhow!("missing dropped stream observation"))?;
    ensure!(dropped_call != retry_call && dropped_call != decide_call);
    ensure!(main_events.iter().any(|e| matches!(
        e,
        Recorded::Interrupted { call, attempt: 1 } if *call == dropped_call
    )));
    ensure!(!main_events.iter().any(|e| matches!(
        e,
        Recorded::Completed { call, .. } if *call == dropped_call
    )));

    Ok(())
}
