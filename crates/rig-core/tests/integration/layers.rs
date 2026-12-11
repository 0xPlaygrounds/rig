//! Proof `P-X2` & `P-D3` (and Spike S1): shared `PermitPool` (pool of 1),
//! `Deadline::total` counting permit wait, `Retry` with backoff (`retries: 0`
//! and `retries: 3`), spent-quota 429 never retried, `Hedge` (900ms / 4s) on
//! a 1-permit pool without deadlocking, identical hedged request bytes, and
//! distinct `attempt` ordinals in both `Observed` and `provider_request` spans.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::task::Waker;
use std::time::Duration;

use anyhow::{Result, ensure};
use bytes::Bytes;
use futures::StreamExt as _;
use http::{Request, Response, StatusCode};
use rig_core::ProviderError;
use rig_core::completion::CompletionRequest;
use rig_core::decision::{DecisionRequest, Question};
use rig_core::driver::{
    Backoff, Deadline, Hedge, PermitPool, Permits, PolicyClock, Retry, RetryPolicy,
};
use rig_core::error::FailureClass;
use rig_core::http_client::{BoxedStream, DynHttpClient, HttpClientExt, RequestBody};
use rig_core::observer::{AttemptMeta, Observation, Observed, Observer, observing};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::wasm_compat::WasmBoxedFuture;

#[derive(Clone, Default)]
struct ManualClock {
    inner: Arc<Mutex<ClockState>>,
}

#[derive(Default)]
struct ClockState {
    now: Duration,
    waiters: Vec<(Duration, Waker)>,
}

impl ManualClock {
    fn advance(&self, by: Duration) {
        let ready = {
            let mut st = self.inner.lock().ok();
            let Some(st) = st.as_deref_mut() else {
                return;
            };
            st.now = st.now.saturating_add(by);
            let now = st.now;
            let mut ready = Vec::new();
            let mut idx = 0;
            while idx < st.waiters.len() {
                if st.waiters.get(idx).is_some_and(|(at, _)| *at <= now) {
                    ready.push(st.waiters.swap_remove(idx).1);
                } else {
                    idx = idx.saturating_add(1);
                }
            }
            ready
        };
        for waker in ready {
            waker.wake();
        }
    }
}

impl PolicyClock for ManualClock {
    fn now(&self) -> Duration {
        self.inner.lock().map(|st| st.now).unwrap_or_default()
    }

    fn sleep_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
        let inner = Arc::clone(&self.inner);
        Box::pin(std::future::poll_fn(move |cx| {
            let Ok(mut st) = inner.lock() else {
                return std::task::Poll::Ready(());
            };
            if st.now >= at {
                return std::task::Poll::Ready(());
            }
            st.waiters.push((at, cx.waker().clone()));
            std::task::Poll::Pending
        }))
    }
}

enum ScriptStep {
    Immediate(StatusCode, Bytes),
    Delayed {
        delay: Duration,
        status: StatusCode,
        body: Bytes,
    },
    Hang,
}

#[derive(Clone)]
struct ClockedHttp {
    clock: ManualClock,
    steps: Arc<Mutex<VecDeque<ScriptStep>>>,
    seen: Arc<Mutex<Vec<(Duration, Option<AttemptMeta>, Vec<u8>)>>>,
}

impl ClockedHttp {
    fn new(clock: ManualClock, steps: Vec<ScriptStep>) -> Self {
        Self {
            clock,
            steps: Arc::new(Mutex::new(VecDeque::from(steps))),
            seen: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn seen(&self) -> Vec<(Duration, Option<AttemptMeta>, Vec<u8>)> {
        self.seen.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl HttpClientExt for ClockedHttp {
    fn send(
        &self,
        req: Request<RequestBody>,
    ) -> impl std::future::Future<Output = rig_core::http_client::Result<Response<BoxedStream>>>
    + Send
    + 'static {
        let clock = self.clock.clone();
        let steps = Arc::clone(&self.steps);
        let seen = Arc::clone(&self.seen);
        async move {
            let meta = req.extensions().get::<AttemptMeta>().copied();
            let body_bytes = match req.body() {
                RequestBody::Bytes(b) => b.to_vec(),
                RequestBody::Multipart(_) => Vec::new(),
            };
            let sent_at = clock.now();
            if let Ok(mut g) = seen.lock() {
                g.push((sent_at, meta, body_bytes));
            }
            let step = steps
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or(ScriptStep::Hang);
            match step {
                ScriptStep::Immediate(status, body) => {
                    let stream: BoxedStream = Box::pin(futures::stream::iter([Ok(body)]));
                    Ok(Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(stream)?)
                }
                ScriptStep::Delayed {
                    delay,
                    status,
                    body,
                } => {
                    let due = sent_at.saturating_add(delay);
                    clock.sleep_until(due).await;
                    let stream: BoxedStream = Box::pin(futures::stream::iter([Ok(body)]));
                    Ok(Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(stream)?)
                }
                ScriptStep::Hang => {
                    std::future::pending::<()>().await;
                    let stream: BoxedStream = Box::pin(futures::stream::empty());
                    Ok(Response::builder().status(StatusCode::OK).body(stream)?)
                }
            }
        }
    }
}

fn chat_ok(text: &str) -> Bytes {
    Bytes::from(
        serde_json::json!({
            "id": "chatcmpl-layer",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        })
        .to_string(),
    )
}

fn decide_ok(probability: f64) -> Bytes {
    Bytes::from(
        serde_json::json!({
            "id": "dec-layer",
            "model": "gpt-6-luna",
            "answers": [{"type": "predicate", "name": "ok", "probability": probability}],
            "usage": {"input_tokens": 6, "output_tokens": 0, "total_tokens": 6}
        })
        .to_string(),
    )
}

#[derive(Default)]
struct AttemptRecorder {
    attempts: Mutex<Vec<u32>>,
}

impl Observer for AttemptRecorder {
    fn observe(&self, event: Observation<'_>) {
        if let Observation::Request { attempt, .. } = event
            && let Ok(mut g) = self.attempts.lock()
        {
            g.push(attempt);
        }
    }
}

#[tokio::test]
async fn retry_backoff_zero_vs_three_and_spent_quota_never_retried() -> Result<()> {
    // 1. retries = 3: 503 -> wait 100ms -> 503 -> wait 200ms -> 200.
    let clock = ManualClock::default();
    let http = ClockedHttp::new(
        clock.clone(),
        vec![
            ScriptStep::Immediate(
                StatusCode::SERVICE_UNAVAILABLE,
                Bytes::from_static(br#"{"error":{"message":"busy","type":"server_error"}}"#),
            ),
            ScriptStep::Immediate(
                StatusCode::SERVICE_UNAVAILABLE,
                Bytes::from_static(br#"{"error":{"message":"busy2","type":"server_error"}}"#),
            ),
            ScriptStep::Immediate(StatusCode::OK, chat_ok("recovered")),
        ],
    );
    let recorder = Arc::new(AttemptRecorder::default());
    let model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(Observed::new(http.clone())))
        .chat("gpt-4o-mini")
        .with_clock(Arc::new(clock.clone()))
        .layer(Retry::policy(RetryPolicy::new(3).with_backoff(
            Backoff::exponential(Duration::from_millis(100), Duration::from_secs(1)),
        )));

    let call = observing(
        Arc::clone(&recorder) as Arc<dyn Observer>,
        model.call(CompletionRequest::new("hello")),
    );
    tokio::pin!(call);

    // Poll until first retry backoff (100ms).
    let polled = futures::future::poll_fn(|cx| {
        let _ = call.as_mut().poll(cx);
        std::task::Poll::Ready(())
    });
    polled.await;
    ensure!(http.seen().len() == 1);

    // 99ms: still waiting.
    clock.advance(Duration::from_millis(99));
    tokio::task::yield_now().await;
    ensure!(http.seen().len() == 1);

    // 100ms: attempt 2 sent, fails with 503 -> enters 200ms backoff.
    clock.advance(Duration::from_millis(1));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut call).await;
    ensure!(http.seen().len() == 2);

    // 200ms later (t = 300ms): attempt 3 sent and succeeds!
    clock.advance(Duration::from_millis(200));
    let resp = call.await?;
    ensure!(resp.text() == "recovered");
    let attempts = recorder
        .attempts
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    ensure!(
        attempts == vec![1, 2, 3],
        "observer must see distinct attempts [1, 2, 3], got {attempts:?}"
    );

    // 2. retries = 0: 503 fails immediately after 1 send (no retries).
    let clock0 = ManualClock::default();
    let http0 = ClockedHttp::new(
        clock0.clone(),
        vec![ScriptStep::Immediate(
            StatusCode::SERVICE_UNAVAILABLE,
            Bytes::from_static(br#"{"error":{"message":"busy"}}"#),
        )],
    );
    let model0 = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http0.clone()))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock0))
        .layer(Retry::policy(RetryPolicy::new(0)));
    let err = model0
        .call(DecisionRequest::new(
            "hi",
            vec![Question::predicate(Some("ok".into()), "ok?")],
        ))
        .await;
    ensure!(err.is_err() && http0.seen().len() == 1);

    // 3. Spent-quota 429 (`insufficient_quota`) is FailureClass::Final and NEVER retried,
    //    even with retries = 3 on Decisions!
    let clock_q = ManualClock::default();
    let http_q = ClockedHttp::new(
        clock_q.clone(),
        vec![ScriptStep::Immediate(
            StatusCode::TOO_MANY_REQUESTS,
            Bytes::from_static(
                br#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}"#,
            ),
        )],
    );
    let model_q = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http_q.clone()))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock_q))
        .layer(Retry::policy(
            RetryPolicy::new(3).with_backoff(Backoff::fixed(Duration::ZERO)),
        ));
    let quota_err = model_q
        .call(DecisionRequest::new(
            "hi",
            vec![Question::predicate(Some("ok".into()), "ok?")],
        ))
        .await;
    let Err(err) = quota_err else {
        anyhow::bail!("expected spent-quota error");
    };
    ensure!(
        err.failure_class() == FailureClass::Final,
        "insufficient_quota must be Final, got {:?}",
        err.failure_class()
    );
    ensure!(
        http_q.seen().len() == 1,
        "insufficient_quota must NEVER be retried, saw {} sends",
        http_q.seen().len()
    );
    Ok(())
}

#[tokio::test]
async fn pool_of_one_with_hedge_never_deadlocks_sends_identical_request_and_honors_total()
-> Result<()> {
    // 1. Pool of 1 + Hedge { after: 900ms, total: 4s }:
    //    Attempt 1 takes 3s, Attempt 2 launches at 900ms and finishes at 1100ms -> Attempt 2 wins!
    let clock = ManualClock::default();
    let pool = PermitPool::new(1);
    let http = ClockedHttp::new(
        clock.clone(),
        vec![
            ScriptStep::Delayed {
                delay: Duration::from_secs(3),
                status: StatusCode::OK,
                body: decide_ok(0.1),
            },
            ScriptStep::Delayed {
                delay: Duration::from_millis(200),
                status: StatusCode::OK,
                body: decide_ok(0.95),
            },
        ],
    );
    let recorder = Arc::new(AttemptRecorder::default());
    let model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(Observed::new(http.clone())))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock.clone()))
        .layer(Permits::shared(pool.clone()))
        .layer(Deadline::total(Duration::from_secs(8)))
        .layer(Hedge::after(Duration::from_millis(900)).with_total(Duration::from_secs(4)));

    let fut = observing(
        Arc::clone(&recorder) as Arc<dyn Observer>,
        model.call(DecisionRequest::new(
            "check hedge",
            vec![Question::predicate(Some("ok".into()), "ok?")],
        )),
    );
    tokio::pin!(fut);

    // First poll acquires the sole permit and launches Attempt 1.
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut).await;
    ensure!(pool.available() == 0, "permit must be held while racing");
    ensure!(http.seen().len() == 1);

    // At 899ms: still only Attempt 1.
    clock.advance(Duration::from_millis(899));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut).await;
    ensure!(http.seen().len() == 1);

    // At 900ms: Attempt 2 (hedge) launches under the SAME permit (zero deadlock!).
    clock.advance(Duration::from_millis(1));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut).await;
    ensure!(
        http.seen().len() == 2,
        "hedge must launch at 900ms on a 1-permit pool"
    );

    // At 1100ms: Attempt 2 finishes first and wins!
    clock.advance(Duration::from_millis(200));
    let resp = fut.await?;
    ensure!(
        matches!(
            resp.answers.first(),
            Some(rig_core::decision::Answer::Predicate { probability, .. }) if *probability > 0.9
        ),
        "faster hedge response must win: {:?}",
        resp.answers
    );
    ensure!(
        pool.available() == 1,
        "permit must be released once hedged call finishes"
    );

    // Verify both requests carried IDENTICAL body bytes and distinct attempt ordinals (1 and 2).
    let seen = http.seen();
    let first = seen.first().ok_or_else(|| anyhow::anyhow!("missing 1"))?;
    let second = seen.get(1).ok_or_else(|| anyhow::anyhow!("missing 2"))?;
    ensure!(
        first.2 == second.2,
        "hedge must send the exact identical request body"
    );
    ensure!(
        second.0 == Duration::from_millis(900),
        "hedge must fire at 900ms, fired at {:?}",
        second.0
    );
    let attempts = recorder
        .attempts
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    ensure!(
        attempts == vec![1, 2],
        "expected attempts [1, 2]: {attempts:?}"
    );

    // 2. Neither attempt responds by hedge total (4s) -> fails with TimedOut(4s) and releases permit.
    let clock2 = ManualClock::default();
    let http2 = ClockedHttp::new(clock2.clone(), vec![ScriptStep::Hang, ScriptStep::Hang]);
    let model2 = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http2.clone()))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock2.clone()))
        .layer(Permits::shared(pool.clone()))
        .layer(Hedge::after(Duration::from_millis(900)).with_total(Duration::from_secs(4)));
    let fut2 = model2.call(DecisionRequest::new(
        "timeout hedge",
        vec![Question::predicate(Some("ok".into()), "ok?")],
    ));
    tokio::pin!(fut2);
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut2).await;
    clock2.advance(Duration::from_millis(900));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut2).await;
    ensure!(http2.seen().len() == 2);
    clock2.advance(Duration::from_millis(3100));
    let timed_out = fut2.await;
    ensure!(
        matches!(timed_out, Err(ProviderError::TimedOut(d)) if d == Duration::from_secs(4)),
        "expected TimedOut(4s), got {timed_out:?}"
    );
    ensure!(pool.available() == 1);

    Ok(())
}

#[tokio::test]
async fn shared_permit_wait_counts_against_deadline_and_stream_drop_releases_permit() -> Result<()>
{
    let clock = ManualClock::default();
    let pool = PermitPool::new(1);

    // Hold the sole permit via an active streamed completion.
    let http_chat = ClockedHttp::new(clock.clone(), vec![ScriptStep::Hang]);
    let chat_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http_chat))
        .chat("gpt-4o-mini")
        .with_clock(Arc::new(clock.clone()))
        .layer(Permits::shared(pool.clone()));

    let http_decide = ClockedHttp::new(
        clock.clone(),
        vec![ScriptStep::Immediate(StatusCode::OK, decide_ok(0.9))],
    );
    let decide_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http_decide.clone()))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock.clone()))
        .layer(Permits::shared(pool.clone()))
        .layer(Deadline::total(Duration::from_secs(2)));

    // Start streaming completion -> acquires the 1 shared permit.
    let mut chat_stream = chat_model.stream(CompletionRequest::new("hold permit"))?;
    let _ = tokio::time::timeout(Duration::from_millis(20), chat_stream.next()).await;
    ensure!(pool.available() == 0);

    // Start Decisions call on the SAME pool with Deadline::total(2s) -> waits for permit.
    let decide_fut = decide_model.call(DecisionRequest::new(
        "blocked by permit",
        vec![Question::predicate(Some("ok".into()), "ok?")],
    ));
    tokio::pin!(decide_fut);
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut decide_fut).await;
    ensure!(
        http_decide.seen().is_empty(),
        "blocked call must not send before acquiring permit"
    );

    // Advance 2s while permit is still held -> fails at deadline without sending!
    clock.advance(Duration::from_secs(2));
    let res = decide_fut.await;
    ensure!(
        matches!(res, Err(ProviderError::TimedOut(d)) if d == Duration::from_secs(2)),
        "permit wait must time out at total deadline: {res:?}"
    );
    ensure!(http_decide.seen().is_empty());

    // Dropping the unfinished chat stream releases the permit immediately so a
    // subsequent Decisions call succeeds!
    drop(chat_stream);
    ensure!(
        pool.available() == 1,
        "dropping an unfinished stream must release its permit immediately"
    );
    let ok = decide_model
        .call(DecisionRequest::new(
            "now unblocked",
            vec![Question::predicate(Some("ok".into()), "ok?")],
        ))
        .await?;
    ensure!(ok.answers.len() == 1);
    ensure!(pool.available() == 1);

    Ok(())
}
