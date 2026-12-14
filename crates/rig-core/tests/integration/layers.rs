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
use rig_core::driver::{Backoff, Deadline, Hedge, PermitPool, PolicyClock, RetryPolicy};
use rig_core::error::FailureClass;
use rig_core::http_client::{DynHttpClient, Error, HttpClientExt, RequestBody};
use rig_core::observer::{AttemptMeta, Observation, Observed, Observer, observing};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::wasm_compat::{WasmBoxedFuture, WasmBoxedStream};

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
    fn system_time(&self) -> std::time::SystemTime {
        std::time::UNIX_EPOCH + self.now()
    }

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
    RateLimited {
        delay: Duration,
        retry_after: String,
    },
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
    ) -> impl std::future::Future<
        Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
    > + Send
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
                    let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                        Box::pin(futures::stream::iter([Ok(body)]));
                    Ok(Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(stream)?)
                }
                ScriptStep::RateLimited { delay, retry_after } => {
                    clock.sleep_until(sent_at.saturating_add(delay)).await;
                    let body = Bytes::from_static(b"private: try again in 9s");
                    let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                        Box::pin(futures::stream::iter([Ok(body)]));
                    Ok(Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .header("retry-after", retry_after)
                        .body(stream)?)
                }
                ScriptStep::Delayed {
                    delay,
                    status,
                    body,
                } => {
                    let due = sent_at.saturating_add(delay);
                    clock.sleep_until(due).await;
                    let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                        Box::pin(futures::stream::iter([Ok(body)]));
                    Ok(Response::builder()
                        .status(status)
                        .header("content-type", "application/json")
                        .body(stream)?)
                }
                ScriptStep::Hang => {
                    std::future::pending::<()>().await;
                    let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                        Box::pin(futures::stream::empty());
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
async fn scrubbed_dates_use_reply_time_and_must_fit_strictly_before_the_deadline() -> Result<()> {
    use std::task::Poll::Ready;

    let delay = Duration::from_secs(1);
    let wait = Duration::from_secs(5);
    let due = delay + wait;
    for budget_ms in [5999, 6000, 6001] {
        let clock = ManualClock::default();
        let limited = ScriptStep::RateLimited {
            delay,
            retry_after: httpdate::fmt_http_date(clock.system_time() + due),
        };
        let success = ScriptStep::Immediate(StatusCode::OK, decide_ok(0.9));
        let http = ClockedHttp::new(clock.clone(), vec![limited, success]);
        let budget = Duration::from_millis(budget_ms);
        let model = OpenAIConfig::new("sk-test")
            .with_base_url("https://example.test/v1")
            .connect(DynHttpClient::new(http.clone()))
            .decisions("gpt-6-luna")
            .with_clock(Arc::new(clock.clone()))
            .layer(Deadline::total(budget))
            .layer(RetryPolicy::new(1).with_backoff(Backoff::fixed(Duration::ZERO)))
            .erase();
        let call = model.call(DecisionRequest::new(
            "retry-after",
            vec![Question::predicate(Some("ok".into()), "ok?")],
        ));
        tokio::pin!(call);
        ensure!(futures::poll!(&mut call).is_pending());
        clock.advance(delay);
        if budget <= due {
            let Ready(Err(error)) = futures::poll!(&mut call) else {
                anyhow::bail!("expected the original 429 with {budget_ms}ms budget");
            };
            let report = error.report();
            ensure!(report.http_status == Some(429) && http.seen().len() == 1);
            ensure!(report.retry_after(clock.system_time()) == Some(wait));
            ensure!(report.provider_response_headers().is_none());
            ensure!(!format!("{report:?}").contains("private"));
        } else {
            ensure!(futures::poll!(&mut call).is_pending());
            let tick = Duration::from_millis(1);
            clock.advance(wait.saturating_sub(tick));
            ensure!(futures::poll!(&mut call).is_pending() && http.seen().len() == 1);
            clock.advance(tick);
            ensure!(matches!(futures::poll!(&mut call), Ready(Ok(_))));
            ensure!(http.seen().get(1).is_some_and(|(at, _, _)| *at == due));
        }
    }
    Ok(())
}

#[tokio::test]
async fn omitted_retry_delay_distinguishes_deadline_from_exhaustion() -> Result<()> {
    use std::task::Poll::Ready;

    let first = Duration::from_millis(40);
    let second = Duration::from_millis(80);
    let status = StatusCode::SERVICE_UNAVAILABLE;
    let body = Bytes::from_static(br#"{"error":{"message":"busy"}}"#);
    let busy = || ScriptStep::Immediate(status, body.clone());
    for (retries, total_ms, expected) in [
        (2, 120, Some(second)),
        (2, 119, Some(second)),
        (1, 120, None),
    ] {
        for read_error in [false, true] {
            let clock = ManualClock::default();
            let http = ClockedHttp::new(clock.clone(), vec![busy(), busy()]);
            let model = OpenAIConfig::new("sk-test")
                .with_base_url("https://example.test/v1")
                .connect(DynHttpClient::new(http.clone()))
                .chat("gpt-4o-mini")
                .with_clock(Arc::new(clock.clone()))
                .layer(Deadline::total(Duration::from_millis(total_ms)))
                .layer(RetryPolicy::new(retries).with_backoff(Backoff::exponential(first, second)));
            let mut stream = model.stream(CompletionRequest::new("hello"))?;
            ensure!(futures::poll!(stream.next()).is_pending());
            ensure!(http.seen().len() == 1);
            clock.advance(first);
            if read_error {
                let Ready(Some(Err(error))) = futures::poll!(stream.next()) else {
                    anyhow::bail!("expected the second 503 without another wait");
                };
                ensure!(error.provider_response_status() == Some(status));
                clock.advance(Duration::from_secs(1));
            }
            let finish = stream.finish_with_omitted_retry_delay();
            tokio::pin!(finish);
            let Ready(Err((error, omitted))) = futures::poll!(&mut finish) else {
                anyhow::bail!("expected the original failure immediately");
            };
            ensure!(error.provider_response_status() == Some(status));
            ensure!(
                omitted == expected,
                "{retries} retries, {total_ms}ms: {omitted:?}"
            );
            let sends = http.seen();
            ensure!(sends.len() == 2);
            ensure!(sends.get(1).is_some_and(|(at, _, _)| *at == first));
        }
    }
    Ok(())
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
        .layer(RetryPolicy::new(3).with_backoff(Backoff::exponential(
            Duration::from_millis(100),
            Duration::from_secs(1),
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
        .layer(RetryPolicy::new(0));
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
        .layer(RetryPolicy::new(3).with_backoff(Backoff::fixed(Duration::ZERO)));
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
        .layer(pool.clone())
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
        .layer(pool.clone())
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
        .layer(pool.clone());

    let http_decide = ClockedHttp::new(
        clock.clone(),
        vec![ScriptStep::Immediate(StatusCode::OK, decide_ok(0.9))],
    );
    let decide_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http_decide.clone()))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock.clone()))
        .layer(pool.clone())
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

#[tokio::test]
async fn permit_pool_double_release_wakes_both_queued_waiters() -> Result<()> {
    let pool = PermitPool::new(2);
    let p1 = pool.try_acquire().ok_or_else(|| anyhow::anyhow!("p1"))?;
    let p2 = pool.try_acquire().ok_or_else(|| anyhow::anyhow!("p2"))?;

    let mut w1 = pool.acquire();
    let mut w2 = pool.acquire();
    let wake_count_1 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let wake_count_2 = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    struct CountWake(Arc<std::sync::atomic::AtomicUsize>);
    impl std::task::Wake for CountWake {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    let waker1 = Waker::from(Arc::new(CountWake(Arc::clone(&wake_count_1))));
    let waker2 = Waker::from(Arc::new(CountWake(Arc::clone(&wake_count_2))));
    let mut cx1 = std::task::Context::from_waker(&waker1);
    let mut cx2 = std::task::Context::from_waker(&waker2);

    ensure!(std::pin::Pin::new(&mut w1).poll(&mut cx1).is_pending());
    ensure!(std::pin::Pin::new(&mut w2).poll(&mut cx2).is_pending());

    // Release BOTH permits before either waiter polls.
    drop(p1);
    drop(p2);

    // Waiter 1 takes its permit and MUST wake Waiter 2 for the remaining permit.
    let got1 = std::pin::Pin::new(&mut w1).poll(&mut cx1);
    ensure!(got1.is_ready(), "first waiter must acquire");
    ensure!(
        wake_count_2.load(std::sync::atomic::Ordering::SeqCst) >= 1,
        "second waiter must be woken when remaining permits are available"
    );
    let got2 = std::pin::Pin::new(&mut w2).poll(&mut cx2);
    ensure!(got2.is_ready(), "second waiter must acquire");
    drop((got1, got2));
    ensure!(pool.available() == 2);
    Ok(())
}

#[tokio::test]
async fn unary_fold_failure_lets_hedge_win_and_retry_after_survives_scrubbing() -> Result<()> {
    // 1. Primary returns 200 OK with empty answers (fails DecideFold::finish),
    //    hedge returns valid 200 OK -> hedge wins!
    let clock = ManualClock::default();
    let bad_empty_answers = Bytes::from(
        serde_json::json!({
            "id": "dec-bad",
            "model": "gpt-6-luna",
            "answers": []
        })
        .to_string(),
    );
    let http = ClockedHttp::new(
        clock.clone(),
        vec![
            ScriptStep::Delayed {
                delay: Duration::from_millis(600),
                status: StatusCode::OK,
                body: bad_empty_answers,
            },
            ScriptStep::Delayed {
                delay: Duration::from_millis(200),
                status: StatusCode::OK,
                body: decide_ok(0.88),
            },
        ],
    );
    let model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock.clone()))
        .layer(Hedge::after(Duration::from_millis(500)));
    let fut = model.call(DecisionRequest::new(
        "unary fold hedge",
        vec![Question::predicate(Some("ok".into()), "ok?")],
    ));
    tokio::pin!(fut);
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut).await;
    // Launch hedge at 500ms.
    clock.advance(Duration::from_millis(500));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut).await;
    // Primary finishes at 600ms with mismatched answers -> fails pre-commit; hedge still alive!
    clock.advance(Duration::from_millis(100));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut).await;
    // Hedge finishes at 700ms with valid answer -> wins!
    clock.advance(Duration::from_millis(100));
    let resp = fut.await?;
    ensure!(resp.answers.len() == 1);

    // 2. Decisions 429 with `Retry-After: 2` honors the 2s wait even after scrubbing,
    //    and a huge `Retry-After: 1e19` exceeding Deadline returns the 429 without panicking.
    #[derive(Clone)]
    struct RetryAfterHttp {
        retry_after: &'static str,
        seen_at: Arc<Mutex<Vec<Duration>>>,
        clock: ManualClock,
        fail_first_only: bool,
    }
    impl HttpClientExt for RetryAfterHttp {
        fn send(
            &self,
            _req: Request<RequestBody>,
        ) -> impl std::future::Future<
            Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
        > + Send
        + 'static {
            let retry_after = self.retry_after;
            let seen_at = Arc::clone(&self.seen_at);
            let clock = self.clock.clone();
            let fail_first_only = self.fail_first_only;
            async move {
                let count = {
                    let mut g = seen_at.lock().ok();
                    if let Some(v) = g.as_deref_mut() {
                        v.push(clock.now());
                        v.len()
                    } else {
                        1
                    }
                };
                if count == 1 || !fail_first_only {
                    let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                        Box::pin(futures::stream::iter([Ok(Bytes::from_static(
                            br#"{"error":{"message":"slow down secret"}}"#,
                        ))]));
                    Ok(Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .header("retry-after", retry_after)
                        .header("content-type", "application/json")
                        .body(stream)?)
                } else {
                    let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                        Box::pin(futures::stream::iter([Ok(decide_ok(0.9))]));
                    Ok(Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(stream)?)
                }
            }
        }
    }

    let clock_ra = ManualClock::default();
    let seen_ra = Arc::new(Mutex::new(Vec::new()));
    let ra_http = RetryAfterHttp {
        retry_after: "2",
        seen_at: Arc::clone(&seen_ra),
        clock: clock_ra.clone(),
        fail_first_only: true,
    };
    let ra_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(ra_http))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock_ra.clone()))
        .layer(RetryPolicy::new(2).with_backoff(Backoff::fixed(Duration::from_millis(50))));
    let fut_ra = ra_model.call(DecisionRequest::new(
        "retry-after",
        vec![Question::predicate(Some("ok".into()), "ok?")],
    ));
    tokio::pin!(fut_ra);
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut_ra).await;
    // At 1s (well past 50ms backoff, before 2s Retry-After): still only 1 send!
    clock_ra.advance(Duration::from_secs(1));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut fut_ra).await;
    ensure!(seen_ra.lock().map(|g| g.len()).unwrap_or(0) == 1);
    // At 2s: retry fires and succeeds!
    clock_ra.advance(Duration::from_secs(1));
    let resp_ra = fut_ra.await?;
    ensure!(resp_ra.answers.len() == 1);

    // Huge Retry-After (1e19) with a 5s deadline fails immediately with the scrubbed 429 (no panic!).
    let clock_huge = ManualClock::default();
    let huge_http = RetryAfterHttp {
        retry_after: "1e19",
        seen_at: Arc::new(Mutex::new(Vec::new())),
        clock: clock_huge.clone(),
        fail_first_only: false,
    };
    let huge_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(huge_http))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock_huge))
        .layer(Deadline::total(Duration::from_secs(5)))
        .layer(RetryPolicy::new(2));
    let huge_err = huge_model
        .call(DecisionRequest::new(
            "huge retry-after",
            vec![Question::predicate(Some("ok".into()), "ok?")],
        ))
        .await;
    let Err(err) = huge_err else {
        anyhow::bail!("expected 429 error");
    };
    ensure!(err.failure_class() == FailureClass::RateLimited);
    ensure!(!err.to_string().contains("slow down secret"));

    Ok(())
}

#[tokio::test]
async fn post_commit_deadline_preserves_delivered_partial_state() -> Result<()> {
    #[derive(Clone)]
    struct OneChunkThenHang;
    impl HttpClientExt for OneChunkThenHang {
        #[allow(clippy::manual_async_fn)]
        fn send(
            &self,
            _req: Request<RequestBody>,
        ) -> impl std::future::Future<
            Output = Result<Response<WasmBoxedStream<'static, Result<Bytes, Error>>>, Error>,
        > + Send
        + 'static {
            async move {
                let first = Bytes::from(format!(
                    "data: {}\n\n",
                    serde_json::json!({
                        "id": "chatcmpl-partial",
                        "object": "chat.completion.chunk",
                        "created": 1_700_000_000,
                        "model": "gpt-4o-mini",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "already-delivered"}, "finish_reason": null}]
                    })
                ));
                let stream: WasmBoxedStream<'static, Result<Bytes, Error>> =
                    Box::pin(async_stream::stream! {
                        yield Ok(first);
                        std::future::pending::<()>().await;
                    });
                Ok(Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .header("x-request-id", "req-keep-me")
                    .body(stream)?)
            }
        }
    }

    let clock = ManualClock::default();
    let model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(OneChunkThenHang))
        .chat("gpt-4o-mini")
        .with_clock(Arc::new(clock.clone()))
        .layer(Deadline::total(Duration::from_secs(2)));

    let mut stream = model.stream(CompletionRequest::new("partial"))?;
    let mut saw_text = false;
    for _ in 0..4 {
        let item = stream
            .next()
            .await
            .ok_or_else(|| anyhow::anyhow!("expected event"))??;
        if matches!(
            item,
            rig_core::streaming::Item::Event(rig_core::streaming::StreamEvent::Text { ref text, .. })
                if text == "already-delivered"
        ) {
            saw_text = true;
            break;
        }
    }
    ensure!(saw_text, "expected delivered text event before timeout");

    // Advance past total deadline while stream is committed and waiting.
    let next_fut = stream.next();
    tokio::pin!(next_fut);
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut next_fut).await;
    clock.advance(Duration::from_secs(2));
    let timeout_item = next_fut
        .await
        .ok_or_else(|| anyhow::anyhow!("expected timeout item"))?;
    ensure!(matches!(timeout_item, Err(ProviderError::TimedOut(d)) if d == Duration::from_secs(2)));

    // Delivered content MUST still be present in `partial()`!
    let partial = stream.partial();
    ensure!(
        partial.text() == "already-delivered",
        "post-commit deadline must preserve delivered partial content, got {:?}",
        partial.text()
    );
    Ok(())
}

#[tokio::test]
async fn spurious_early_timer_rearms_deadline_and_hedge() -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Clock whose first `sleep` resolves early (half the requested delay)
    /// before `now` actually reaches the deadline, exercising timer re-arming
    /// without losing wakeups.
    #[derive(Clone)]
    struct EarlyOnceClock {
        inner: ManualClock,
        early_fires: Arc<AtomicUsize>,
    }

    impl EarlyOnceClock {
        fn new(inner: ManualClock) -> Self {
            Self {
                inner,
                early_fires: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    impl PolicyClock for EarlyOnceClock {
        fn now(&self) -> Duration {
            self.inner.now()
        }

        fn sleep_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
            let early = self.early_fires.fetch_add(1, Ordering::SeqCst) == 0;
            let now = self.inner.now();
            let actual = if early && at > now {
                now.saturating_add(at.saturating_sub(now) / 2)
            } else {
                at
            };
            self.inner.sleep_until(actual)
        }
    }

    // 1. Deadline::total(2s): first sleep fires early at 1s -> must NOT time
    //    out at 1s and must re-arm so it fires cleanly at 2s (no lost wakeup).
    let base_dl = ManualClock::default();
    let clock_dl = EarlyOnceClock::new(base_dl.clone());
    let http_dl = ClockedHttp::new(
        base_dl.clone(),
        vec![ScriptStep::Delayed {
            delay: Duration::from_secs(5),
            status: StatusCode::OK,
            body: decide_ok(0.5),
        }],
    );
    let dl_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http_dl))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock_dl))
        .layer(Deadline::total(Duration::from_secs(2)));
    let dl_fut = dl_model.call(DecisionRequest::new(
        "early deadline wake",
        vec![Question::predicate(Some("ok".into()), "ok?")],
    ));
    tokio::pin!(dl_fut);
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut dl_fut).await;
    // Advance to 1s: early sleep fires, but real deadline is 2s -> still Pending!
    base_dl.advance(Duration::from_secs(1));
    ensure!(
        tokio::time::timeout(Duration::from_millis(20), &mut dl_fut)
            .await
            .is_err(),
        "deadline must not fire early on spurious timer wake"
    );
    // Advance to 2s: re-armed timer MUST wake and time out!
    base_dl.advance(Duration::from_secs(1));
    let dl_res = tokio::time::timeout(Duration::from_millis(100), dl_fut)
        .await
        .map_err(|_| anyhow::anyhow!("deadline hung after spurious early timer wake"))?;
    ensure!(matches!(
        dl_res,
        Err(ProviderError::TimedOut(d)) if d == Duration::from_secs(2)
    ));

    // 2. Hedge::after(600ms): first sleep fires early at 300ms -> must NOT
    //    launch hedge at 300ms and must re-arm so hedge launches at 600ms and wins!
    let base_hg = ManualClock::default();
    let clock_hg = EarlyOnceClock::new(base_hg.clone());
    let http_hg = ClockedHttp::new(
        base_hg.clone(),
        vec![
            ScriptStep::Delayed {
                delay: Duration::from_secs(5),
                status: StatusCode::OK,
                body: decide_ok(0.1),
            },
            ScriptStep::Delayed {
                delay: Duration::from_millis(100),
                status: StatusCode::OK,
                body: decide_ok(0.95),
            },
        ],
    );
    let hg_model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http_hg.clone()))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock_hg))
        .layer(Hedge::after(Duration::from_millis(600)));
    let hg_fut = hg_model.call(DecisionRequest::new(
        "early hedge wake",
        vec![Question::predicate(Some("ok".into()), "ok?")],
    ));
    tokio::pin!(hg_fut);
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut hg_fut).await;
    // At 300ms: spurious early wake -> still only 1 request sent!
    base_hg.advance(Duration::from_millis(300));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut hg_fut).await;
    ensure!(
        http_hg.seen().len() == 1,
        "hedge must not fire early on spurious timer wake"
    );
    // At 600ms: re-armed timer launches hedge (2nd request)!
    base_hg.advance(Duration::from_millis(300));
    let _ = tokio::time::timeout(Duration::from_millis(20), &mut hg_fut).await;
    ensure!(
        http_hg.seen().len() == 2,
        "hedge must launch at 600ms after re-arming"
    );
    // At 700ms: hedge completes and wins!
    base_hg.advance(Duration::from_millis(100));
    let hg_resp = tokio::time::timeout(Duration::from_millis(100), hg_fut)
        .await
        .map_err(|_| anyhow::anyhow!("hedge hung after spurious early timer wake"))??;
    ensure!(hg_resp.answers.len() == 1);
    Ok(())
}
