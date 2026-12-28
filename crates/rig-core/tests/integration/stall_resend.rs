//! Proof `P-T3`: Stream stall bound with one early resend before first output
//! (`StallPolicy`), proving SSE comments do NOT reset the idle timer,
//! pre-output stall triggers a resend at the exact bound, post-output stall
//! never resends, and `resend_before_output: 0` fails on the first stall.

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
use rig_core::driver::{STREAM_IDLE_TIMEOUT, StallPolicy};
use rig_core::http_client::{DynHttpClient, Error, HttpClientExt, RequestBody, ResponseBody};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::session::Clock;
use rig_core::wasm_compat::{WasmBoxedFuture, WasmCompatSend};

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

impl Clock for ManualClock {
    fn system_time(&self) -> std::time::SystemTime {
        std::time::UNIX_EPOCH + self.now()
    }

    fn now(&self) -> Duration {
        self.inner.lock().map(|st| st.now).unwrap_or_default()
    }

    fn wait_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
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

enum SseScript {
    /// Emits SSE comment lines periodically for 10s without any real event.
    CommentsOnly,
    /// Answers immediately with `text` and finishes.
    Answer(String),
    /// Emits one output token immediately, then stalls silently.
    FirstTokenThenStall(String),
    Headless,
    DelayedAnswer(Duration),
    Refused(StatusCode, &'static str),
    AnonymousRefusal,
    Complete429(&'static str),
}

#[derive(Clone)]
struct SseHttp {
    clock: ManualClock,
    scripts: Arc<Mutex<VecDeque<SseScript>>>,
    sent_times: Arc<Mutex<Vec<Duration>>>,
}

impl SseHttp {
    fn new(clock: ManualClock, scripts: Vec<SseScript>) -> Self {
        Self {
            clock,
            scripts: Arc::new(Mutex::new(VecDeque::from(scripts))),
            sent_times: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn sent_times(&self) -> Vec<Duration> {
        self.sent_times
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

fn sse_delta(text: &str, finish: Option<&str>) -> Bytes {
    let mut payload = format!(
        "data: {}\n\n",
        serde_json::json!({
            "id": "chatcmpl-stall",
            "object": "chat.completion.chunk",
            "created": 1_700_000_000,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": text},
                "finish_reason": finish
            }]
        })
    );
    if finish.is_some() {
        payload.push_str("data: [DONE]\n\n");
    }
    Bytes::from(payload)
}

impl HttpClientExt for SseHttp {
    fn send(
        &self,
        _req: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let clock = self.clock.clone();
        let scripts = Arc::clone(&self.scripts);
        let sent_times = Arc::clone(&self.sent_times);
        async move {
            let start = clock.now();
            if let Ok(mut g) = sent_times.lock() {
                g.push(start);
            }
            let script = scripts
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .unwrap_or(SseScript::CommentsOnly);
            let body = match script {
                SseScript::Headless => return std::future::pending().await,
                SseScript::DelayedAnswer(delay) => {
                    clock.wait_until(start + delay).await;
                    ResponseBody::Complete(sse_delta("winner", Some("stop")))
                }
                SseScript::Complete429(text) => {
                    let body = ResponseBody::Complete(Bytes::from_static(text.as_bytes()));
                    return Ok(Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .body(body)?);
                }
                SseScript::AnonymousRefusal => {
                    let body = ResponseBody::stream(futures::stream::pending());
                    return Ok(Response::builder()
                        .status(StatusCode::FORBIDDEN)
                        .body(body)?);
                }
                SseScript::Refused(status, retry_after) => {
                    let prefix = Bytes::from_static(br#"{"error":{"message":"private-prefix"#);
                    let chunks = futures::stream::iter([Ok(prefix)]);
                    let body = ResponseBody::stream(chunks.chain(futures::stream::pending()));
                    return Ok(Response::builder()
                        .status(status)
                        .header("x-request-id", "private-id")
                        .header("retry-after", retry_after)
                        .body(body)?);
                }
                SseScript::CommentsOnly => {
                    let clk = clock.clone();
                    ResponseBody::stream(async_stream::stream! {
                        for step in 1_u64..=10 {
                            let due = start.saturating_add(Duration::from_secs(step));
                            clk.wait_until(due).await;
                            yield Ok(Bytes::from_static(b": keepalive comment\n\n"));
                        }
                        std::future::pending::<()>().await;
                    })
                }
                SseScript::Answer(text) => ResponseBody::Complete(sse_delta(&text, Some("stop"))),
                SseScript::FirstTokenThenStall(text) => {
                    let first = sse_delta(&text, None);
                    ResponseBody::stream(async_stream::stream! {
                        yield Ok(first);
                        std::future::pending::<()>().await;
                    })
                }
            };
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .header("x-request-id", "stream-id")
                .body(body)?)
        }
    }
}

/// The wait for output keeps what `idle` promises when `idle` is off: a refusal
/// whose body stalls is that refusal, and is not sent again. Where both waits
/// ran out, the one that ran out first is told.
#[tokio::test]
async fn the_wait_for_output_stands_without_idle_and_is_told_first() -> Result<()> {
    let (idle, wait) = (Duration::from_secs(6), Duration::from_secs(2));
    let run = async |idle, script, passed| {
        let clock = ManualClock::default();
        let http = SseHttp::new(clock.clone(), vec![script]);
        let model = OpenAIConfig::new("sk-test")
            .connect(DynHttpClient::new(http.clone()))
            .chat("gpt-4o-mini")
            .with_clock(Arc::new(clock.clone()))
            .layer(StallPolicy::new(idle).with_output_within(wait));
        let finish = model.stream(CompletionRequest::new("hello"))?.finish();
        tokio::pin!(finish);
        ensure!(futures::poll!(&mut finish).is_pending());
        clock.advance(passed);
        let ended = tokio::time::timeout(Duration::from_secs(5), finish).await?;
        ensure!(http.sent_times().len() == 1);
        Ok(ended.err())
    };
    let refused = SseScript::Refused(StatusCode::FORBIDDEN, "0");
    let error = run(Duration::MAX, refused, wait).await?;
    ensure!(error.is_some_and(|e| e.provider_response_status() == Some(StatusCode::FORBIDDEN)));
    let error = run(idle, SseScript::Headless, idle * 2).await?;
    ensure!(matches!(error, Some(ProviderError::Stalled(after)) if after == wait));
    Ok(())
}

/// A stall is a timeout, so it switches models where the fallback names timeouts.
#[tokio::test]
async fn a_stall_switches_models_only_where_the_fallback_names_timeouts() -> Result<()> {
    use rig_core::driver::Fallback;
    use rig_core::error::FailureClass;
    let wait = Duration::from_secs(2);
    for switches in [false, true] {
        let clock = ManualClock::default();
        let scripts = vec![SseScript::Headless, SseScript::Answer("second".into())];
        let http = SseHttp::new(clock.clone(), scripts);
        let client = OpenAIConfig::new("sk-test").connect(DynHttpClient::new(http.clone()));
        let mut fallback = Fallback::to([client.chat("gpt-4.1-mini")]);
        if switches {
            fallback = fallback.on([FailureClass::Timeout]);
        }
        let model = client
            .chat("gpt-4o-mini")
            .with_clock(Arc::new(clock.clone()))
            .layer(StallPolicy::new(wait * 10).with_output_within(wait))
            .layer(fallback);
        let finish = model.stream(CompletionRequest::new("hello"))?.finish();
        tokio::pin!(finish);
        ensure!(futures::poll!(&mut finish).is_pending());
        clock.advance(wait);
        match tokio::time::timeout(Duration::from_secs(5), finish).await? {
            Ok(reply) => ensure!(switches && reply.text() == "second"),
            Err(error) => ensure!(!switches && matches!(error, ProviderError::Stalled(_))),
        }
        ensure!(http.sent_times().len() == 1 + usize::from(switches));
    }
    Ok(())
}

#[tokio::test]
async fn idle_after_refusal_spends_only_matching_typed_retries() -> Result<()> {
    use rig_core::driver::{Backoff, RetryPolicy};
    use rig_core::error::FailureClass;

    let idle = Duration::from_secs(1);
    for (status, class, sends) in [
        (StatusCode::UNAUTHORIZED, FailureClass::Auth, 1),
        (StatusCode::FORBIDDEN, FailureClass::Auth, 1),
        (StatusCode::TOO_MANY_REQUESTS, FailureClass::RateLimited, 2),
    ] {
        for resends in [0, 2] {
            let clock = ManualClock::default();
            let scripts = (0..sends)
                .map(|_| SseScript::Refused(status, "0"))
                .collect();
            let http = SseHttp::new(clock.clone(), scripts);
            let model = OpenAIConfig::new("sk-test")
                .connect(DynHttpClient::new(http.clone()))
                .chat("gpt-4o-mini")
                .with_clock(Arc::new(clock.clone()))
                .layer(StallPolicy::new(idle).with_resend_before_output(resends))
                .layer(RetryPolicy::new(1).with_backoff(Backoff::fixed(Duration::ZERO)));
            let finish = model.stream(CompletionRequest::new("hello"))?.finish();
            tokio::pin!(finish);
            for attempt in 1..=sends {
                ensure!(futures::poll!(&mut finish).is_pending());
                ensure!(http.sent_times().len() == attempt);
                clock.advance(idle);
            }
            let std::task::Poll::Ready(Err(error)) = futures::poll!(&mut finish) else {
                anyhow::bail!("expected {status} after {sends} sends");
            };
            ensure!(error.provider_response_status() == Some(status));
            ensure!(error.failure_class() == class);
            ensure!(error.provider_request_id() == Some("private-id"));
            ensure!(error.provider_response_body() == Some(""));
            ensure!(error.provider_response().is_some_and(|r| r.body_stalled));
            let headers = error.provider_response_headers();
            ensure!(headers.is_some_and(|h| h.contains_key("retry-after")));
            ensure!(http.sent_times().len() == sends);
        }
    }
    Ok(())
}

#[tokio::test]
async fn idle_primary_cannot_consume_the_hedges_refusal() -> Result<()> {
    use rig_core::driver::Hedge;

    let clock = ManualClock::default();
    let after = Duration::from_secs(1);
    let idle = Duration::from_secs(2);
    // Both attempts have the same status so the result does not depend on error preference.
    let status = StatusCode::FORBIDDEN;
    let scripts = vec![
        SseScript::Refused(status, "0"),
        SseScript::Refused(status, "0"),
    ];
    let http = SseHttp::new(clock.clone(), scripts);
    let model = OpenAIConfig::new("sk-test")
        .connect(DynHttpClient::new(http.clone()))
        .chat("gpt-4o-mini")
        .with_clock(Arc::new(clock.clone()))
        .layer(Hedge::after(after))
        .layer(StallPolicy::new(idle).with_resend_before_output(1));
    let finish = model.stream(CompletionRequest::new("hello"))?.finish();
    tokio::pin!(finish);
    ensure!(futures::poll!(&mut finish).is_pending());
    clock.advance(after);
    ensure!(futures::poll!(&mut finish).is_pending());
    ensure!(http.sent_times() == [Duration::ZERO, after]);
    clock.advance(idle - after);
    ensure!(futures::poll!(&mut finish).is_pending());
    clock.advance(after);
    let std::task::Poll::Ready(Err(error)) = futures::poll!(&mut finish) else {
        anyhow::bail!("both attempts refused, no stall resend is eligible");
    };
    ensure!(error.provider_response_status() == Some(status));
    ensure!(http.sent_times() == [Duration::ZERO, after]);
    Ok(())
}

#[tokio::test]
async fn hedged_stall_cannot_bypass_retry_after_or_replay_auth() -> Result<()> {
    use rig_core::driver::{Hedge, RetryPolicy};

    let second = Duration::from_secs(1);
    for (refusal_first, same_poll) in [(true, false), (false, false), (true, true), (false, true)] {
        let steps: &[u32] = if same_poll { &[1, 2] } else { &[1, 1, 1] };
        for (refusal, sibling, retry, expected_id) in [
            (
                SseScript::Refused(StatusCode::TOO_MANY_REQUESTS, "10"),
                SseScript::Headless,
                true,
                None,
            ),
            (
                SseScript::AnonymousRefusal,
                SseScript::CommentsOnly,
                false,
                None,
            ),
            (
                SseScript::Refused(StatusCode::FORBIDDEN, "0"),
                SseScript::CommentsOnly,
                false,
                Some("private-id"),
            ),
        ] {
            let clock = ManualClock::default();
            let mut scripts = vec![refusal, sibling];
            if !refusal_first {
                scripts.reverse();
            }
            scripts.push(SseScript::Answer("retry".into()));
            let http = SseHttp::new(clock.clone(), scripts);
            let model = OpenAIConfig::new("sk-test")
                .connect(DynHttpClient::new(http.clone()))
                .chat("gpt-4o-mini")
                .with_clock(Arc::new(clock.clone()))
                .layer(Hedge::after(second))
                .layer(StallPolicy::new(second * 2).with_resend_before_output(1))
                .layer(RetryPolicy::new(1));
            let finish = model.stream(CompletionRequest::new("hello"))?.finish();
            tokio::pin!(finish);
            for &step in steps {
                ensure!(futures::poll!(&mut finish).is_pending());
                clock.advance(second * step);
            }
            let result = futures::poll!(&mut finish);
            ensure!(http.sent_times() == [Duration::ZERO, second]);
            if retry {
                ensure!(result.is_pending());
                clock.advance(second * 9);
                ensure!(futures::poll!(&mut finish).is_pending());
                ensure!(http.sent_times() == [Duration::ZERO, second]);
                clock.advance(second);
                let std::task::Poll::Ready(response) = futures::poll!(&mut finish) else {
                    anyhow::bail!("missing typed retry ten seconds after the race failed");
                };
                ensure!(response?.text() == "retry");
                ensure!(http.sent_times() == [Duration::ZERO, second, second * 13]);
            } else {
                let std::task::Poll::Ready(Err(error)) = result else {
                    anyhow::bail!("expected the 403 without replay");
                };
                ensure!(error.provider_response_status() == Some(StatusCode::FORBIDDEN));
                ensure!(error.provider_request_id() == expected_id);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn hedge_can_still_win_after_primary_refusal() -> Result<()> {
    use rig_core::driver::Hedge;

    let clock = ManualClock::default();
    let tick = Duration::from_millis(500);
    let scripts = vec![
        SseScript::AnonymousRefusal,
        SseScript::DelayedAnswer(tick * 3),
    ];
    let http = SseHttp::new(clock.clone(), scripts);
    let model = OpenAIConfig::new("sk-test")
        .connect(DynHttpClient::new(http.clone()))
        .chat("gpt-4o-mini")
        .with_clock(Arc::new(clock.clone()))
        .layer(Hedge::after(tick * 2))
        .layer(StallPolicy::new(tick * 4).with_resend_before_output(1));
    let finish = model.stream(CompletionRequest::new("hello"))?.finish();
    tokio::pin!(finish);
    for advance in [tick * 2, tick * 2, tick] {
        ensure!(futures::poll!(&mut finish).is_pending());
        clock.advance(advance);
    }
    let std::task::Poll::Ready(response) = futures::poll!(&mut finish) else {
        anyhow::bail!("hedge did not commit");
    };
    ensure!(response?.text() == "winner");
    ensure!(http.sent_times() == [Duration::ZERO, tick * 2]);
    Ok(())
}

#[tokio::test]
async fn idle_auth_refusal_allows_explicit_replay_only_before_deadline() -> Result<()> {
    use rig_core::driver::{Deadline, Fallback, RetryPolicy};
    use rig_core::error::FailureClass;

    let idle = Duration::from_secs(1);
    for status in [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN] {
        for total in [idle, idle + idle] {
            let clock = ManualClock::default();
            let scripts = vec![
                SseScript::Refused(status, "0"),
                SseScript::Answer("ok".into()),
            ];
            let http = SseHttp::new(clock.clone(), scripts);
            let client = OpenAIConfig::new("sk-test").connect(DynHttpClient::new(http.clone()));
            let model = client
                .chat("gpt-4o-mini")
                .with_clock(Arc::new(clock.clone()))
                .layer(StallPolicy::new(idle))
                .layer(Deadline::total(total));
            let model = if status == StatusCode::UNAUTHORIZED {
                model.layer(RetryPolicy::new(1).on([FailureClass::Auth]))
            } else {
                let backup = client.chat("backup").with_clock(Arc::new(clock.clone()));
                model.layer(Fallback::to([backup]).on_status([403]))
            };
            let finish = model.stream(CompletionRequest::new("hello"))?.finish();
            tokio::pin!(finish);
            ensure!(futures::poll!(&mut finish).is_pending());
            clock.advance(idle);
            let std::task::Poll::Ready(result) = futures::poll!(&mut finish) else {
                anyhow::bail!("expected a result at idle for {status} with budget {total:?}");
            };
            if total == idle {
                ensure!(matches!(result, Err(ProviderError::TimedOut(d)) if d == total));
                ensure!(http.sent_times() == [Duration::ZERO]);
            } else {
                let response = result?;
                ensure!(response.text() == "ok");
                ensure!(http.sent_times() == [Duration::ZERO, idle]);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn stalled_429_retries_at_the_same_date_with_or_without_scrubbing() -> Result<()> {
    use rig_core::decision::{DecisionRequest, Question};
    use rig_core::driver::{Deadline, RetryPolicy};

    for scrubbed in [false, true] {
        let clock = ManualClock::default();
        let date = "Thu, 01 Jan 1970 00:00:05 GMT";
        let refused = SseScript::Refused(StatusCode::TOO_MANY_REQUESTS, date);
        let http = SseHttp::new(clock.clone(), vec![refused, SseScript::CommentsOnly]);
        let client = OpenAIConfig::new("sk-test").connect(DynHttpClient::new(http.clone()));
        let idle = StallPolicy::new(Duration::from_secs(3));
        let deadline = Deadline::total(Duration::from_secs(6));
        let retry = RetryPolicy::new(1);
        let finish = async {
            if scrubbed {
                let model = client
                    .decisions("gpt-6-luna")
                    .with_clock(Arc::new(clock.clone()))
                    .layer(idle)
                    .layer(deadline)
                    .layer(retry);
                let questions = vec![Question::predicate(Some("p".into()), "ok?")];
                let request = DecisionRequest::new("hi", questions);
                model.stream(request)?.finish().await.map(|_| ())
            } else {
                let model = client
                    .chat("gpt-4o-mini")
                    .with_clock(Arc::new(clock.clone()))
                    .layer(idle)
                    .layer(deadline)
                    .layer(retry);
                let request = CompletionRequest::new("hi");
                model.stream(request)?.finish().await.map(|_| ())
            }
        };
        tokio::pin!(finish);
        for seconds in [0, 3, 1] {
            clock.advance(Duration::from_secs(seconds));
            ensure!(futures::poll!(&mut finish).is_pending());
            ensure!(http.sent_times() == [Duration::ZERO]);
        }
        clock.advance(Duration::from_secs(1));
        ensure!(futures::poll!(&mut finish).is_pending());
        ensure!(http.sent_times() == [Duration::ZERO, Duration::from_secs(5)]);
    }
    Ok(())
}

#[tokio::test]
async fn a_stalled_error_body_cannot_bypass_wire_privacy() -> Result<()> {
    use rig_core::decision::{DecisionRequest, Question};

    let clock = ManualClock::default();
    let idle = Duration::from_secs(1);
    let status = StatusCode::FORBIDDEN;
    let http = SseHttp::new(clock.clone(), vec![SseScript::Refused(status, "0")]);
    let model = OpenAIConfig::new("sk-test")
        .connect(DynHttpClient::new(http))
        .decisions("gpt-6-luna")
        .with_clock(Arc::new(clock.clone()))
        .layer(StallPolicy::new(idle).with_resend_before_output(1));
    let request = DecisionRequest::new("hi", vec![Question::predicate(Some("p".into()), "ok?")]);
    let finish = model.stream(request)?.finish();
    tokio::pin!(finish);
    ensure!(futures::poll!(&mut finish).is_pending());
    clock.advance(idle);
    let std::task::Poll::Ready(Err(error)) = futures::poll!(&mut finish) else {
        anyhow::bail!("expected a scrubbed refusal");
    };
    ensure!(error.provider_response_status() == Some(status));
    ensure!(error.provider_request_id().is_none());
    ensure!(error.provider_response_headers().is_none());
    ensure!(error.provider_response().is_some_and(|r| r.body_stalled));
    let report = error.report();
    ensure!(
        report
            .provider_response
            .as_ref()
            .is_some_and(|r| r.body_stalled)
    );
    ensure!(!serde_json::to_string(&report)?.contains("body_stalled"));
    ensure!(!format!("{error:?} {error}").contains("private-"));
    Ok(())
}

#[tokio::test]
async fn completed_429_bodies_are_not_stalls_even_when_empty_or_scrubbed() -> Result<()> {
    use rig_core::decision::{DecisionRequest, Question};
    use rig_core::error::FailureClass;

    let quota = r#"{"error":{"type":"insufficient_quota"}}"#;
    for (body, class) in [
        ("", FailureClass::RateLimited),
        (quota, FailureClass::Final),
    ] {
        for scrubbed in [false, true] {
            let http = SseHttp::new(ManualClock::default(), vec![SseScript::Complete429(body)]);
            let client = OpenAIConfig::new("sk-test").connect(DynHttpClient::new(http));
            let idle = StallPolicy::new(Duration::from_secs(1));
            let result = if scrubbed {
                let model = client.decisions("gpt-6-luna").layer(idle);
                let questions = vec![Question::predicate(Some("p".into()), "ok?")];
                let request = DecisionRequest::new("hi", questions);
                model.stream(request)?.finish().await.map(|_| ())
            } else {
                let model = client.chat("gpt-4o-mini").layer(idle);
                let request = CompletionRequest::new("hi");
                model.stream(request)?.finish().await.map(|_| ())
            };
            let Err(error) = result else {
                anyhow::bail!("expected a completed refusal");
            };
            ensure!(error.provider_response_status() == Some(StatusCode::TOO_MANY_REQUESTS));
            ensure!(error.provider_response().is_some_and(|r| !r.body_stalled));
            ensure!(error.failure_class() == class);
        }
    }
    Ok(())
}

#[tokio::test]
async fn pre_output_stall_ignores_comments_and_resends_once_at_bound() -> Result<()> {
    // Verify idle 6s and 2s with resend_before_output = 1.
    for idle in [Duration::from_secs(6), Duration::from_secs(2)] {
        let clock = ManualClock::default();
        let http = SseHttp::new(
            clock.clone(),
            vec![
                SseScript::CommentsOnly,
                SseScript::Answer("second-attempt-answer".into()),
            ],
        );
        let model = OpenAIConfig::new("sk-test")
            .with_base_url("https://example.test/v1")
            .connect(DynHttpClient::new(http.clone()))
            .chat("gpt-4o-mini")
            .with_clock(Arc::new(clock.clone()))
            .layer(StallPolicy::new(idle).with_resend_before_output(1));

        let stream = model.stream(CompletionRequest::new("hello"))?;
        let finish_fut = stream.finish();
        tokio::pin!(finish_fut);

        // Advance 1s at a time up to `idle - 1s`: SSE comments arrive each second,
        // yet MUST NOT reset the stall timer and MUST NOT trigger resend early.
        let secs = idle.as_secs();
        for _ in 1..secs {
            let _ = tokio::time::timeout(Duration::from_millis(15), &mut finish_fut).await;
            clock.advance(Duration::from_secs(1));
        }
        let _ = tokio::time::timeout(Duration::from_millis(15), &mut finish_fut).await;
        ensure!(
            http.sent_times().len() == 1,
            "resend must not fire before {idle:?}: {:?}",
            http.sent_times()
        );

        // Hit exact `idle`: Attempt 1 stalls despite comments, Attempt 2 goes at `idle`
        // and answers; caller sees ONLY Attempt 2's response!
        clock.advance(Duration::from_secs(1));
        let response = finish_fut.await?;
        ensure!(response.text() == "second-attempt-answer");
        ensure!(
            http.sent_times() == vec![Duration::ZERO, idle],
            "expected sends at [0s, {idle:?}], got {:?}",
            http.sent_times()
        );
    }

    // With resend_before_output: 0, comments-only stalls at 6s with NO resend.
    let clock0 = ManualClock::default();
    let http0 = SseHttp::new(clock0.clone(), vec![SseScript::CommentsOnly]);
    let model0 = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http0.clone()))
        .chat("gpt-4o-mini")
        .with_clock(Arc::new(clock0.clone()))
        .layer(StallPolicy::new(Duration::from_secs(6)).with_resend_before_output(0));
    let fut0 = model0.stream(CompletionRequest::new("hello"))?.finish();
    tokio::pin!(fut0);
    for _ in 0..6 {
        let _ = tokio::time::timeout(Duration::from_millis(15), &mut fut0).await;
        clock0.advance(Duration::from_secs(1));
    }
    let res0 = fut0.await;
    ensure!(
        matches!(res0, Err(ProviderError::Stalled(d)) if d == Duration::from_secs(6)),
        "expected Stalled(6s), got {res0:?}"
    );
    ensure!(http0.sent_times().len() == 1);

    // Default STREAM_IDLE_TIMEOUT (300s) is honored when no StallPolicy is layered.
    ensure!(STREAM_IDLE_TIMEOUT == Duration::from_secs(300));
    Ok(())
}

#[tokio::test]
async fn post_output_stall_never_resends_and_returns_stalled() -> Result<()> {
    let clock = ManualClock::default();
    let http = SseHttp::new(
        clock.clone(),
        vec![
            SseScript::FirstTokenThenStall("first-token".into()),
            SseScript::Answer("must-never-be-sent".into()),
        ],
    );
    let model = OpenAIConfig::new("sk-test")
        .with_base_url("https://example.test/v1")
        .connect(DynHttpClient::new(http.clone()))
        .chat("gpt-4o-mini")
        .with_clock(Arc::new(clock.clone()))
        .layer(StallPolicy::new(Duration::from_secs(6)).with_resend_before_output(1));

    let mut stream = model.stream(CompletionRequest::new("hello"))?;
    let first = stream.next().await;
    ensure!(first.is_some_and(|item| item.is_ok()));

    // Now advance 6s after first output -> MUST fail with Stalled(6s) and MUST NOT resend!
    let next_fut = stream.next();
    tokio::pin!(next_fut);
    let _ = tokio::time::timeout(Duration::from_millis(15), &mut next_fut).await;
    clock.advance(Duration::from_secs(6));
    let next_item = next_fut.await;
    ensure!(
        matches!(next_item, Some(Err(ProviderError::Stalled(d))) if d == Duration::from_secs(6)),
        "expected Stalled(6s) after first output, got {next_item:?}"
    );
    ensure!(
        http.sent_times().len() == 1,
        "post-output stall must NEVER resend, saw {:?}",
        http.sent_times()
    );
    Ok(())
}
