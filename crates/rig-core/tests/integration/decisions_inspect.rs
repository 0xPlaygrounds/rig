//! Offline public consumer of selected Decisions failure documents.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use http::{Request, Response, StatusCode};
use rig_core::ProviderError;
use rig_core::decision::{DecisionRequest, DecisionResponse, DecisionSources, Question};
use rig_core::driver::{Backoff, Deadline, Hedge, Model, PolicyClock, RetryPolicy};
use rig_core::error::FailureClass;
use rig_core::http_client::{
    Bytes, DynHttpClient, Error, HttpClientExt, RequestBody, ResponseBody,
};
use rig_core::providers::openai::{OpenAIConfig, decisions::Decisions};
use rig_core::wasm_compat::{WasmBoxedFuture, WasmCompatSend};
use tokio::sync::watch;

const ROW: &[u8] = br#"{"type":"predicate", "name":"p","probability":5e-1,"tag":"PRIVATE_OK"}"#;
const GOOD: &[u8] =
    br#" {"answers":[{"type":"predicate", "name":"p","probability":5e-1,"tag":"PRIVATE_OK"}]} "#;
const WRONG_A: &[u8] =
    br#" {"answers":[{"type":"predicate","name":"PRIVATE_A","probability":0.5}]} "#;
const WRONG_B: &[u8] =
    br#" {"answers":[{"type":"predicate","name":"PRIVATE_B","probability":0.5}]} "#;
const BROKEN: &[u8] = b" {\"answers\":[\"PRIVATE_INVALID_\xff\"]} \n";
const DENIED: &[u8] = br#"{"error":{"message":"PRIVATE_DENIED"}}"#;

fn request(limit: usize) -> DecisionRequest {
    let mut request =
        DecisionRequest::new("hi", vec![Question::predicate(Some("p".into()), "ok?")]);
    request.source_limit = limit;
    request
}

#[derive(Clone)]
struct Clock(watch::Sender<Duration>);

impl PolicyClock for Clock {
    fn now(&self) -> Duration {
        *self.0.borrow()
    }

    fn sleep_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
        let mut rx = self.0.subscribe();
        Box::pin(async move {
            let _ = rx.wait_for(|now| *now >= at).await;
        })
    }
}

#[derive(Clone)]
struct Script {
    clock: Clock,
    sent: Arc<AtomicUsize>,
    replies: Vec<(u64, &'static [u8])>,
}

impl Script {
    fn new(replies: Vec<(u64, &'static [u8])>) -> Self {
        Self {
            clock: Clock(watch::channel(Duration::ZERO).0),
            sent: Arc::default(),
            replies,
        }
    }

    fn model(&self) -> Model<Decisions> {
        OpenAIConfig::new("offline")
            .connect(DynHttpClient::new(self.clone()))
            .decisions("gpt-6-luna")
            .with_clock(Arc::new(self.clock.clone()))
    }
}

impl HttpClientExt for Script {
    fn send(
        &self,
        _: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let index = self.sent.fetch_add(1, Ordering::SeqCst);
        let reply = self.replies.get(index).copied();
        let clock = self.clock.clone();
        async move {
            let (at, body) = reply.ok_or_else(|| Error::permanent("unexpected attempt"))?;
            clock.sleep_until(Duration::from_secs(at)).await;
            let status = if body == DENIED {
                StatusCode::FORBIDDEN
            } else {
                StatusCode::OK
            };
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .header("x-request-id", "same-request-id")
                .body(ResponseBody::Complete(Bytes::from_static(body)))
                .map_err(Error::Protocol)
        }
    }
}

fn check(
    (result, failure): (
        Result<DecisionResponse, ProviderError>,
        Option<DecisionSources>,
    ),
    body: &[u8],
    limit: usize,
) -> Result<()> {
    let captured = limit != 0 && body.len() <= limit;
    if body == GOOD {
        let response = result?;
        ensure!(failure.is_none());
        ensure!(response.answers.is_matched());
        ensure!(!format!("{response:?}").contains("PRIVATE"));
        let source = response.answers.sources();
        ensure!(source.is_some() == captured);
        if let Some(source) = source {
            ensure!(source.document() == Some(body));
            ensure!(source.answer(0) == Some(ROW));
        }
    } else {
        let error = result.err().context("expected failure")?;
        ensure!(!format!("{error} {error:?}").contains("PRIVATE"));
        if body == DENIED {
            ensure!(error.provider_response_status() == Some(StatusCode::FORBIDDEN));
            ensure!(failure.is_none());
        } else {
            ensure!(error.provider_response_status().is_none());
            if body != BROKEN {
                ensure!(error.to_string().contains("question IDs"));
            }
            ensure!(failure.is_some() == captured);
            if let Some(source) = failure {
                ensure!(!format!("{source:?}").contains("PRIVATE"));
                ensure!(source.document() == Some(body));
                ensure!(source.answer(0).is_none());
                ensure!(source.read::<serde_json::Value>(0).is_err());
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn inspect_keeps_only_whole_bounded_documents() -> Result<()> {
    for body in [BROKEN, WRONG_A, GOOD, DENIED] {
        for limit in [0, body.len() - 1, body.len()] {
            let future = Script::new(vec![(0, body)]).model().inspect(request(limit));
            check(future.await, body, limit)?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn inspect_tracks_selected_attempt_even_with_identical_error_and_request_id() -> Result<()> {
    for (first, last) in [
        (WRONG_A, WRONG_B),
        (WRONG_B, WRONG_A),
        (WRONG_A, BROKEN),
        (BROKEN, WRONG_B),
        (WRONG_A, DENIED),
        (BROKEN, GOOD),
    ] {
        for primary_first in [true, false] {
            let mut replies = vec![(2, first), (3, last)];
            if !primary_first {
                replies.reverse();
            }
            let script = Script::new(replies);
            let model = script.model().layer(Hedge::after(Duration::from_secs(1)));
            let limit = first.len().max(last.len());
            let future = model.inspect(request(limit));
            tokio::pin!(future);
            for second in 0..=2 {
                script.clock.0.send_replace(Duration::from_secs(second));
                ensure!(futures::poll!(&mut future).is_pending());
                let sent = script.sent.load(Ordering::SeqCst);
                ensure!(sent == if second == 0 { 1 } else { 2 });
            }
            script.clock.0.send_replace(Duration::from_secs(3));
            let result = tokio::time::timeout(Duration::from_secs(1), future).await?;
            check(result, last, limit)?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn last_observed_document_does_not_belong_to_a_plan_deadline() -> Result<()> {
    for loser in [WRONG_A, BROKEN] {
        let script = Script::new(vec![(2, loser), (5, GOOD)]);
        let model = script
            .model()
            .layer(Hedge::after(Duration::from_secs(1)))
            .layer(Deadline::total(Duration::from_secs(3)));
        let future = model.inspect(request(4096));
        tokio::pin!(future);
        for second in 0..=2 {
            script.clock.0.send_replace(Duration::from_secs(second));
            ensure!(futures::poll!(&mut future).is_pending());
        }
        ensure!(script.sent.load(Ordering::SeqCst) == 2);
        script.clock.0.send_replace(Duration::from_secs(3));
        let (result, source) = tokio::time::timeout(Duration::from_secs(1), future).await?;
        ensure!(matches!(result, Err(ProviderError::TimedOut(_))));
        ensure!(source.is_none());
    }
    Ok(())
}

#[tokio::test]
async fn inspect_discards_the_document_of_a_retried_failure() -> Result<()> {
    for last in [WRONG_B, BROKEN, GOOD, DENIED] {
        let script = Script::new(vec![(0, WRONG_A), (0, last)]);
        let retry = RetryPolicy::new(1)
            .on([FailureClass::Final])
            .with_backoff(Backoff::fixed(Duration::ZERO));
        let model = script.model().layer(retry);
        let limit = WRONG_A.len().max(last.len());
        let result =
            tokio::time::timeout(Duration::from_secs(1), model.inspect(request(limit))).await?;
        ensure!(script.sent.load(Ordering::SeqCst) == 2);
        check(result, last, limit)?;
    }
    Ok(())
}

#[test]
fn offline_inspection_stops_at_the_same_frame_as_the_call() -> Result<()> {
    use rig_core::decision::inspect_reply;
    use rig_core::wire::WireFrame;

    let wire = OpenAIConfig::new("offline").decisions("gpt-6-luna");
    for body in [GOOD, WRONG_A, BROKEN] {
        for limit in [0, body.len() - 1, body.len()] {
            let mut frames = [body, WRONG_B]
                .into_iter()
                .map(|frame| WireFrame::Bytes(frame.to_vec()));
            check(
                inspect_reply(&wire, &request(limit), &mut frames),
                body,
                limit,
            )?;
            ensure!(frames.len() == 1);
        }
    }
    let (result, source) = inspect_reply(&wire, &request(4096), []);
    ensure!(matches!(result, Err(ProviderError::Truncated)));
    ensure!(source.is_none());
    Ok(())
}
