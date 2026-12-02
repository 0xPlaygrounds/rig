//! Sends events to PostHog's `/batch` endpoint from a task on rig's tokio runtime, so no frame
//! waits on the network.

use std::sync::{Mutex, mpsc};
use std::time::Duration;

use bevy_log::warn;
use rig_core::http_client::{Bytes, DynHttpClient, HttpClientExt, Request, StatusCode};
use serde_json::{Value, json};
use tokio::runtime::Handle;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// How long one batch may take to be sent.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// The task that sends the batches, and how to wait for it.
pub struct Batches {
    events: Option<UnboundedSender<Vec<Value>>>,
    sent: Mutex<mpsc::Receiver<()>>,
}

impl Batches {
    /// A task on `runtime` that posts every batch it is sent to `host`'s `/batch` endpoint.
    pub fn start(runtime: &Handle, host: &str, api_key: String) -> Self {
        let (events, received) = unbounded_channel();
        let (done, sent) = mpsc::channel();
        let endpoint = format!("{}/batch/", host.trim_end_matches('/'));
        runtime.spawn(async move {
            post_all(received, rig_reqwest::shared(), &endpoint, &api_key).await;
            let _ = done.send(());
        });
        Self {
            events: Some(events),
            sent: Mutex::new(sent),
        }
    }

    /// Queues `events` to be sent in the next batch.
    pub fn send(&self, events: Vec<Value>) {
        if let Some(sender) = &self.events {
            let _ = sender.send(events);
        }
    }

    /// Sends what is left, waiting for it at most `wait`; nothing is sent afterwards.
    pub fn finish(&mut self, wait: Duration) {
        if self.events.take().is_some()
            && let Ok(sent) = self.sent.lock()
        {
            let _ = sent.recv_timeout(wait);
        }
    }
}

/// Posts each batch as it comes, with whatever else came while the last one was being sent,
/// until every sender is gone.
async fn post_all(
    mut received: UnboundedReceiver<Vec<Value>>,
    http: DynHttpClient,
    endpoint: &str,
    api_key: &str,
) {
    while let Some(mut batch) = received.recv().await {
        while let Ok(more) = received.try_recv() {
            batch.extend(more);
        }
        let count = batch.len();
        let body = json!({ "api_key": api_key, "batch": batch });
        if let Err(failure) = post(&http, endpoint, body.to_string()).await {
            warn!("rig-posthog: sending {count} events failed: {failure}");
        }
    }
}

/// Why a batch was not sent.
#[derive(Debug, thiserror::Error)]
enum PostError {
    #[error(transparent)]
    Http(#[from] rig_core::http_client::Error),
    #[error("PostHog answered {0}")]
    Status(StatusCode),
    #[error("no answer within {REQUEST_TIMEOUT:?}")]
    TimedOut,
}

/// Posts `body` to `endpoint` within [`REQUEST_TIMEOUT`].
async fn post(http: &DynHttpClient, endpoint: &str, body: String) -> Result<(), PostError> {
    let request = Request::post(endpoint)
        .header("content-type", "application/json")
        .body(Bytes::from(body))
        .map_err(rig_core::http_client::Error::from)?;
    let exchange = async {
        let response = http.send(request).await?;
        let status = response.status();
        let _ = response.into_body().await;
        match status.is_success() {
            true => Ok(()),
            false => Err(PostError::Status(status)),
        }
    };
    tokio::time::timeout(REQUEST_TIMEOUT, exchange)
        .await
        .unwrap_or(Err(PostError::TimedOut))
}
