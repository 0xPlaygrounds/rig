//! The created-resource ledger: provider-side state a recording creates, and
//! the cleanup pass that deletes it.
//!
//! A recording session appends one JSON line per created resource (a stored
//! response, an uploaded file, a context cache, a stored interaction, a
//! conversation) the moment its reply arrives, before the test sees the reply
//! and so before anything can panic. Each line carries the provider's delete
//! URL. [`clean_up`] later deletes every resource the ledger has not already
//! seen deleted, outside any cassette, and appends each outcome; a 404 (or
//! Gemini's 403 "not found") means the test already deleted it.
//!
//! ```
//! use rig_cassette::http::ledger::created_resources;
//! let created = created_resources(
//!     "openai",
//!     "https://api.openai.com",
//!     "POST",
//!     "/v1/responses",
//!     br#"{"model":"gpt-4.1-nano","input":"hi"}"#,
//!     br#"{"id":"resp_1","object":"response"}"#,
//! );
//! assert_eq!(created[0].delete_url, "https://api.openai.com/v1/responses/resp_1");
//! ```

use std::collections::HashSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rig_core::http_client::framing::{Framing, NdjsonFramer, SseFramer};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The kinds of provider-side state a recording can leave behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceKind {
    /// A stored Responses API response (OpenAI, xAI).
    Response,
    /// An uploaded file.
    File,
    /// A Gemini context cache.
    CachedContent,
    /// A stored Gemini interaction.
    Interaction,
    /// An OpenAI conversation.
    Conversation,
    /// An OpenAI vector store.
    VectorStore,
}

/// One resource a recording created.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatedResource {
    /// The cassette provider (`openai`, `gemini`, …), which selects the credential.
    pub provider: String,
    /// The scenario whose session created it.
    pub scenario: String,
    /// What it is.
    pub kind: ResourceKind,
    /// The provider's id or resource name.
    pub id: String,
    /// The URL a `DELETE` removes it at.
    pub delete_url: String,
}

/// One ledger line: a creation or a cleanup outcome.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum LedgerEntry {
    /// A recording created the resource.
    Created(CreatedResource),
    /// A cleanup `DELETE` answered.
    Cleanup {
        /// The URL deleted.
        delete_url: String,
        /// The outcome.
        outcome: CleanupOutcome,
        /// The HTTP status, when the request completed.
        status: Option<u16>,
    },
}

/// What a cleanup `DELETE` achieved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanupOutcome {
    /// The provider deleted it.
    Deleted,
    /// It was already gone (404, or Gemini's 403 "not found"): the test
    /// deleted it, or it expired.
    Gone,
    /// The request failed or the provider refused it; a later pass retries.
    Failed,
    /// No credential for the provider was available; a later pass retries.
    NoCredential,
}

/// The ledger's file name under an attempt root.
pub const LEDGER_FILE: &str = "ledger.jsonl";

/// The ledger file: [`LEDGER_FILE`] under the recorder's attempt root.
pub fn ledger_path() -> PathBuf {
    super::attempt_root().join(LEDGER_FILE)
}

/// Append `entries` to the ledger at `path`, one JSON line each, flushed
/// before returning. Errors are reported on stderr, never raised: a ledger
/// write must not change what the recording does.
pub fn append(path: &Path, entries: &[LedgerEntry]) {
    if entries.is_empty() {
        return;
    }
    let result = (|| -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        let mut lines = Vec::new();
        for entry in entries {
            serde_json::to_writer(&mut lines, entry).map_err(std::io::Error::other)?;
            lines.push(b'\n');
        }
        file.write_all(&lines)?;
        file.sync_data()
    })();
    if let Err(error) = result {
        eprintln!("cassette ledger {} not written: {error}", path.display());
    }
}

/// Where a recording session's ledger lines go and whose resources they are.
#[derive(Clone, Debug)]
pub(crate) struct LedgerTarget {
    pub(crate) path: PathBuf,
    pub(crate) provider: String,
    pub(crate) scenario: String,
    /// The real provider's scheme and host, for delete URLs.
    pub(crate) origin: String,
}

/// A request as the ledger reads it: its method, URI and body.
pub(crate) struct Sent<'a> {
    pub(crate) method: &'a str,
    pub(crate) uri: &'a str,
    pub(crate) body: &'a [u8],
}

/// Append a line to `target` for each resource a whole reply with `status`
/// and `body` to `request` created; nothing for a reply that is not a
/// success.
pub(crate) fn record_created(
    target: &Arc<LedgerTarget>,
    request: Sent<'_>,
    status: u16,
    body: &[u8],
) {
    if let Some(ledger) = ReplyLedger::start(target.clone(), request, status, None) {
        ledger.finish(body);
    }
}

/// The ledger of one successful reply to a request that can create a
/// resource. A framed stream is read frame by frame as its chunks arrive
/// ([`push`](Self::push)), an event stream by event and JSON lines by record,
/// so a resource is on disk before the caller can read the frame that names
/// it, even when the stream later fails; any other body is read when it ends
/// ([`finish`](Self::finish)). Each resource is written once.
pub(crate) struct ReplyLedger {
    target: Arc<LedgerTarget>,
    resources: Creations,
    frames: Frames,
}

impl ReplyLedger {
    /// The ledger of a reply with `status` to `request`; `None` when the
    /// reply is not a success or the request creates nothing.
    pub(crate) fn start(
        target: Arc<LedgerTarget>,
        request: Sent<'_>,
        status: u16,
        framing: Option<Framing>,
    ) -> Option<Self> {
        if !(200..300).contains(&status) {
            return None;
        }
        let path = super::uri_path(request.uri);
        Some(Self {
            resources: Creations::for_request(
                &target.provider,
                request.method,
                &path,
                request.body,
            )?,
            target,
            frames: match framing {
                Some(Framing::Sse) => Frames::Events(SseFramer::new()),
                Some(Framing::Ndjson) => Frames::Lines(NdjsonFramer::new()),
                Some(Framing::Chunks | Framing::Whole) | None => Frames::Whole,
            },
        })
    }

    /// Write what the frames `chunk` completes created.
    pub(crate) fn push(&mut self, chunk: &[u8]) {
        let write = |document| self.resources.entry(&self.target, document);
        let entries: Vec<_> = match &mut self.frames {
            Frames::Whole => return,
            Frames::Events(framer) => framer
                .push(chunk)
                .flatten()
                .filter_map(|event| serde_json::from_str(&event.data).ok())
                .filter_map(write)
                .collect(),
            Frames::Lines(framer) => framer
                .push(chunk)
                .flatten()
                .filter_map(|line| serde_json::from_slice(&line).ok())
                .filter_map(write)
                .collect(),
        };
        append(&self.target.path, &entries);
    }

    /// The reply ended with `body`: write what a body read whole created, or
    /// what a stream's last frame created when the stream ended before that
    /// frame's end; its other frames were written as they completed.
    pub(crate) fn finish(mut self, body: &[u8]) {
        let documents = match &mut self.frames {
            Frames::Whole => response_documents(body),
            Frames::Events(framer) => framer
                .finish_recording()
                .events
                .into_iter()
                .filter_map(|(event, _)| serde_json::from_str(&event.data).ok())
                .collect(),
            Frames::Lines(framer) => framer
                .finish()
                .and_then(|line| serde_json::from_slice(&line).ok())
                .into_iter()
                .collect(),
        };
        let entries: Vec<_> = documents
            .into_iter()
            .filter_map(|document| self.resources.entry(&self.target, document))
            .collect();
        append(&self.target.path, &entries);
    }
}

enum Frames {
    Whole,
    Events(SseFramer),
    Lines(NdjsonFramer),
}

/// The resources a successful reply created. `origin` is the provider's
/// scheme and host; `path` the request path the recording saw. A Responses
/// or Interactions request that sets `store: false` creates nothing, and an
/// error reply creates nothing.
pub fn created_resources(
    provider: &str,
    origin: &str,
    method: &str,
    path: &str,
    request_body: &[u8],
    response_body: &[u8],
) -> Vec<CreatedResource> {
    let Some(mut resources) = Creations::for_request(provider, method, path, request_body) else {
        return Vec::new();
    };
    response_documents(response_body)
        .into_iter()
        .filter_map(|document| resources.take(provider, origin, "", document))
        .collect()
}

/// One creating route and the ids already reported for this reply.
struct Creations {
    kind: ResourceKind,
    path: String,
    seen: HashSet<String>,
}

impl Creations {
    fn for_request(provider: &str, method: &str, path: &str, body: &[u8]) -> Option<Self> {
        if !method.eq_ignore_ascii_case("POST") {
            return None;
        }
        let path = path.split('?').next()?.trim_end_matches('/');
        let kind = resource_kind(provider, path)?;
        if matches!(kind, ResourceKind::Response | ResourceKind::Interaction)
            && serde_json::from_slice::<Value>(body)
                .is_ok_and(|request| request.get("store") == Some(&Value::Bool(false)))
        {
            return None;
        }
        Some(Self {
            kind,
            path: path.to_owned(),
            seen: HashSet::new(),
        })
    }

    fn entry(&mut self, target: &LedgerTarget, document: Value) -> Option<LedgerEntry> {
        self.take(&target.provider, &target.origin, &target.scenario, document)
            .map(LedgerEntry::Created)
    }

    fn take(
        &mut self,
        provider: &str,
        origin: &str,
        scenario: &str,
        document: Value,
    ) -> Option<CreatedResource> {
        let id = created_id(self.kind, &document)?;
        self.seen.insert(id.to_owned()).then(|| CreatedResource {
            provider: provider.to_owned(),
            scenario: scenario.to_owned(),
            kind: self.kind,
            delete_url: delete_url(self.kind, origin, &self.path, id),
            id: id.to_owned(),
        })
    }
}

fn resource_kind(provider: &str, path: &str) -> Option<ResourceKind> {
    let last = path.rsplit('/').next().unwrap_or_default();
    match last {
        // Only OpenAI and xAI store responses; other Responses routes
        // (OpenRouter, local servers) keep nothing.
        "responses" if super::STORING_RESPONSES_PROVIDERS.contains(&provider) => {
            Some(ResourceKind::Response)
        }
        "files" => Some(ResourceKind::File),
        "cachedContents" => Some(ResourceKind::CachedContent),
        "interactions" => Some(ResourceKind::Interaction),
        "conversations" => Some(ResourceKind::Conversation),
        "vector_stores" => Some(ResourceKind::VectorStore),
        _ => None,
    }
}

/// The id a creation reply names: the object's `id`, or a Gemini resource
/// `name`. A stream names it on its creation event.
fn created_id(kind: ResourceKind, document: &Value) -> Option<&str> {
    let owner = match kind {
        ResourceKind::Response => document.get("response").unwrap_or(document),
        ResourceKind::Interaction => document.get("interaction").unwrap_or(document),
        ResourceKind::File => document.get("file").unwrap_or(document),
        _ => document,
    };
    let field = match kind {
        ResourceKind::CachedContent => "name",
        ResourceKind::File if owner.get("name").is_some() && owner.get("id").is_none() => "name",
        _ => "id",
    };
    owner
        .get(field)
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
}

fn delete_url(kind: ResourceKind, origin: &str, path: &str, id: &str) -> String {
    match kind {
        // Gemini names resources `files/<id>` and `cachedContents/<id>` and
        // deletes them under the API version, not the upload route.
        ResourceKind::CachedContent | ResourceKind::File if id.contains('/') => {
            let version = path
                .split('/')
                .find(|segment| {
                    segment
                        .strip_prefix('v')
                        .is_some_and(|rest| rest.starts_with(char::is_numeric))
                })
                .unwrap_or("v1beta");
            format!("{origin}/{version}/{id}")
        }
        _ => format!("{origin}{path}/{id}"),
    }
}

/// The JSON documents of a recorded reply body: the body itself, each line
/// of an NDJSON stream, or each SSE event's data.
pub fn response_documents(body: &[u8]) -> Vec<Value> {
    if let Ok(value) = serde_json::from_slice(body) {
        return vec![value];
    }
    let framing = match body.trim_ascii_start().first() {
        Some(b'{' | b'[') => Framing::Ndjson,
        _ => Framing::Sse,
    };
    let frames = framing.split(body);
    frames
        .iter()
        .filter_map(|frame| serde_json::from_slice(frame.as_bytes()).ok())
        .collect()
}

/// The credential for `provider` from its usual environment variable, with
/// the headers its delete endpoints need.
pub fn credential_from_env(provider: &str) -> Option<Vec<(String, String)>> {
    let key = |name: &str| std::env::var(name).ok().filter(|key| !key.is_empty());
    match provider {
        "openai" => {
            key("OPENAI_API_KEY").map(|key| vec![("authorization".into(), format!("Bearer {key}"))])
        }
        "xai" => {
            key("XAI_API_KEY").map(|key| vec![("authorization".into(), format!("Bearer {key}"))])
        }
        "anthropic" => key("ANTHROPIC_API_KEY").map(|key| {
            vec![
                ("x-api-key".into(), key),
                ("anthropic-version".into(), "2023-06-01".into()),
                ("anthropic-beta".into(), "files-api-2025-04-14".into()),
            ]
        }),
        "gemini" => key("GEMINI_API_KEY").map(|key| vec![("x-goog-api-key".into(), key)]),
        _ => None,
    }
}

/// What one cleanup pass did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CleanupReport {
    /// Resources deleted now.
    pub deleted: usize,
    /// Resources already gone.
    pub gone: usize,
    /// Resources a `DELETE` failed for; retried next pass.
    pub remaining: usize,
    /// Resources of a provider with no credential available; retried next pass.
    pub no_credential: usize,
}

/// The resources the ledger at `path` holds that no later pass deleted or
/// found gone, in creation order.
pub fn outstanding(path: &Path) -> Vec<CreatedResource> {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut live: Vec<CreatedResource> = Vec::new();
    for entry in contents
        .lines()
        .filter_map(|line| serde_json::from_str::<LedgerEntry>(line).ok())
    {
        match entry {
            LedgerEntry::Created(resource)
                if !live
                    .iter()
                    .any(|held| held.delete_url == resource.delete_url) =>
            {
                live.push(resource);
            }
            LedgerEntry::Cleanup {
                delete_url,
                outcome: CleanupOutcome::Deleted | CleanupOutcome::Gone,
                ..
            } => {
                live.retain(|held| held.delete_url != delete_url);
            }
            _ => {}
        }
    }
    live
}

/// Delete every outstanding resource in the ledger at `path`, appending each
/// outcome to it. `credential` supplies the headers for a provider; a
/// provider without one is left for a later pass.
pub async fn clean_up(
    path: &Path,
    credential: impl Fn(&str) -> Option<Vec<(String, String)>>,
) -> CleanupReport {
    let client = rig_reqwest::reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap_or_default();
    let mut report = CleanupReport::default();
    for resource in outstanding(path) {
        let (outcome, status) = match credential(&resource.provider) {
            None => (CleanupOutcome::NoCredential, None),
            Some(headers) => {
                let mut request = client.delete(&resource.delete_url);
                for (name, value) in headers {
                    request = request.header(name, value);
                }
                match request.send().await {
                    Ok(response) => {
                        let status = response.status().as_u16();
                        let outcome = match status {
                            200..=299 => CleanupOutcome::Deleted,
                            404 => CleanupOutcome::Gone,
                            // Gemini answers a deleted cache or file with
                            // "CachedContent not found (or permission denied)".
                            403 if resource.provider == "gemini"
                                && response.text().await.is_ok_and(|body| {
                                    body.to_ascii_lowercase().contains("not found")
                                }) =>
                            {
                                CleanupOutcome::Gone
                            }
                            _ => CleanupOutcome::Failed,
                        };
                        (outcome, Some(status))
                    }
                    Err(_) => (CleanupOutcome::Failed, None),
                }
            }
        };
        match outcome {
            CleanupOutcome::Deleted => report.deleted += 1,
            CleanupOutcome::Gone => report.gone += 1,
            CleanupOutcome::Failed => report.remaining += 1,
            CleanupOutcome::NoCredential => report.no_credential += 1,
        }
        append(
            path,
            &[LedgerEntry::Cleanup {
                delete_url: resource.delete_url,
                outcome,
                status,
            }],
        );
    }
    report
}

#[cfg(test)]
mod tests;
