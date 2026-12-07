//! Native provider HTTP recording and replay with explicit fixture roots.
//!
//! Replay is the default; `RIG_PROVIDER_TEST_MODE=record` contacts the provider
//! and overwrites scrubbed fixtures, unless the test failed or the recording
//! holds an undeclared account failure or undeleted stored state, in which
//! case it goes under [`attempt_root`] instead. The `http` feature enables this
//! engine; `bedrock` adds binary Smithy event-stream scrubbing. Invalid
//! fixtures and failed replay assertions panic in `start_at` and `finish`;
//! `try_start_at` and `try_finish` return them as a [`CassetteError`].
//! [`link`] records and replays two-way links, such as a WebSocket.
//!
//! ```
//! use rig_cassette::http::CassetteSpec;
//! let spec = CassetteSpec::new("completion");
//! assert_eq!(spec.scenario(), "completion");
//! ```
// This test-support engine reports invalid fixtures and replay mismatches as assertions.
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::unreachable
)]
#![warn(missing_docs)]

use crate::scrub::{
    MultipartPart, REDACTED, Scrubber, VOLATILE_JSON_KEYS, canonical_json,
    contains_case_insensitive, multipart_boundary, parse_multipart_parts,
};
use crate::traffic::{self, Exchange, RequestBody};
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::{Router, routing::any};
use base64::{Engine, prelude::BASE64_STANDARD};
use futures::stream;
use rig_core::http_client::{self, DynHttpClient};
use rig_core::redact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::fmt;
use std::fs;
use std::net::SocketAddr;
use std::panic::resume_unwind;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpListener;
use tokio::sync::{Mutex, oneshot};
use tokio::task::JoinHandle;

mod account;
mod clock;
pub use clock::{CassetteClock, MAX_PAUSE, clock_sidecar};
pub use snapshot::request_snapshot;
use snapshot::{RequestSnapshots, SnapshotMode};
mod error;
pub use error::{CassetteError, LinkEntry, LinkFault};
pub mod ledger;
pub mod link;
mod proxy;
mod shape;
mod snapshot;
pub use account::{AccountFailure, account_failure, reply_account_failure};
use shape::BodyMatching;

const MODE_ENV: &str = "RIG_PROVIDER_TEST_MODE";
const ATTEMPT_DIR_ENV: &str = "RIG_CASSETTE_ATTEMPT_DIR";
/// Set by a runner that replays a recorded link fixture with no key before it accepts it.
const LINK_REPLAY_ENV: &str = "RIG_CASSETTE_LINK_REPLAY";
const DUMMY_API_KEY: &str = REDACTED;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

type PanicPayload = Box<dyn Any + Send + 'static>;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ReplayMatching {
    #[default]
    Ordered,
    Unordered,
}

/// The fixture scenario and its replay matching policy: ordered or
/// unordered, and exact or shape-matched request bodies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CassetteSpec {
    scenario: &'static str,
    replay_matching: ReplayMatching,
    /// `None` takes `RIG_CASSETTE_MATCHING`.
    body_matching: Option<BodyMatching>,
    expected_failures: u8,
}

impl CassetteSpec {
    /// Select a scenario with strict wire-order matching.
    pub const fn new(scenario: &'static str) -> Self {
        Self {
            scenario,
            replay_matching: ReplayMatching::Ordered,
            body_matching: None,
            expected_failures: 0,
        }
    }

    /// The scenario identity used for recording and replay.
    pub const fn scenario(self) -> &'static str {
        self.scenario
    }

    /// Allow matching an unused interaction in any order.
    pub const fn unordered(mut self) -> Self {
        self.replay_matching = ReplayMatching::Unordered;
        self
    }

    /// Match request bodies by their coarse shape instead of exactly, as
    /// `RIG_CASSETTE_MATCHING=shape` does for a spec that chooses neither.
    /// The method, path, query and recorded headers still match exactly.
    /// The key keeps the body's field structure, the order of its arrays of
    /// objects, and the values of `model`, `role`, `name` and `stream`; it
    /// erases other values, the types of content, tool schemas and tool
    /// arguments. Unordered replay serves, among the interactions with the
    /// request's key, the one its body is closest to. Pair it with
    /// `RIG_CASSETTE_SNAPSHOTS=check`, which pins the bytes.
    pub const fn shape_matched(mut self) -> Self {
        self.body_matching = Some(BodyMatching::Shape);
        self
    }

    /// Match request bodies exactly whatever `RIG_CASSETTE_MATCHING` says,
    /// for a cell whose subject is the exact matcher. Exact is also what a
    /// spec that chooses neither gets when the variable is unset.
    pub const fn exact_matched(mut self) -> Self {
        self.body_matching = Some(BodyMatching::Exact);
        self
    }

    /// Declare `failure` as this cell's subject, so a recording may keep a
    /// reply that [`account_failure`] classifies as one. Without the
    /// declaration the recorder refuses such a reply.
    pub const fn expects_account_failure(mut self, failure: AccountFailure) -> Self {
        self.expected_failures |= failure.bit();
        self
    }
}

impl From<&'static str> for CassetteSpec {
    fn from(scenario: &'static str) -> Self {
        Self::new(scenario)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct CassettePolicy {
    required_request_headers: &'static [&'static str],
    /// Older Gemini recordings keep a credential the client now sends as a
    /// header. Only the expected side drops it, so a key in a URL fails replay.
    drops_recorded_key: bool,
    replay_matching: ReplayMatching,
    body_matching: BodyMatching,
}

impl CassettePolicy {
    fn for_scenario(provider: &str, spec: CassetteSpec) -> Self {
        let required_request_headers: &[&str] = match provider {
            "openai" | "doubleword" | "venice" | "chatgpt" => &["authorization"],
            "anthropic" => &["x-api-key"],
            "gemini" => &["x-goog-api-key"],
            _ => &[],
        };

        Self {
            required_request_headers,
            drops_recorded_key: provider == "gemini",
            replay_matching: spec.replay_matching,
            body_matching: spec.body_matching.unwrap_or(BodyMatching::Exact),
        }
    }
}

/// Whether to replay frozen traffic or record genuine upstream exchanges.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CassetteMode {
    /// Serve only the recorded interactions from a local replay server.
    Replay,
    /// Contact the configured upstream and save scrubbed exchanges.
    Record,
}

impl CassetteMode {
    /// Read `RIG_PROVIDER_TEST_MODE`, defaulting to replay when unset or non-Unicode.
    /// Panics for values other than `record` or `replay`, ignoring case.
    pub fn current() -> Self {
        match std::env::var(MODE_ENV) {
            Ok(value) if value.eq_ignore_ascii_case("record") => Self::Record,
            Ok(value) if value.eq_ignore_ascii_case("replay") => Self::Replay,
            Ok(value) => panic!("{MODE_ENV} must be replay or record; got {value:?}"),
            Err(_) => Self::Replay,
        }
    }

    fn records(self) -> bool {
        matches!(self, Self::Record)
    }
}

/// Return whether recording is enabled, printing `reason` to stderr when true.
/// Panics if the recording-mode environment variable has an unsupported value.
/// Use this guard to avoid overwriting fixtures that live providers cannot produce.
///
/// ```no_run
/// # use rig_cassette::http::skip_when_recording;
/// # async fn test() {
/// if skip_when_recording("fixture is hand-corrupted tool JSON") {
///     return;
/// }
/// # }
/// ```
#[must_use]
pub fn skip_when_recording(reason: &str) -> bool {
    skips_recording(CassetteMode::current(), reason)
}

fn skips_recording(mode: CassetteMode, reason: &str) -> bool {
    if mode.records() {
        eprintln!("skip (not live-recordable): {reason}");
        return true;
    }
    false
}

/// What a recording session keeps: each exchange scrubbed as a cassette
/// interaction, the created-resource ledger, and why an exchange cannot be
/// kept. The proxy and a [`direct_http`](ProviderCassette::direct_http)
/// client both hand their exchanges to it; a transport of its own (Bedrock's
/// connector) calls [`record_http_interaction`](Self::record_http_interaction).
#[derive(Clone)]
pub struct DirectRecorder {
    /// The kept interactions with their exchanges' numbers, in the order the
    /// exchanges started: ordered replay serves them in that order, whichever
    /// ended first.
    interactions: Arc<std::sync::Mutex<Vec<(u64, CassetteInteraction)>>>,
    ledger: Arc<ledger::LedgerTarget>,
    /// Exchanges that cannot become an interaction, such as a stream that
    /// failed midway; each refuses the recording.
    refusals: Arc<std::sync::Mutex<Vec<String>>>,
    /// The session's one scrubber: what it learned and the placeholders it
    /// numbered hold across the session's exchanges, so two OAuth tokens
    /// stay two placeholders and one token keeps its own.
    scrubber: Arc<std::sync::Mutex<Scrubber>>,
    /// Exchanges the recorder opened and has not yet handed on, which
    /// [`ProviderCassette::try_finish`] waits for.
    in_flight: Arc<AtomicUsize>,
    /// How many exchanges the session started; each takes the next number.
    started: Arc<AtomicU64>,
    /// The structure of every link the session dialled: see [`Self::mark`].
    marks: Arc<std::sync::Mutex<Vec<String>>>,
}

impl fmt::Debug for DirectRecorder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectRecorder")
            .field("ledger", &self.ledger)
            .finish_non_exhaustive()
    }
}

/// Borrowed request bytes and headers supplied to the direct recorder.
pub struct DirectHttpRequest<'a, Headers> {
    /// HTTP method as sent on the wire.
    pub method: &'a str,
    /// Request URI, including its query.
    pub uri: &'a str,
    /// Header name/value pairs as observed on the wire.
    pub headers: Headers,
    /// Original body bytes before any cassette encoding.
    pub body: &'a [u8],
}

/// Borrowed response bytes and headers supplied to the direct recorder.
pub struct DirectHttpResponse<'a, Headers> {
    /// HTTP response status code.
    pub status: u16,
    /// Header name/value pairs as observed on the wire.
    pub headers: Headers,
    /// Original body bytes before any cassette encoding.
    pub body: &'a [u8],
}

impl DirectRecorder {
    /// Scrub and append one complete direct request/response exchange, and
    /// write what its reply created to the ledger.
    pub fn record_http_interaction(
        &self,
        request: DirectHttpRequest<
            '_,
            impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
        >,
        response: DirectHttpResponse<
            '_,
            impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>,
        >,
    ) {
        let request_headers: Vec<_> = request.headers.into_iter().collect();
        let response_headers: Vec<_> = response.headers.into_iter().collect();
        let number = self.next_number();
        // The ledger sees the exchange before its reply reaches the caller.
        ledger::record_created(
            &self.ledger,
            ledger::Sent {
                method: request.method,
                uri: request.uri,
                body: request.body,
            },
            response.status,
            response.body,
        );
        self.keep_exchange(
            number,
            DirectHttpRequest {
                method: request.method,
                uri: request.uri,
                headers: request_headers
                    .iter()
                    .map(|(name, value)| (name.as_ref(), value.as_ref().as_bytes())),
                body: request.body,
            },
            DirectHttpResponse {
                status: response.status,
                headers: response_headers
                    .iter()
                    .map(|(name, value)| (name.as_ref(), value.as_ref().as_bytes())),
                body: response.body,
            },
        );
    }

    /// Scrub and keep one exchange, the session's `number`th to start, as a
    /// cassette interaction.
    fn keep_exchange(
        &self,
        number: u64,
        request: DirectHttpRequest<
            '_,
            impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<[u8]>)>,
        >,
        response: DirectHttpResponse<
            '_,
            impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<[u8]>)>,
        >,
    ) {
        let mut scrubber = crate::lock(&self.scrubber);
        let request_headers: Vec<_> = request.headers.into_iter().collect();
        let response_headers: Vec<_> = response.headers.into_iter().collect();
        let request_text = || {
            request_headers.iter().map(|(name, value)| {
                (
                    name.as_ref(),
                    crate::scrub::HeaderText::from(value.as_ref()),
                )
            })
        };
        let response_text = || {
            response_headers.iter().map(|(name, value)| {
                (
                    name.as_ref(),
                    crate::scrub::HeaderText::from(value.as_ref()),
                )
            })
        };
        let prepared = scrubber.prepare_exchange_with_headers(
            request.uri,
            request_text(),
            crate::scrub::RequestBodyRef::Bytes(request.body),
            response_text(),
            Some(response.body),
        );
        // A body the scrubber could not read whole is withheld: the cassette
        // keeps its size and content type, never its bytes.
        let request_headers: Vec<_> = crate::scrub::recordable_pairs(request_text()).collect();
        let response_headers: Vec<_> = crate::scrub::recordable_pairs(response_text()).collect();
        let request_withheld = prepared.request_withheld().cloned();
        let response_withheld = prepared.response_withheld().cloned();
        let response_headers: Vec<_> = response_headers
            .into_iter()
            .map(|(name, value)| {
                let scrubbed =
                    prepared.scrub_response_header(&mut scrubber, name.as_ref(), value.as_ref());
                (name, scrubbed)
            })
            .collect();
        let request_body = prepared
            .request_body
            .map(|body| scrubber.scrub_prepared(body))
            .unwrap_or_else(|| Bytes::copy_from_slice(request.body));
        let response_body = prepared
            .response_body
            .map(|body| scrubber.scrub_prepared(body))
            .unwrap_or_else(|| Bytes::copy_from_slice(response.body));
        let mut interaction = CassetteInteraction {
            when: recorded_request(request.method, request.uri, request_headers, &request_body),
            then: recorded_response(response.status, response_headers, &response_body),
        };
        if request_withheld.is_some() {
            interaction.when.body = None;
            interaction.when.body_encoding = BodyEncoding::Utf8;
            interaction.when.withheld = request_withheld;
        }
        if response_withheld.is_some() {
            interaction.then.body = None;
            interaction.then.body_encoding = BodyEncoding::Utf8;
            interaction.then.withheld = response_withheld;
        }
        // A redirect to the provider itself is kept as its path, so replay
        // follows it to the replay server.
        let origin = uri_origin(request.uri);
        for header in &mut interaction.then.header {
            if header.name.eq_ignore_ascii_case("location")
                && let Some(local) = origin
                    .as_deref()
                    .and_then(|origin| local_location(origin, &header.value))
            {
                header.value = local;
            }
        }
        scrubber.scrub_request(&mut interaction.when);
        scrubber.scrub_response(&mut interaction.then);
        drop(scrubber);
        self.keep(number, interaction);
    }

    /// The ledger of `exchange`'s reply, which the recorder feeds as the
    /// reply arrives; `None` when the reply creates nothing.
    pub(crate) fn reply_ledger(&self, exchange: &Exchange) -> Option<ledger::ReplyLedger> {
        let request_body = match &exchange.request_body {
            RequestBody::Bytes(body) => body.as_ref(),
            RequestBody::Multipart(_) => &[],
        };
        ledger::ReplyLedger::start(
            self.ledger.clone(),
            ledger::Sent {
                method: &exchange.method,
                uri: &exchange.uri,
                body: request_body,
            },
            exchange.status?.as_u16(),
            exchange.stream_framing(),
        )
    }

    /// Scrub and keep one exchange the proxy or a
    /// [`direct_http`](ProviderCassette::direct_http) client recorded, whose
    /// reply the recorder already wrote to the ledger; one that got no reply
    /// has nothing to replay, and a multipart request is only in the ledger.
    /// An exchange whose reply did not end the way replay would serve it
    /// refuses the recording ([`incomplete`]).
    pub(crate) fn record_exchange(&self, exchange: &Exchange) {
        let Some(status) = exchange.status else {
            // Without it, replay would meet the request with nothing to serve,
            // whether it failed or was cancelled before its headers.
            let text = format!(
                "the request {} {} got no reply ({})",
                exchange.method,
                uri_path(&exchange.uri),
                exchange
                    .error
                    .as_deref()
                    .unwrap_or("it was cancelled before its headers"),
            );
            self.refuse(self.refusal_text(exchange, &text));
            return;
        };
        if let Some(why) = exchange.incomplete() {
            let kind = if exchange.chunks.is_some() {
                "streamed reply"
            } else {
                "reply"
            };
            let text = format!(
                "the {kind} to {} {} {why} ({})",
                exchange.method,
                uri_path(&exchange.uri),
                exchange.error.as_deref().unwrap_or("no error recorded"),
            );
            self.refuse(self.refusal_text(exchange, &text));
            return;
        }
        let RequestBody::Bytes(request_body) = &exchange.request_body else {
            return;
        };
        let response_body = exchange.response_bytes().unwrap_or_default();
        let response_headers = exchange
            .response_headers
            .as_ref()
            .into_iter()
            .flat_map(|headers| {
                headers
                    .iter()
                    .map(|(name, value)| (name.as_str(), value.as_bytes()))
            });
        self.keep_exchange(
            exchange.number,
            DirectHttpRequest {
                method: &exchange.method,
                uri: &exchange.uri,
                headers: exchange
                    .request_headers
                    .iter()
                    .map(|(name, value)| (name.as_str(), value.as_bytes())),
                body: request_body,
            },
            DirectHttpResponse {
                status: status.as_u16(),
                headers: response_headers,
                body: &response_body,
            },
        );
    }

    fn keep(&self, number: u64, interaction: CassetteInteraction) {
        let mut interactions = crate::lock(&self.interactions);
        let at = interactions.partition_point(|(kept, _)| *kept <= number);
        interactions.insert(at, (number, interaction));
    }

    /// The number of the exchange starting now: one more than the last.
    pub(crate) fn next_number(&self) -> u64 {
        self.started.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// The recorder opened an exchange.
    pub(crate) fn exchange_opened(&self) {
        self.in_flight.fetch_add(1, Ordering::SeqCst);
    }

    /// The recorder handed an exchange on.
    pub(crate) fn exchange_closed(&self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    /// Wait up to `limit` for every open exchange to be handed on; `false`
    /// when some still are.
    async fn settled(&self, limit: std::time::Duration) -> bool {
        let deadline = tokio::time::Instant::now() + limit;
        while self.in_flight.load(Ordering::SeqCst) > 0 {
            if tokio::time::Instant::now() >= deadline {
                return false;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        true
    }

    /// `text`, a refusal of `exchange`, scrubbed with the session's scrubber
    /// once it learned the exchange's URL and request headers: a transport
    /// error names the URL it failed on, query and key included.
    fn refusal_text(&self, exchange: &Exchange, text: &str) -> String {
        let mut scrubber = crate::lock(&self.scrubber);
        let inspection = scrubber.learn_request(
            &exchange.uri,
            crate::scrub::header_pairs(&exchange.request_headers),
        );
        if matches!(
            inspection,
            crate::scrub::HeaderInspection::UnknownCredential
        ) {
            return format!("[{} bytes]", text.len());
        }
        scrubber.scrub_text(text)
    }

    fn refuse(&self, why: String) {
        crate::lock(&self.refusals).push(why);
    }

    /// Note one step of a link: its exchange, an entry's number, and the
    /// engine's own words for it. Nothing from the wire or a dial has this type.
    pub(crate) fn mark(&self, exchange: u64, entry: Option<usize>, words: &[&'static str]) {
        let entry = entry.map_or_else(String::new, |entry| format!(" entry {entry}"));
        crate::lock(&self.marks).push(format!("exchange {exchange}{entry}: {}", words.join(" ")));
    }

    /// What a failed or refused pass keeps. A session that dialled a link
    /// keeps its marks and no exchange at all: what one message taught the
    /// scrubber too late, or never, is in none of them.
    fn attempt(&self) -> Option<String> {
        let exchanges = self.recorded_yaml();
        if !self.linked() {
            return exchanges.map(|yaml| scrub_cassette_contents(&yaml));
        }
        let marks = crate::lock(&self.marks).join("\n");
        (!self.learned_in(&marks)).then_some(marks)
    }

    /// The last check of a session that dialled a link, on each text it
    /// would write or say: whether a value its scrubber learned as a secret
    /// is anywhere in it. A fixture is searched as written, and in every key,
    /// string and number it parses to, its base64 bodies decoded.
    fn learned_in(&self, written: &str) -> bool {
        let mut all = json!([written]);
        if let Ok(fixture) = try_parse_cassette_interactions(Path::new(""), written) {
            all = json!([written, fixture, decoded_base64_body_texts(&fixture)]);
        }
        crate::lock(&self.scrubber).finds(&all)
    }

    /// Whether the session dialled a link. A dial is marked before anything
    /// of it is kept, so exchanges read before this said no hold no link.
    fn linked(&self) -> bool {
        !crate::lock(&self.marks).is_empty()
    }

    /// The kept interactions as YAML, scrubbed again with the session's
    /// scrubber, which by now knows every value the session learned: a
    /// credential that a later exchange taught, such as a token an early reply
    /// held and a later request sends as its key, leaves the earlier ones too.
    /// `None` when nothing was kept.
    fn recorded_yaml(&self) -> Option<String> {
        let mut interactions: Vec<_> = crate::lock(&self.interactions)
            .iter()
            .map(|(_, interaction)| interaction.clone())
            .collect();
        if interactions.is_empty() {
            return None;
        }
        // The interactions' lock is released before the scrubber's is taken:
        // the two locks are never held together.
        crate::lock(&self.scrubber).scrub_interactions(&mut interactions);
        Some(serialize_cassette_interactions(&interactions))
    }

    /// Why the recording is refused: the recorder's own reasons, then `more`.
    /// For a session that dialled a link, a refusal that fails
    /// [`Self::learned_in`] is withheld: [`LEARNED`] is said for it, or
    /// [`WITHHELD`] when that sentence fails the check too.
    fn refusals(&self, more: Vec<String>) -> Vec<String> {
        let refusals = crate::lock(&self.refusals).clone();
        let withheld = |why: String| {
            let clean = |said: &&str| !(self.linked() && self.learned_in(said));
            let said = [why.as_str(), LEARNED].into_iter().find(clean);
            said.unwrap_or(WITHHELD).to_owned()
        };
        refusals.into_iter().chain(more).map(withheld).collect()
    }
}

/// The path of `uri`, or `uri` itself when it does not parse.
pub(crate) fn uri_path(uri: &str) -> String {
    url::Url::parse(uri).map_or_else(|_| uri.to_owned(), |url| url.path().to_owned())
}

/// The scheme, host and port of `uri`; `None` when it is not an absolute URL.
fn uri_origin(uri: &str) -> Option<String> {
    url::Url::parse(uri)
        .ok()
        .map(|url| url.origin().ascii_serialization())
}

/// A `location` on `origin` itself as its path and query, so a client follows
/// it to wherever the request went (the proxy, the replay server); `None`
/// for a relative location or one elsewhere, which stays as it is.
pub(crate) fn local_location(origin: &str, location: &str) -> Option<String> {
    let target = url::Url::parse(location).ok()?;
    let origin = url::Url::parse(origin).ok()?;
    (target.origin() == origin.origin()).then(|| {
        let mut local = target.path().to_owned();
        if let Some(query) = target.query() {
            local.push('?');
            local.push_str(query);
        }
        local
    })
}

/// How long [`ProviderCassette::try_finish`] waits for exchanges still under
/// way before it refuses the recording.
const IN_FLIGHT_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// How a recording session reaches the provider. Replay never reaches it,
/// so the transport is irrelevant then.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordVia {
    /// A local server forwards every request to the provider through the
    /// session's [`DirectRecorder`] and streams the reply back (the default;
    /// the client is pointed at the proxy's URL).
    Proxy,
    /// The client talks to the provider itself, through
    /// [`direct_http`](ProviderCassette::direct_http) or a transport that
    /// hands its exchanges to the session's [`DirectRecorder`].
    Direct,
}

/// A recording or replay session with an explicitly located fixture.
pub struct ProviderCassette {
    server: CassetteServer,
    cassette_path: PathBuf,
    base_path: String,
    mode: CassetteMode,
    provider: &'static str,
    scenario: &'static str,
    expected_failures: Arc<AtomicU8>,
    attempt_root: PathBuf,
    clock: CassetteClock,
    /// Whether a recording that holds a link may be written to the fixture.
    replays_links: bool,
}

enum CassetteServer {
    /// A recording: `recorder` keeps every exchange, which reach the
    /// provider through `proxy` or, without one, through the session's
    /// [`direct_http`](ProviderCassette::direct_http) client.
    Recording {
        recorder: DirectRecorder,
        proxy: Option<proxy::Proxy>,
        /// The session's [`proxy::Raw`] transport under the recorder, which
        /// the proxy forwards through and `direct_http` sends through.
        http: DynHttpClient,
    },
    Replay(ReplayServer),
}

impl CassetteServer {
    /// The exchanges a recording session captured, as YAML; `None` for replay
    /// or when nothing was exchanged.
    fn recorded_yaml(&self) -> Option<String> {
        match self {
            Self::Recording { recorder, .. } => recorder.recorded_yaml(),
            Self::Replay(_) => None,
        }
    }

    fn base_url(&self) -> String {
        match self {
            Self::Recording {
                proxy: Some(proxy), ..
            } => proxy.base_url.clone(),
            Self::Recording { recorder, .. } => recorder.ledger.origin.clone(),
            Self::Replay(server) => server.base_url(),
        }
    }
}

impl fmt::Debug for ProviderCassette {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderCassette")
            .field("cassette_path", &self.cassette_path)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl ProviderCassette {
    /// Start a session beneath `cassette_root`, using the ambient mode and proxy
    /// recording. Panics for an invalid upstream URL or unusable replay fixture.
    pub async fn start(
        cassette_root: &Path,
        provider: &'static str,
        spec: impl Into<CassetteSpec>,
        real_base_url: &str,
    ) -> Self {
        Self::start_via(
            RecordVia::Proxy,
            cassette_root,
            provider,
            spec,
            real_base_url,
        )
        .await
    }

    /// Start a session in the ambient [`CassetteMode`], using `transport` for
    /// recording only. Panics for an invalid mode, URL, or unusable replay fixture.
    pub async fn start_via(
        transport: RecordVia,
        cassette_root: &Path,
        provider: &'static str,
        spec: impl Into<CassetteSpec>,
        real_base_url: &str,
    ) -> Self {
        let spec = spec.into();
        let cassette_path = cassette_path(cassette_root, provider, spec.scenario);
        Self::start_at(
            transport,
            provider,
            spec,
            real_base_url,
            CassetteMode::current(),
            cassette_path,
        )
        .await
    }

    /// Start with an explicit mode and fixture path, ignoring the ambient mode.
    /// `transport` selects how recording reaches the provider. Panics with the
    /// [`CassetteError`] that [`Self::try_start_at`] would return.
    pub async fn start_at(
        transport: RecordVia,
        provider: &'static str,
        spec: CassetteSpec,
        real_base_url: &str,
        mode: CassetteMode,
        cassette_path: PathBuf,
    ) -> Self {
        Self::try_start_at(
            transport,
            provider,
            spec,
            real_base_url,
            mode,
            cassette_path,
        )
        .await
        .unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Self::start_at`] without panicking. Returns an error for an invalid
    /// upstream URL, a missing, unreadable or malformed replay fixture or
    /// clock sidecar, and a local server that cannot bind.
    ///
    /// ```no_run
    /// # use rig_cassette::http::{CassetteError, CassetteMode, CassetteSpec, ProviderCassette, RecordVia};
    /// # async fn replay() -> Result<(), CassetteError> {
    /// let cassette = ProviderCassette::try_start_at(
    ///     RecordVia::Proxy,
    ///     "openai",
    ///     CassetteSpec::new("completion"),
    ///     "https://api.openai.com/v1",
    ///     CassetteMode::Replay,
    ///     "sessions/openai/completion.yaml".into(),
    /// )
    /// .await?;
    /// // Point a client at `cassette.base_url()` and run the session.
    /// cassette.try_finish().await
    /// # }
    /// ```
    pub async fn try_start_at(
        transport: RecordVia,
        provider: &'static str,
        spec: CassetteSpec,
        real_base_url: &str,
        mode: CassetteMode,
        cassette_path: PathBuf,
    ) -> Result<Self, CassetteError> {
        Self::try_start_with_attempts(
            transport,
            provider,
            spec,
            real_base_url,
            mode,
            cassette_path,
            attempt_root(),
        )
        .await
    }

    /// [`Self::try_start_at`] with failed recordings and the ledger under
    /// `attempt_root` instead of the ambient [`attempt_root`].
    async fn try_start_with_attempts(
        transport: RecordVia,
        provider: &'static str,
        spec: CassetteSpec,
        real_base_url: &str,
        mode: CassetteMode,
        cassette_path: PathBuf,
        attempt_root: PathBuf,
    ) -> Result<Self, CassetteError> {
        let (snapshots, spec) = if mode.records() {
            (SnapshotMode::Off, spec)
        } else {
            let spec = match spec.body_matching {
                Some(_) => spec,
                None => CassetteSpec {
                    body_matching: Some(BodyMatching::current(&cassette_path)?),
                    ..spec
                },
            };
            (SnapshotMode::current(&cassette_path)?, spec)
        };
        Self::try_start_session(
            transport,
            provider,
            spec,
            real_base_url,
            mode,
            cassette_path,
            attempt_root,
            snapshots,
        )
        .await
    }

    /// [`Self::try_start_with_attempts`] with an explicit request snapshot
    /// mode instead of the ambient `RIG_CASSETTE_SNAPSHOTS`, and the body
    /// matching `spec` names instead of the ambient `RIG_CASSETTE_MATCHING`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the session inputs, each from a distinct public entry point"
    )]
    async fn try_start_session(
        transport: RecordVia,
        provider: &'static str,
        spec: CassetteSpec,
        real_base_url: &str,
        mode: CassetteMode,
        cassette_path: PathBuf,
        attempt_root: PathBuf,
        snapshots: SnapshotMode,
    ) -> Result<Self, CassetteError> {
        let scenario = spec.scenario;
        let ledger_path = attempt_root.join(ledger::LEDGER_FILE);
        let policy = CassettePolicy::for_scenario(provider, spec);
        let upstream = UpstreamBase::parse(real_base_url, &cassette_path)?;
        // Everything that can fail runs before the replay server exists, so
        // an error never drops an unplayed server and trips its guard.
        let replay = if mode.records() {
            None
        } else {
            if !cassette_path.exists() {
                return Err(CassetteError::MissingFixture {
                    path: cassette_path,
                });
            }
            let interactions = load_replay_interactions(&cassette_path).await?;
            let recorded: Vec<Value> = interactions.iter().map(recorded_body_view).collect();
            let shapes = (policy.body_matching == BodyMatching::Shape).then(|| ReplayShapes {
                keys: recorded.iter().map(shape::shape_key).collect(),
                views: recorded.clone(),
            });
            let snapshots = RequestSnapshots::load(snapshots, &cassette_path, recorded)?;
            Some((interactions, snapshots, shapes))
        };
        let clock = CassetteClock::start(mode, &cassette_path)?;
        let server = if let Some((interactions, snapshots, shapes)) = replay {
            CassetteServer::Replay(
                ReplayServer::start(&cassette_path, interactions, policy, snapshots, shapes)
                    .await?,
            )
        } else {
            let recorder = DirectRecorder {
                interactions: Arc::default(),
                ledger: Arc::new(ledger::LedgerTarget {
                    path: ledger_path,
                    provider: provider.to_owned(),
                    scenario: scenario.to_owned(),
                    origin: upstream.origin.clone(),
                }),
                refusals: Arc::default(),
                scrubber: Arc::default(),
                in_flight: Arc::default(),
                started: Arc::default(),
                marks: Arc::default(),
            };
            let bind_error = |source| CassetteError::Bind {
                path: cassette_path.clone(),
                source,
            };
            let http = traffic::recorded(
                DynHttpClient::new(proxy::Raw::new().map_err(bind_error)?),
                traffic::Sink::Cassette(recorder.clone()),
            );
            let proxy = match transport {
                RecordVia::Direct => None,
                RecordVia::Proxy => Some(
                    proxy::Proxy::start(upstream.origin.clone(), http.clone())
                        .await
                        .map_err(bind_error)?,
                ),
            };
            CassetteServer::Recording {
                recorder,
                proxy,
                http,
            }
        };

        Ok(Self {
            server,
            cassette_path,
            base_path: upstream.path,
            mode,
            provider,
            scenario,
            expected_failures: Arc::new(AtomicU8::new(spec.expected_failures)),
            attempt_root,
            clock,
            replays_links: std::env::var_os(LINK_REPLAY_ENV).is_some(),
        })
    }

    /// The session's recorded clock: wall time while recording, the same
    /// readings in the same order on replay. See [`CassetteClock`].
    pub fn clock(&self) -> CassetteClock {
        self.clock.clone()
    }

    /// Wait `duration` while recording, so a live provider sees the pause;
    /// return at once on replay. Panics above [`MAX_PAUSE`] (60 s): no
    /// cassette test waits longer.
    pub async fn pause(&self, duration: std::time::Duration) {
        self.clock.pause(duration).await;
    }

    /// Write completed, scrubbed exchanges to `path` without finalizing recording.
    /// Return `false` for replay, a session that dialled a link, empty recordings,
    /// export or parsing failures, failed safety checks, or write errors. Empty
    /// snapshots never replace a file.
    pub async fn checkpoint_recording(&self, path: &Path) -> bool {
        let Some(yaml) = self.server.recorded_yaml() else {
            return false;
        };
        // What a link's session may write is decided when it finishes, and not before.
        if matches!(&self.server, CassetteServer::Recording { recorder, .. } if recorder.linked()) {
            return false;
        }
        let redacted = scrub_cassette_contents(&yaml);
        cassette_safety_failures(path, &redacted).is_empty()
            && write_cassette_atomically(path, redacted.as_bytes())
                .await
                .is_ok()
    }

    /// The client for a [`RecordVia::Direct`] session. While recording, it
    /// sends through the session's transport, the one the proxy forwards
    /// through, so the recorder keeps every reply as the provider sent it,
    /// binary, streamed and error replies included; on top, a non-success
    /// reply becomes the error providers expect of rig-reqwest. In replay it
    /// is rig-reqwest's client for the replay server. Recording follows no
    /// redirect, so a 3xx is a provider error here while replay would follow
    /// it: an endpoint that redirects must record with [`RecordVia::Proxy`].
    pub fn direct_http(&self) -> DynHttpClient {
        match &self.server {
            CassetteServer::Recording {
                proxy: None, http, ..
            } => DynHttpClient::new(proxy::ProviderErrors(http.clone())),
            _ => DynHttpClient::new(rig_reqwest::ReqwestClient::default()),
        }
    }

    /// Return the direct recorder only for an active direct-recording session.
    pub fn direct_recorder(&self) -> Option<DirectRecorder> {
        match &self.server {
            CassetteServer::Recording {
                recorder,
                proxy: None,
                ..
            } => Some(recorder.clone()),
            _ => None,
        }
    }

    /// Return the session endpoint, preserving the upstream base path.
    pub fn base_url(&self) -> String {
        format!("{}{}", self.server.base_url(), self.base_path)
    }

    /// Return an invalid key for recording auth failures, or the scrubbed dummy
    /// key for replay.
    pub fn bogus_api_key(&self) -> String {
        // Handing out a rejected credential makes the rejection the subject.
        self.expect_account_failure(AccountFailure::Auth);
        if self.mode.records() {
            "invalid-edge-matrix-key".to_string()
        } else {
            DUMMY_API_KEY.to_string()
        }
    }

    /// Declare `failure` as this session's subject, so the recording may keep
    /// a reply [`account_failure`] classifies as one. Call it from a wrapper
    /// that presents a rejected or missing credential on purpose.
    pub fn expect_account_failure(&self, failure: AccountFailure) {
        self.expected_failures
            .fetch_or(failure.bit(), Ordering::Relaxed);
    }

    /// Return the named environment key when recording, or a dummy key for replay.
    /// Panics when recording and the variable is missing or non-Unicode.
    pub fn api_key(&self, env_name: &str) -> String {
        if self.mode.records() {
            std::env::var(env_name).unwrap_or_else(|_| {
                panic!("{env_name} must be set when {MODE_ENV}={:?}", self.mode)
            })
        } else {
            DUMMY_API_KEY.to_string()
        }
    }

    /// Write a scrubbed recording or assert complete replay consumption and shut
    /// down. Panics with the [`CassetteError`] that [`Self::try_finish`] would
    /// return. A recording holding an undeclared account failure (see
    /// [`account_failure`]) is not written to the fixture: it goes to
    /// [`attempt_root`] and this panics.
    pub async fn finish(self) {
        if let Err(error) = self.try_finish().await {
            panic!("{error}");
        }
    }

    /// [`Self::finish`] without panicking. Returns an error for a replay that
    /// left interactions or clock readings unused or refused a request, and
    /// for a recording that is empty, refused, unsafe after scrubbing, or
    /// cannot be written. A refused recording is kept under [`attempt_root`],
    /// and [`CassetteError::RecordingRefused`] says where. The local servers
    /// are shut down on every path, and dropping what remains never panics.
    pub async fn try_finish(self) -> Result<(), CassetteError> {
        let expected = self.expected_failures.load(Ordering::Relaxed);
        let Self {
            server,
            cassette_path,
            provider,
            scenario,
            attempt_root,
            clock,
            replays_links,
            ..
        } = self;

        let (yaml, refusals, attempt) = match server {
            CassetteServer::Replay(mut server) => {
                let consumed = server.check_consumed(&cassette_path).await;
                server.shutdown().await;
                consumed?;
                return clock.finish(&cassette_path).await;
            }
            CassetteServer::Recording {
                recorder, proxy, ..
            } => {
                // An exchange still under way, such as a proxied stream whose
                // client went away while the provider kept the socket open,
                // must reach the recording before it is read.
                let settled = recorder.settled(IN_FLIGHT_WAIT).await;
                drop(proxy);
                let mut refusals = Vec::new();
                if !settled {
                    refusals.push(format!(
                        "{} exchanges were still under way {}s after the test ended",
                        recorder.in_flight.load(Ordering::SeqCst),
                        IN_FLIGHT_WAIT.as_secs()
                    ));
                }
                let yaml = recorder.recorded_yaml();
                let (attempt, linked) = (recorder.attempt(), recorder.linked());
                if let Some(yaml) = &yaml {
                    refusals.extend(recording_refusals(provider, yaml, expected, linked));
                    refusals.extend(link::named(&recorder).map(str::to_owned));
                    if linked && recorder.learned_in(&scrub_cassette_contents(yaml)) {
                        refusals.push(LEARNED.to_owned());
                    }
                    let recorded = crate::lock(&recorder.interactions);
                    let links = recorded.iter().any(|(_, held)| held.then.link.is_some());
                    if !replays_links && links {
                        refusals.push(format!(
                            "a link is accepted only after a replay of it with no key: record it \
                             with `cargo xtask cassette record`, which sets {LINK_REPLAY_ENV}"
                        ));
                    }
                }
                // Every refusal is searched here, once the scrubber has learned all it will.
                (yaml, recorder.refusals(refusals), attempt)
            }
        };

        if !refusals.is_empty() {
            let kept_at = write_attempt(&attempt_root, provider, scenario, attempt).await;
            return Err(CassetteError::RecordingRefused {
                path: cassette_path,
                refusals,
                kept_at,
            });
        }
        let Some(yaml) = yaml else {
            return Err(CassetteError::EmptyRecording {
                path: cassette_path,
            });
        };
        write_scrubbed_cassette(&cassette_path, &yaml).await?;
        clock.finish(&cassette_path).await
    }

    /// Finalize after a successful test, preserving its original panic otherwise.
    /// A failed recording is kept under [`attempt_root`], never over the fixture.
    pub async fn finish_after_test(self, test_result: Result<(), PanicPayload>) {
        match test_result {
            Ok(()) => self.finish().await,
            Err(payload) => {
                self.keep_failed_attempt().await;
                resume_unwind(payload);
            }
        }
    }

    /// Finalize after a successful fallible test, preserving its failure otherwise.
    /// A failed recording is kept under [`attempt_root`], never over the fixture.
    pub async fn finish_after_test_result<E>(
        self,
        test_result: Result<Result<(), E>, PanicPayload>,
    ) -> Result<(), E> {
        match test_result {
            Ok(Ok(())) => {
                self.finish().await;
                Ok(())
            }
            Ok(Err(error)) => {
                self.keep_failed_attempt().await;
                Err(error)
            }
            Err(payload) => {
                self.keep_failed_attempt().await;
                resume_unwind(payload)
            }
        }
    }

    /// Save a failed recording pass's exchanges under [`attempt_root`], so
    /// the ids it created stay recoverable. Replay sessions keep nothing.
    async fn keep_failed_attempt(mut self) {
        // The test's own failure is the report: the drop guard of the replay
        // it left unplayed must not replace it.
        if let CassetteServer::Replay(server) = &mut self.server {
            server.checked = true;
            return;
        }
        let Self {
            server,
            provider,
            scenario,
            attempt_root,
            ..
        } = self;
        let attempt = match &server {
            CassetteServer::Recording { recorder, .. } => recorder.attempt(),
            CassetteServer::Replay(_) => None,
        };
        if let Some(path) = write_attempt(&attempt_root, provider, scenario, attempt).await {
            eprintln!("failed recording kept at {}", path.display());
        }
    }
}

struct ReplayServer {
    addr: SocketAddr,
    state: Arc<Mutex<ReplayState>>,
    shutdown: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
    /// `finish` asserted consumption: the drop guard has nothing to add.
    checked: bool,
    /// The session's links: their tapes, virtual time and failures.
    links: Arc<std::sync::Mutex<link::Deck>>,
}

impl ReplayServer {
    async fn start(
        cassette_path: &Path,
        interactions: Vec<ReplayInteraction>,
        policy: CassettePolicy,
        snapshots: Option<RequestSnapshots>,
        shapes: Option<ReplayShapes>,
    ) -> Result<Self, CassetteError> {
        let bind_error = |source| CassetteError::Bind {
            path: cassette_path.to_path_buf(),
            source,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.map_err(bind_error)?;
        let addr = listener.local_addr().map_err(bind_error)?;
        let state = Arc::new(Mutex::new(ReplayState {
            cassette_path: cassette_path.to_path_buf(),
            interactions,
            misses: Vec::new(),
            policy,
            snapshots,
            shapes,
            contextual_shapes: None,
        }));
        let app = Router::new()
            .fallback(any(replay_request))
            .with_state(state.clone());

        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let task = tokio::spawn(async move {
            let result = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await
                .map_err(|error| format!("replay server should run: {error}"));

            if let Err(error) = result {
                panic!("{error}");
            }
        });

        Ok(Self {
            addr,
            state,
            shutdown: Some(shutdown_tx),
            task: Some(task),
            checked: false,
            links: Arc::default(),
        })
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Check that replay played every interaction and refused nothing, then
    /// check or write the request snapshot. This disarms the drop guard
    /// whatever the outcome.
    async fn check_consumed(&mut self, cassette_path: &Path) -> Result<(), CassetteError> {
        self.checked = true;
        crate::lock(&self.links).finish(cassette_path)?;
        let state = self.state.lock().await;
        if let Some(error) = replay_mismatch(cassette_path, &state.interactions, &state.misses) {
            return Err(error);
        }
        state
            .snapshots
            .as_ref()
            .map_or(Ok(()), RequestSnapshots::finish)
    }

    async fn shutdown(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }

        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for ReplayServer {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if self.checked || std::thread::panicking() {
            return;
        }
        // Early test returns must not hide unused interactions or refused requests.
        // Fully consumed sessions can be dropped without an explicit finish.
        let Ok(state) = self.state.try_lock() else {
            return;
        };
        let links = crate::lock(&self.links).finish(&state.cassette_path);
        let failure = links.err().map(|error| error.to_string());
        let failure = failure.or_else(|| {
            replay_completion_failure_message(
                &state.cassette_path,
                &state.interactions,
                &state.misses,
            )
        });
        let failure = failure.or_else(|| {
            state
                .snapshots
                .as_ref()
                .and_then(|snapshots| snapshots.finish().err())
                .map(|error| error.to_string())
        });
        if let Some(message) = failure {
            panic!("{message}\n(the replay session was dropped without `finish`)");
        }
    }
}

struct ReplayState {
    cassette_path: PathBuf,
    interactions: Vec<ReplayInteraction>,
    misses: Vec<ReplayMiss>,
    policy: CassettePolicy,
    snapshots: Option<RequestSnapshots>,
    /// Each interaction's coarse shape key and body, under shape matching.
    shapes: Option<ReplayShapes>,
    /// Normalized projections reused while authoritative request credentials agree.
    contextual_shapes: Option<(Scrubber, Arc<ReplayShapes>)>,
}

/// What shape matching keeps of each recorded interaction.
struct ReplayShapes {
    /// The coarse shape key of each recorded body.
    keys: Vec<Value>,
    /// Each recorded body as [`snapshot::body_view`] reads it.
    views: Vec<Value>,
}

#[derive(Clone, Debug)]
struct ReplayMiss {
    diagnostic: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CassetteInteraction {
    when: CassetteRequest,
    then: CassetteResponse,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CassetteRequest {
    path: String,
    method: String,
    #[serde(default)]
    query_param: Vec<NameValue>,
    #[serde(default)]
    header: Vec<NameValue>,
    body: Option<String>,
    #[serde(default, skip_serializing_if = "BodyEncoding::is_utf8")]
    body_encoding: BodyEncoding,
    /// A body recording could not read whole and scrub, kept by its size
    /// and content type only; replay refuses the exchange.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    withheld: Option<crate::scrub::OpaqueBody>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CassetteResponse {
    status: u16,
    #[serde(default)]
    header: Vec<NameValue>,
    body: Option<String>,
    #[serde(default, skip_serializing_if = "BodyEncoding::is_utf8")]
    body_encoding: BodyEncoding,
    /// A body recording could not read whole and scrub, kept by its size
    /// and content type only; replay refuses the exchange.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    withheld: Option<crate::scrub::OpaqueBody>,
    /// The link this reply opened or refused: the request was a dial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    link: Option<link::Link>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum BodyEncoding {
    #[default]
    Utf8,
    Base64,
}

impl BodyEncoding {
    fn is_utf8(&self) -> bool {
        matches!(self, Self::Utf8)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct NameValue {
    name: String,
    value: String,
}

/// A recorded interaction decoded for serving, so serving it cannot fail.
struct ReplayInteraction {
    when: CassetteRequest,
    /// `when.body` decoded.
    request_body: Option<Vec<u8>>,
    reply: ReplayReply,
    /// The link the request dialled: only a dial matches this interaction.
    link: Option<link::Link>,
    consumed: bool,
}

/// A recorded response as valid HTTP.
struct ReplayReply {
    status: StatusCode,
    headers: axum::http::HeaderMap,
    body: ReplayBody,
    /// A body recording withheld; replay refuses the exchange.
    withheld: Option<crate::scrub::OpaqueBody>,
}

enum ReplayBody {
    Whole(Bytes),
    /// An SSE body, served in fragments.
    Sse(Vec<Bytes>),
}

impl ReplayInteraction {
    /// Decode `interaction`, or say why the replay server could not serve it:
    /// a recorded body that does not decode, or a response that is not valid HTTP.
    fn parse(interaction: CassetteInteraction) -> Result<Self, String> {
        let CassetteInteraction { when, then } = interaction;
        let request_body = when
            .body
            .as_deref()
            .map(|body| decode_body(body, when.body_encoding))
            .transpose()
            .map_err(|error| format!("request body does not decode: {error}"))?;
        let status = StatusCode::from_u16(then.status)
            .map_err(|error| format!("response status {}: {error}", then.status))?;
        then.link.as_ref().map_or(Ok(()), link::Link::check)?;
        let mut headers = axum::http::HeaderMap::new();
        for header in &then.header {
            // No skipped name is on the response allowlist, so a recording holds none:
            // `a_rejected_dial_is_recorded_as_the_refusal_it_was` pins that.
            if is_hop_by_hop_header(&header.name) {
                continue;
            }
            let name = HeaderName::from_bytes(header.name.as_bytes()).map_err(|error| {
                format!("invalid response header name {:?}: {error}", header.name)
            })?;
            let value = HeaderValue::from_str(&header.value).map_err(|error| {
                format!(
                    "invalid value for response header {:?}: {error}",
                    header.name
                )
            })?;
            headers
                .try_append(name, value)
                .map_err(|error| format!("too many response headers: {error}"))?;
        }
        let body = then.body.unwrap_or_default();
        let body = if then.body_encoding == BodyEncoding::Base64 {
            let bytes = decode_body(&body, BodyEncoding::Base64)
                .map_err(|error| format!("response body does not decode: {error}"))?;
            ReplayBody::Whole(bytes.into())
        } else if then.link.is_none() && is_sse_response(&then.header) {
            ReplayBody::Sse(sse_body_chunks(&body))
        } else {
            ReplayBody::Whole(body.into())
        };
        Ok(Self {
            when,
            request_body,
            reply: ReplayReply {
                status,
                headers,
                body,
                withheld: then.withheld,
            },
            link: then.link,
            consumed: false,
        })
    }
}

impl ReplayReply {
    fn response(&self) -> Response {
        let body = match &self.body {
            ReplayBody::Whole(bytes) => Body::from(bytes.clone()),
            ReplayBody::Sse(chunks) => Body::from_stream(stream::iter(
                chunks.clone().into_iter().map(Ok::<Bytes, Infallible>),
            )),
        };
        let mut response = Response::new(body);
        *response.status_mut() = self.status;
        *response.headers_mut() = self.headers.clone();
        response
    }
}

#[cfg(test)]
fn assert_replay_finished(
    cassette_path: &Path,
    interactions: &[ReplayInteraction],
    misses: &[ReplayMiss],
) {
    if let Some(message) = replay_completion_failure_message(cassette_path, interactions, misses) {
        panic!("{message}");
    }
}

fn replay_completion_failure_message(
    cassette_path: &Path,
    interactions: &[ReplayInteraction],
    misses: &[ReplayMiss],
) -> Option<String> {
    replay_mismatch(cassette_path, interactions, misses).map(|error| error.to_string())
}

/// The replay failure for interactions left unplayed and requests refused,
/// or `None` when replay played the fixture exactly.
fn replay_mismatch(
    cassette_path: &Path,
    interactions: &[ReplayInteraction],
    misses: &[ReplayMiss],
) -> Option<CassetteError> {
    let unused_interactions = interactions
        .iter()
        .enumerate()
        .filter(|(_, interaction)| !interaction.consumed)
        .map(|(index, interaction)| {
            format!(
                "[{index}] {} {}",
                interaction.when.method, interaction.when.path
            )
        })
        .collect::<Vec<_>>();
    let unexpected_requests = misses
        .iter()
        .map(|miss| miss.diagnostic.clone())
        .collect::<Vec<_>>();
    (!unused_interactions.is_empty() || !unexpected_requests.is_empty()).then(|| {
        CassetteError::ReplayMismatch {
            path: cassette_path.to_path_buf(),
            unused_interactions,
            unexpected_requests,
        }
    })
}

/// Read, parse and check the fixture a replay session serves.
async fn load_replay_interactions(
    cassette_path: &Path,
) -> Result<Vec<ReplayInteraction>, CassetteError> {
    let contents = tokio::fs::read_to_string(cassette_path)
        .await
        .map_err(|source| CassetteError::UnreadableFixture {
            path: cassette_path.to_path_buf(),
            source,
        })?;
    try_parse_cassette_interactions(cassette_path, &contents)?
        .into_iter()
        .enumerate()
        .map(|(index, interaction)| {
            ReplayInteraction::parse(interaction).map_err(|reason| {
                CassetteError::InvalidInteraction {
                    path: cassette_path.to_path_buf(),
                    index,
                    reason,
                }
            })
        })
        .collect()
}

fn parse_cassette_interactions(cassette_path: &Path, contents: &str) -> Vec<CassetteInteraction> {
    try_parse_cassette_interactions(cassette_path, contents)
        .unwrap_or_else(|error| panic!("{error}"))
}

fn try_parse_cassette_interactions(
    cassette_path: &Path,
    contents: &str,
) -> Result<Vec<CassetteInteraction>, CassetteError> {
    serde_yaml::Deserializer::from_str(contents)
        .map(|document| {
            CassetteInteraction::deserialize(document).map_err(|source| {
                CassetteError::MalformedFixture {
                    path: cassette_path.to_path_buf(),
                    source,
                }
            })
        })
        .collect()
}

async fn replay_request(
    State(state): State<Arc<Mutex<ReplayState>>>,
    method: Method,
    uri: axum::http::Uri,
    headers: axum::http::HeaderMap,
    body: Bytes,
) -> Response {
    let mut state = state.lock().await;
    let request = IncomingRequest {
        method,
        uri,
        headers,
        body,
        context: std::sync::OnceLock::new(),
    };
    let policy = state.policy;
    let withheld = unplayed_matching_index(
        policy,
        &state.interactions,
        |_, interaction| {
            (interaction.when.withheld.is_some() || interaction.reply.withheld.is_some())
                && interaction.link.is_none()
                && request_line_matches(policy, &request, &interaction.when)
        },
        |_| 0,
    );
    if matches!(policy.replay_matching, ReplayMatching::Ordered)
        && let Some(response) = withheld.and_then(|index| refuse_withheld(&mut state, index))
    {
        return response;
    }
    let normalize = |view: &Value| normalize_request_view(&request, view);
    let sent = if state.snapshots.is_some() || state.shapes.is_some() {
        match incoming_body_view(&request) {
            Ok(view) => Some(view),
            Err(error) => {
                if let Some(response) =
                    withheld.and_then(|index| refuse_withheld(&mut state, index))
                {
                    return response;
                }
                let diagnostic = format!("request body cannot be inspected: {error}");
                state.misses.push(ReplayMiss {
                    diagnostic: diagnostic.clone(),
                });
                let mut response = Response::new(Body::from(diagnostic));
                *response.status_mut() = StatusCode::NOT_FOUND;
                return response;
            }
        }
    } else {
        None
    };
    let context = request.context();
    let cached = state
        .contextual_shapes
        .as_ref()
        .and_then(|(previous, shapes)| {
            previous
                .same_credentials(context)
                .then(|| Arc::clone(shapes))
        });
    let contextual_shapes = if cached.is_some() {
        cached
    } else {
        let contextual_shapes = state.shapes.as_ref().map(|shapes| {
            let views: Vec<_> = shapes.views.iter().map(normalize).collect();
            let keys = views
                .iter()
                .zip(&shapes.views)
                .zip(&shapes.keys)
                .map(|((view, original), key)| {
                    if view == original {
                        key.clone()
                    } else {
                        shape::shape_key(view)
                    }
                })
                .collect();
            Arc::new(ReplayShapes { keys, views })
        });
        state.contextual_shapes = contextual_shapes
            .as_ref()
            .map(|shapes| (context.clone(), Arc::clone(shapes)));
        contextual_shapes
    };
    let sent_shape = contextual_shapes
        .as_ref()
        .zip(sent.as_ref())
        .map(|(_, sent)| shape::shape_key(sent));
    let shapes = contextual_shapes
        .as_ref()
        .zip(sent_shape.as_ref())
        .map(|(shapes, sent)| ShapeKeys {
            recorded: &shapes.keys,
            sent,
        });
    // Unordered shape matching serves the interaction the request is
    // closest to: its snapshot's expected body when snapshots check, else
    // the recording.
    let distance = |index: usize| match (&state.snapshots, &contextual_shapes, &sent) {
        (Some(snapshots), _, Some(sent)) => snapshots.distance(index, sent, normalize),
        (None, Some(shapes), Some(sent)) => shapes
            .views
            .get(index)
            .map_or(usize::MAX, |view| snapshot::diff(view, sent).len()),
        _ => usize::MAX,
    };

    let Some(index) =
        matching_interaction_index(policy, &state.interactions, &request, shapes, distance)
    else {
        if let Some(response) = withheld.and_then(|index| refuse_withheld(&mut state, index)) {
            return response;
        }
        // The interaction the request was most likely meant for, compared
        // with what its snapshot expects.
        let snapshot_diff =
            state
                .snapshots
                .as_ref()
                .zip(sent.as_ref())
                .and_then(|(snapshots, sent)| {
                    let candidate = miss_candidate_index(policy, &state.interactions, &request)?;
                    snapshots.difference(candidate, sent, normalize)
                });
        if let Some(difference) = &snapshot_diff {
            eprintln!(
                "replay of {} refused a request that differs from its snapshot at {difference}",
                state.cassette_path.display()
            );
        }
        let message = replay_miss_message(
            policy,
            &request,
            &state.interactions,
            shapes,
            snapshot_diff.as_deref(),
        );
        let diagnostic = match &snapshot_diff {
            Some(difference) => format!("{message}\nsnapshot difference at {difference}"),
            None => message.clone(),
        };
        state.misses.push(ReplayMiss { diagnostic });
        let mut response = Response::new(Body::from(message));
        *response.status_mut() = StatusCode::NOT_FOUND;
        response
            .headers_mut()
            .insert("content-type", HeaderValue::from_static("application/json"));
        return response;
    };

    if let (Some(snapshots), Some(sent)) = (state.snapshots.as_mut(), sent) {
        snapshots.observe(index, sent, normalize);
    }
    let interaction = &mut state.interactions[index];
    interaction.consumed = true;
    interaction.reply.response()
}

fn refuse_withheld(state: &mut ReplayState, index: usize) -> Option<Response> {
    let interaction = state.interactions.get_mut(index)?;
    let (side, body) = [
        ("request", &interaction.when.withheld),
        ("reply", &interaction.reply.withheld),
    ]
    .into_iter()
    .find_map(|(side, body)| Some((side, body.as_ref()?)))?;
    let message = format!(
        "interaction {index} ({} {}) was recorded without its {side} body, a {body}, so replay \
         cannot serve it; record it again with a body the recorder can read and scrub",
        interaction.when.method, interaction.when.path
    );
    interaction.consumed = true;
    state.misses.push(ReplayMiss {
        diagnostic: message.clone(),
    });
    let mut response = Response::new(Body::from(message));
    *response.status_mut() = StatusCode::BAD_GATEWAY;
    response
        .headers_mut()
        .insert("content-type", HeaderValue::from_static("text/plain"));
    Some(response)
}

/// The unplayed interaction a refused request was most likely meant for:
/// the next one in order, or for unordered replay the first unplayed one on
/// the request's method and path.
fn miss_candidate_index(
    policy: CassettePolicy,
    interactions: &[ReplayInteraction],
    request: &IncomingRequest,
) -> Option<usize> {
    let mut unplayed = interactions
        .iter()
        .enumerate()
        .filter(|(_, interaction)| !interaction.consumed);
    match policy.replay_matching {
        ReplayMatching::Ordered => unplayed.next().map(|(index, _)| index),
        ReplayMatching::Unordered => unplayed
            .find(|(_, interaction)| {
                request
                    .method
                    .as_str()
                    .eq_ignore_ascii_case(&interaction.when.method)
                    && paths_match(request, &interaction.when.path)
            })
            .map(|(index, _)| index),
    }
}

/// A recorded request's body as request snapshots compare it.
fn recorded_body_view(interaction: &ReplayInteraction) -> Value {
    let content_type = interaction
        .when
        .header
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case("content-type"))
        .map(|header| header.value.as_str());
    snapshot::body_view(
        content_type,
        interaction.request_body.as_deref().unwrap_or_default(),
    )
}

/// An incoming request's body as request snapshots compare it.
fn incoming_body_view(request: &IncomingRequest) -> Result<Value, crate::scrub::OpaqueBody> {
    let content_type = request
        .headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok());
    let body = request.context().clone().request_body(
        content_type,
        request
            .headers
            .get(axum::http::header::CONTENT_ENCODING)
            .and_then(|value| value.to_str().ok()),
        &request.body,
    )?;
    Ok(normalize_request_view(
        request,
        &snapshot::body_view(content_type, &body),
    ))
}

fn normalize_request_view(request: &IncomingRequest, view: &Value) -> Value {
    let mut view = view.clone();
    request.context().clone().scrub_json_value(None, &mut view);
    view
}

/// Under shape matching, the coarse shape key of every interaction's
/// recorded body and of the request's body.
#[derive(Clone, Copy)]
struct ShapeKeys<'a> {
    recorded: &'a [Value],
    sent: &'a Value,
}

/// The interaction replay serves `request` from. Ordered replay serves the
/// next unplayed interaction when it matches; unordered replay the first
/// unplayed one that matches, and under shape matching the one of those at
/// the least `distance` from the request (the first on a tie), so requests
/// that share a shape still find their own recordings.
fn matching_interaction_index(
    policy: CassettePolicy,
    interactions: &[ReplayInteraction],
    request: &IncomingRequest,
    shapes: Option<ShapeKeys<'_>>,
    distance: impl Fn(usize) -> usize,
) -> Option<usize> {
    let matches = |index: usize, interaction: &ReplayInteraction| {
        interaction.link.is_none()
            && interaction.when.withheld.is_none()
            && interaction.reply.withheld.is_none()
            && match shapes {
                Some(keys) => {
                    shape_request_matches(policy, request, &interaction.when, keys, index)
                }
                None => request_matches(policy, request, interaction),
            }
    };
    unplayed_matching_index(policy, interactions, matches, |index| {
        if shapes.is_some() { distance(index) } else { 0 }
    })
}

fn unplayed_matching_index(
    policy: CassettePolicy,
    interactions: &[ReplayInteraction],
    matches: impl Fn(usize, &ReplayInteraction) -> bool,
    distance: impl Fn(usize) -> usize,
) -> Option<usize> {
    let mut unplayed = interactions
        .iter()
        .enumerate()
        .filter(|(_, interaction)| !interaction.consumed);
    match policy.replay_matching {
        ReplayMatching::Ordered => {
            let (index, interaction) = unplayed.next()?;
            matches(index, interaction).then_some(index)
        }
        ReplayMatching::Unordered => unplayed
            .filter(|(index, interaction)| matches(*index, interaction))
            .map(|(index, _)| index)
            .min_by_key(|index| distance(*index)),
    }
}

fn replay_miss_message(
    policy: CassettePolicy,
    request: &IncomingRequest,
    interactions: &[ReplayInteraction],
    shapes: Option<ShapeKeys<'_>>,
    snapshot_diff: Option<&str>,
) -> String {
    let mut scrubber = request.context().clone();
    let actual_query = request.uri.query().map(|query| scrubber.scrub_text(query));
    let actual_query_params = scrub_query_pairs_for_diagnostics(&mut scrubber, request.uri.query());
    let actual_body_preview = body_preview_bytes_for_diagnostics(&mut scrubber, &request.body);
    let candidates = interactions
        .iter()
        .enumerate()
        .map(|(index, interaction)| {
            let method_matches = request
                .method
                .as_str()
                .eq_ignore_ascii_case(&interaction.when.method);
            let path_matches = paths_match(request, &interaction.when.path);
            let query_matches = query_matches(policy, request, &interaction.when.query_param);
            let headers_match = headers_match(request, &interaction.when.header);
            let required_headers_match = required_headers_present(policy, &request.headers);
            let body_matches = body_matches(
                request.context(),
                &request.headers,
                &interaction.when.header,
                &request.body,
                interaction.request_body.as_deref(),
                interaction.when.body_encoding,
            );
            let shape_matches = shapes
                .map(|keys| body_shape_matches(request, &interaction.when, keys, index));

            json!({
                "index": index,
                "consumed": interaction.consumed,
                "method_matches": method_matches,
                "path_matches": path_matches,
                "query_matches": query_matches,
                "expected_query_params": scrub_name_values_for_diagnostics(&mut scrubber, interaction.when.query_param.clone()),
                "headers_match": headers_match,
                "required_headers_match": required_headers_match,
                "body_matches": body_matches,
                "shape_matches": shape_matches,
                "expected_method": interaction.when.method,
                "expected_path": scrubber.scrub_text(&interaction.when.path),
                "expected_body_preview": interaction.when.body.as_deref().map(|body| body_preview_for_diagnostics(&mut scrubber, body)),
            })
        })
        .collect::<Vec<_>>();

    let mut message = json!({
        "message": "Request did not match any route or mock",
        "actual_method": request.method.as_str(),
        "actual_path": scrubber.scrub_text(request.uri.path()),
        "actual_query": actual_query,
        "actual_query_params": actual_query_params,
        "required_headers": policy.required_request_headers,
        "missing_required_headers": missing_required_headers(policy, &request.headers),
        "actual_body_preview": actual_body_preview,
        "candidates": candidates,
    });
    if let (Some(difference), Value::Object(fields)) = (snapshot_diff, &mut message) {
        fields.insert("snapshot_diff".to_owned(), Value::from(difference));
    }
    message.to_string()
}

struct IncomingRequest {
    method: Method,
    uri: axum::http::Uri,
    headers: axum::http::HeaderMap,
    body: Bytes,
    context: std::sync::OnceLock<Scrubber>,
}

impl IncomingRequest {
    fn context(&self) -> &Scrubber {
        self.context
            .get_or_init(|| Scrubber::for_request(&self.uri.to_string(), &self.headers))
    }
}

fn paths_match(request: &IncomingRequest, expected: &str) -> bool {
    let mut scrubber = request.context().clone();
    scrubber.scrub_text(request.uri.path()) == scrubber.scrub_text(expected)
}

/// Whether everything but the body matches: method, path, query, the
/// recorded headers and the policy's required headers.
fn request_line_matches(
    policy: CassettePolicy,
    request: &IncomingRequest,
    expected: &CassetteRequest,
) -> bool {
    request
        .method
        .as_str()
        .eq_ignore_ascii_case(&expected.method)
        && paths_match(request, &expected.path)
        && query_matches(policy, request, &expected.query_param)
        && headers_match(request, &expected.header)
        && required_headers_present(policy, &request.headers)
}

/// [`request_line_matches`] with the body compared by its coarse shape key
/// against interaction `index`.
fn shape_request_matches(
    policy: CassettePolicy,
    request: &IncomingRequest,
    expected: &CassetteRequest,
    keys: ShapeKeys<'_>,
    index: usize,
) -> bool {
    request_line_matches(policy, request, expected)
        && body_shape_matches(request, expected, keys, index)
}

/// Whether the request body has interaction `index`'s coarse shape. A
/// recording without a body accepts an empty body or, as exact matching
/// does, any multipart body.
fn body_shape_matches(
    request: &IncomingRequest,
    expected: &CassetteRequest,
    keys: ShapeKeys<'_>,
    index: usize,
) -> bool {
    if expected.body.is_none() {
        return request.body.is_empty() || is_multipart_request(&request.headers, &expected.header);
    }
    keys.recorded.get(index) == Some(keys.sent)
}

fn request_matches(
    policy: CassettePolicy,
    request: &IncomingRequest,
    expected: &ReplayInteraction,
) -> bool {
    request_line_matches(policy, request, &expected.when)
        && body_matches(
            request.context(),
            &request.headers,
            &expected.when.header,
            &request.body,
            expected.request_body.as_deref(),
            expected.when.body_encoding,
        )
}

fn recorded_request<N, V>(
    method: &str,
    uri: &str,
    headers: impl IntoIterator<Item = (N, V)>,
    body: &[u8],
) -> CassetteRequest
where
    N: AsRef<str>,
    V: AsRef<str>,
{
    let parsed = parse_recorded_uri(uri);
    let recorded_body = recorded_body(body);
    CassetteRequest {
        path: parsed.path().to_string(),
        method: method.to_ascii_uppercase(),
        query_param: parsed
            .query_pairs()
            .into_owned()
            .map(|(name, value)| NameValue { name, value })
            .collect(),
        header: recorded_request_headers(headers),
        body: recorded_body.body,
        body_encoding: recorded_body.encoding,
        withheld: None,
    }
}

fn recorded_response<N, V>(
    status: u16,
    headers: impl IntoIterator<Item = (N, V)>,
    body: &[u8],
) -> CassetteResponse
where
    N: AsRef<str>,
    V: AsRef<str>,
{
    let recorded_body = recorded_body(body);
    CassetteResponse {
        status,
        header: headers
            .into_iter()
            .map(|(name, value)| NameValue {
                name: name.as_ref().to_ascii_lowercase(),
                value: value.as_ref().to_string(),
            })
            .collect(),
        body: recorded_body.body,
        body_encoding: recorded_body.encoding,
        withheld: None,
        link: None,
    }
}

fn parse_recorded_uri(uri: &str) -> url::Url {
    url::Url::parse(uri).unwrap_or_else(|_| {
        url::Url::parse(&format!("http://cassette.invalid{uri}"))
            .unwrap_or_else(|error| panic!("recorded URI {uri:?} should parse: {error}"))
    })
}

fn recorded_request_headers<N, V>(headers: impl IntoIterator<Item = (N, V)>) -> Vec<NameValue>
where
    N: AsRef<str>,
    V: AsRef<str>,
{
    headers
        .into_iter()
        .filter_map(|(name, value)| {
            let name = name.as_ref();
            contains_case_insensitive(RECORDED_REQUEST_HEADERS, name).then(|| NameValue {
                name: name.to_ascii_lowercase(),
                value: value.as_ref().to_string(),
            })
        })
        .collect()
}

struct RecordedBody {
    body: Option<String>,
    encoding: BodyEncoding,
}

fn recorded_body(body: &[u8]) -> RecordedBody {
    if body.is_empty() {
        return RecordedBody {
            body: None,
            encoding: BodyEncoding::Utf8,
        };
    }

    match std::str::from_utf8(body) {
        Ok(body) => RecordedBody {
            body: Some(body.to_string()),
            encoding: BodyEncoding::Utf8,
        },
        Err(_) => RecordedBody {
            body: Some(BASE64_STANDARD.encode(body)),
            encoding: BodyEncoding::Base64,
        },
    }
}

fn query_matches(
    policy: CassettePolicy,
    request: &IncomingRequest,
    expected: &[NameValue],
) -> bool {
    let mut scrubber = request.context().clone();
    let mut actual: Vec<_> = parsed_query_pairs(request.uri.query())
        .into_iter()
        .map(|(name, value)| NameValue { name, value })
        .collect();
    let mut expected = expected.to_vec();
    scrub_query_params(&mut scrubber, &mut actual);
    scrub_query_params(&mut scrubber, &mut expected);
    expected.retain(|pair| {
        !(policy.drops_recorded_key && pair.name == "key" && pair.value == REDACTED)
    });
    query_pair_counts(actual.into_iter().map(|pair| (pair.name, pair.value)))
        == query_pair_counts(expected.into_iter().map(|pair| (pair.name, pair.value)))
}

fn parsed_query_pairs(query: Option<&str>) -> Vec<(String, String)> {
    url::form_urlencoded::parse(query.unwrap_or_default().as_bytes())
        .into_owned()
        .collect()
}

fn query_pair_counts(
    pairs: impl IntoIterator<Item = (String, String)>,
) -> BTreeMap<(String, String), usize> {
    let mut counts = BTreeMap::new();
    for pair in pairs {
        *counts.entry(pair).or_insert(0) += 1;
    }
    counts
}

fn headers_match(request: &IncomingRequest, expected: &[NameValue]) -> bool {
    let mut scrubber = request.context().clone();
    expected.iter().all(|expected| {
        let Ok(name) = HeaderName::from_bytes(expected.name.as_bytes()) else {
            return false;
        };

        request
            .headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| {
                if expected.name.eq_ignore_ascii_case("content-type")
                    && crate::scrub::is_multipart(&expected.value)
                {
                    crate::scrub::is_multipart(value)
                } else {
                    scrubber.scrub_header_value(&expected.name, value)
                        == scrubber.scrub_header_value(&expected.name, &expected.value)
                }
            })
    })
}

fn required_headers_present(policy: CassettePolicy, actual: &axum::http::HeaderMap) -> bool {
    missing_required_headers(policy, actual).is_empty()
}

fn missing_required_headers(
    policy: CassettePolicy,
    actual: &axum::http::HeaderMap,
) -> Vec<&'static str> {
    policy
        .required_request_headers
        .iter()
        .copied()
        .filter(|required| !has_nonempty_header(actual, required))
        .collect()
}

fn has_nonempty_header(actual: &axum::http::HeaderMap, name: &str) -> bool {
    let Ok(name) = HeaderName::from_bytes(name.as_bytes()) else {
        return false;
    };

    actual
        .get(name)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| !value.trim().is_empty())
}

fn body_matches(
    context: &Scrubber,
    actual_headers: &axum::http::HeaderMap,
    expected_headers: &[NameValue],
    actual: &[u8],
    expected: Option<&[u8]>,
    expected_encoding: BodyEncoding,
) -> bool {
    let Ok(actual) = context.clone().request_body(
        actual_headers
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        actual_headers
            .get(axum::http::header::CONTENT_ENCODING)
            .and_then(|value| value.to_str().ok()),
        actual,
    ) else {
        return false;
    };
    let actual = actual.as_ref();
    let Some(expected_bytes) = expected else {
        // Older fixtures may omit binary multipart bytes, so those bodies
        // cannot be compared; every other absent body must be empty.
        return actual.is_empty() || is_multipart_request(actual_headers, expected_headers);
    };
    let expected_header = |name: &str| {
        expected_headers
            .iter()
            .find(|header| header.name.eq_ignore_ascii_case(name))
            .map(|header| header.value.as_str())
    };
    let Ok(expected) = context.clone().request_body(
        expected_header("content-type"),
        expected_header("content-encoding"),
        expected_bytes,
    ) else {
        return false;
    };
    let expected = expected.as_ref();
    let multipart = is_multipart_request(actual_headers, expected_headers);
    if expected_encoding == BodyEncoding::Base64 && !multipart {
        return actual == expected;
    }
    if multipart {
        return multipart_bodies_match(actual_headers, expected_headers, actual, expected);
    }
    let (Ok(actual), Ok(expected)) = (std::str::from_utf8(actual), std::str::from_utf8(expected))
    else {
        return false;
    };

    if let (Some(actual_json), Some(expected_json)) =
        (canonical_json(actual), canonical_json(expected))
    {
        return actual_json == expected_json;
    }

    actual == expected
}

fn decode_body(body: &str, encoding: BodyEncoding) -> Result<Vec<u8>, base64::DecodeError> {
    match encoding {
        BodyEncoding::Utf8 => Ok(body.as_bytes().to_vec()),
        BodyEncoding::Base64 => BASE64_STANDARD.decode(body),
    }
}

fn is_multipart_request(
    actual_headers: &axum::http::HeaderMap,
    expected_headers: &[NameValue],
) -> bool {
    expected_headers.iter().any(|header| {
        header.name.eq_ignore_ascii_case("content-type")
            && crate::scrub::is_multipart(&header.value)
    }) || actual_headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(crate::scrub::is_multipart)
}

fn multipart_bodies_match(
    actual_headers: &axum::http::HeaderMap,
    expected_headers: &[NameValue],
    actual: &[u8],
    expected: &[u8],
) -> bool {
    let Some(actual_boundary) = actual_headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(multipart_boundary)
    else {
        return false;
    };
    let Some(expected_boundary) = expected_headers
        .iter()
        .find(|header| header.name.eq_ignore_ascii_case("content-type"))
        .and_then(|header| multipart_boundary(&header.value))
    else {
        return false;
    };

    match (
        parse_multipart_parts(actual, &actual_boundary),
        parse_multipart_parts(expected, &expected_boundary),
    ) {
        (Some(actual_parts), Some(expected_parts)) => actual_parts == expected_parts,
        _ => false,
    }
}

fn body_preview(body: &str) -> String {
    const LIMIT: usize = 512;
    let mut preview = body.chars().take(LIMIT).collect::<String>();
    if body.chars().count() > LIMIT {
        preview.push_str("...");
    }
    preview
}

fn body_preview_for_diagnostics(scrubber: &mut Scrubber, body: &str) -> String {
    body_preview(&scrubber.scrub_body(body))
}

fn body_preview_bytes_for_diagnostics(scrubber: &mut Scrubber, body: &[u8]) -> String {
    match std::str::from_utf8(body) {
        Ok(body) => body_preview_for_diagnostics(scrubber, body),
        Err(_) => format!("<{} bytes of non-UTF-8 body>", body.len()),
    }
}

fn scrub_query_pairs_for_diagnostics(
    scrubber: &mut Scrubber,
    query: Option<&str>,
) -> Vec<NameValue> {
    let pairs = parsed_query_pairs(query)
        .into_iter()
        .map(|(name, value)| NameValue { name, value });
    scrub_name_values_for_diagnostics(scrubber, pairs.collect())
}

fn scrub_name_values_for_diagnostics(
    scrubber: &mut Scrubber,
    mut values: Vec<NameValue>,
) -> Vec<NameValue> {
    scrub_query_params(scrubber, &mut values);
    values
}

fn is_sse_response(headers: &[NameValue]) -> bool {
    headers.iter().any(|header| {
        header.name.eq_ignore_ascii_case("content-type") && crate::scrub::is_sse(&header.value)
    })
}

fn sse_body_chunks(body: &str) -> Vec<Bytes> {
    const CHUNK_SIZES: [usize; 7] = [1, 5, 2, 13, 3, 8, 21];

    let mut chunks = Vec::new();
    let mut start = 0;
    let mut size_index = 0;

    while start < body.len() {
        let target_len = CHUNK_SIZES[size_index % CHUNK_SIZES.len()];
        size_index += 1;
        let end = body.ceil_char_boundary(start + target_len);
        chunks.push(Bytes::copy_from_slice(&body.as_bytes()[start..end]));
        start = end;
    }

    chunks
}

fn is_hop_by_hop_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "content-length"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

struct UpstreamBase {
    origin: String,
    path: String,
}

impl UpstreamBase {
    fn parse(real_base_url: &str, cassette_path: &Path) -> Result<Self, CassetteError> {
        let url =
            url::Url::parse(real_base_url).map_err(|source| CassetteError::InvalidBaseUrl {
                path: cassette_path.to_path_buf(),
                url: real_base_url.to_owned(),
                source,
            })?;
        let origin = url.origin().ascii_serialization();
        let path = url.path().trim_end_matches('/');
        let path = if path.is_empty() || path == "/" {
            String::new()
        } else {
            path.to_string()
        };

        Ok(Self { origin, path })
    }
}

/// Resolve a provider/scenario fixture beneath the caller-supplied root.
pub fn cassette_path(cassette_root: &Path, provider: &str, scenario: &str) -> PathBuf {
    let mut path = cassette_root.to_path_buf();
    path.push(provider);
    for segment in scenario.split('/') {
        path.push(sanitize_path_segment(segment));
    }
    path.set_extension("yaml");
    path
}

/// Parse one scenario's interactions in wire order, panicking with the fixture
/// path if reading or deserialization fails.
fn cassette_interactions(
    cassette_root: &Path,
    provider: &str,
    scenario: &str,
) -> Vec<CassetteInteraction> {
    let path = cassette_path(cassette_root, provider, scenario);
    let contents = fs::read_to_string(&path).unwrap_or_else(|error| {
        panic!(
            "provider cassette {} should be readable: {error}",
            path.display()
        )
    });

    parse_cassette_interactions(&path, &contents)
}

/// Lowercase one recorded header list, keeping duplicates and wire order.
fn lowercased_header_pairs(headers: Vec<NameValue>) -> Vec<(String, String)> {
    headers
        .into_iter()
        .map(|header| (header.name.to_ascii_lowercase(), header.value))
        .collect()
}

/// Return recorded request and response body strings in wire order, using empty
/// strings for absent bodies. Base64 bodies remain encoded.
/// Panics if the fixture cannot be read or parsed.
pub fn recorded_interaction_bodies(
    cassette_root: &Path,
    provider: &str,
    scenario: &str,
) -> Vec<(String, String)> {
    cassette_interactions(cassette_root, provider, scenario)
        .into_iter()
        .map(|interaction| {
            (
                interaction.when.body.unwrap_or_default(),
                interaction.then.body.unwrap_or_default(),
            )
        })
        .collect()
}

/// Return recorded request and response bodies parsed as JSON in wire order.
/// Panics if the fixture or a body cannot be parsed.
pub fn recorded_json_turns(
    cassette_root: &Path,
    provider: &str,
    scenario: &str,
) -> Vec<(Value, Value)> {
    recorded_interaction_bodies(cassette_root, provider, scenario)
        .into_iter()
        .map(|(request, response)| {
            (
                json_body(&request, provider, scenario, "request"),
                json_body(&response, provider, scenario, "response"),
            )
        })
        .collect()
}

/// The first recorded request and response bodies, as
/// [`recorded_interaction_bodies`] reads them.
fn first_bodies(cassette_root: &Path, provider: &str, scenario: &str) -> (String, String) {
    recorded_interaction_bodies(cassette_root, provider, scenario)
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("cassette {provider}/{scenario} should contain an interaction"))
}

/// `body`, the recorded `what` of `provider/scenario`, as JSON.
fn json_body(body: &str, provider: &str, scenario: &str, what: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|error| {
        panic!("cassette {provider}/{scenario} {what} should be JSON: {error}")
    })
}

/// Return a single recorded request and response as JSON.
/// Panics if the fixture is unreadable, has invalid JSON, or has other than one turn.
pub fn recorded_json_turn(cassette_root: &Path, provider: &str, scenario: &str) -> (Value, Value) {
    let mut turns = recorded_json_turns(cassette_root, provider, scenario);
    assert_eq!(
        turns.len(),
        1,
        "cassette {provider}/{scenario} should hold a single completion turn"
    );
    turns.remove(0)
}

/// Return the first recorded request body as JSON.
/// Panics for an unreadable, malformed, or empty fixture or invalid JSON body.
pub fn recorded_json_request(cassette_root: &Path, provider: &str, scenario: &str) -> Value {
    let (request, _) = first_bodies(cassette_root, provider, scenario);
    json_body(&request, provider, scenario, "request")
}

/// Return the first recorded response body as JSON.
/// Panics for an unreadable, malformed, or empty fixture or invalid JSON body.
pub fn recorded_json_response(cassette_root: &Path, provider: &str, scenario: &str) -> Value {
    let (_, response) = first_bodies(cassette_root, provider, scenario);
    json_body(&response, provider, scenario, "response")
}

/// Return recorded request headers in wire order with lowercased names,
/// preserving duplicates. Panics if the fixture cannot be read or parsed.
pub fn recorded_request_header_pairs(
    cassette_root: &Path,
    provider: &str,
    scenario: &str,
) -> Vec<Vec<(String, String)>> {
    cassette_interactions(cassette_root, provider, scenario)
        .into_iter()
        .map(|interaction| lowercased_header_pairs(interaction.when.header))
        .collect()
}

/// Return recorded response headers in wire order with lowercased names,
/// preserving duplicates. Panics if the fixture cannot be read or parsed.
pub fn recorded_response_header_pairs(
    cassette_root: &Path,
    provider: &str,
    scenario: &str,
) -> Vec<Vec<(String, String)>> {
    cassette_interactions(cassette_root, provider, scenario)
        .into_iter()
        .map(|interaction| lowercased_header_pairs(interaction.then.header))
        .collect()
}

/// Return each recorded request's query parameters in wire order.
/// Panics if the fixture cannot be read or parsed.
pub fn recorded_request_query_pairs(
    cassette_root: &Path,
    provider: &str,
    scenario: &str,
) -> Vec<Vec<(String, String)>> {
    cassette_interactions(cassette_root, provider, scenario)
        .into_iter()
        .map(|interaction| {
            interaction
                .when
                .query_param
                .into_iter()
                .map(|pair| (pair.name, pair.value))
                .collect()
        })
        .collect()
}

/// Return recorded request paths in wire order.
/// Panics if the fixture cannot be read or parsed.
pub fn recorded_request_paths(cassette_root: &Path, provider: &str, scenario: &str) -> Vec<String> {
    cassette_interactions(cassette_root, provider, scenario)
        .into_iter()
        .map(|interaction| interaction.when.path)
        .collect()
}

/// Return recorded `(status, body)` pairs in wire order, using an empty string
/// for absent bodies. Panics if the fixture cannot be read or parsed.
pub fn recorded_statuses_and_bodies(
    cassette_root: &Path,
    provider: &str,
    scenario: &str,
) -> Vec<(u16, String)> {
    cassette_interactions(cassette_root, provider, scenario)
        .into_iter()
        .map(|interaction| {
            (
                interaction.then.status,
                interaction.then.body.unwrap_or_default(),
            )
        })
        .collect()
}

/// Return JSON `data:` frames from the first recorded response, excluding `[DONE]`.
/// Panics for an unreadable, malformed, or empty fixture or invalid JSON frame.
pub fn recorded_sse_json_frames(
    cassette_root: &Path,
    provider: &str,
    scenario: &str,
) -> Vec<Value> {
    let (_, response) = first_bodies(cassette_root, provider, scenario);
    let frames = http_client::framing::Framing::Sse.split(response.as_bytes());
    let payloads = frames.iter().map(|frame| frame.as_str());
    payloads
        .filter(|payload| payload != "[DONE]")
        .map(|payload| json_body(&payload, provider, scenario, "SSE frame"))
        .collect()
}

fn sanitize_path_segment(segment: &str) -> String {
    segment
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Return YAML in recorded form: credentials, AWS account numbers and
/// home-directory paths scrubbed, everything the provider sent kept verbatim.
/// Placeholders an older fixture already holds are left in place, so the
/// function is the identity on every committed cassette.
/// Panics if the cassette cannot be parsed.
pub fn scrub_cassette_contents(yaml: &str) -> String {
    let mut interactions = parse_cassette_interactions(Path::new("<cassette>"), yaml);
    let mut scrubber = Scrubber::default();

    scrubber.scrub_interactions(&mut interactions);

    serialize_cassette_interactions(&interactions)
}

/// Return diagnostics for unsanitized or unsafe material in a YAML cassette.
/// Panics if the cassette cannot be parsed.
pub fn cassette_safety_failures(cassette_path: &Path, contents: &str) -> Vec<String> {
    let mut failures = Vec::new();
    let parsed = parse_cassette_interactions(cassette_path, contents);
    let mut scrubbed = parsed.clone();
    Scrubber::default().scrub_interactions(&mut scrubbed);

    if serialize_cassette_interactions(&scrubbed) != contents {
        failures.push(format!(
            "{} is not in scrubbed cassette form",
            cassette_path.display()
        ));
    }

    // The text the reader yields, in which a YAML escape of the file is the character it names.
    // It is the file's own text for a fixture this crate wrote, and is then judged once.
    let read = serialize_cassette_interactions(&parsed);
    let read = Some(read.as_str()).filter(|read| *read != contents);
    let read = read.unwrap_or_default();
    let lower = format!("{contents}\n{read}").to_ascii_lowercase();
    let links = (parsed.iter().enumerate())
        .filter_map(|(index, interaction)| Some((index, interaction.then.link.as_ref()?)));
    let linked = links.clone().next().is_some();
    if linked && (lower.contains("sec-websocket-key") || lower.contains("sec-websocket-accept")) {
        failures.push(format!(
            "{} holds a link and a websocket handshake header",
            cassette_path.display()
        ));
    }
    for (index, link) in links {
        if let Err(why) = link.check() {
            failures.push(format!(
                "{} interaction {index} holds a link that cannot be replayed: {why}",
                cassette_path.display()
            ));
        }
    }
    if linked && contents.len() > link::MAX_LINK_FIXTURE {
        failures.push(format!(
            "{} holds a link and is {} bytes, over {}",
            cassette_path.display(),
            contents.len(),
            link::MAX_LINK_FIXTURE
        ));
    }

    let decoded = decoded_base64_body_texts(&parsed);
    let with_decoded = format!("{contents}\n{read}\n{}", decoded.join("\n"));
    failures.extend(artifact_safety_failures(cassette_path, &with_decoded));
    failures
}

/// The cassette engine's secret/provider-token checks for JSON sidecars and
/// failure reports. Unlike the cassette validator this does not parse YAML.
pub fn artifact_safety_failures(cassette_path: &Path, contents: &str) -> Vec<String> {
    let mut failures = Vec::new();

    let lower = contents.to_ascii_lowercase();
    let found = (FORBIDDEN_CASSETTE_PATTERNS.iter()).filter(|pattern| lower.contains(**pattern));
    // Every decoder leaves a character this splits at where it is, and no pattern holds one,
    // so only the parts with a `\` or a `%` are decoded: the rest is read once, folded.
    let coded = |c: char| c.is_ascii_alphanumeric() || r"\%+-_=: ".contains(c);
    let parts = contents.split(|c| !coded(c));
    let parts: BTreeSet<&str> = parts.filter(|part| part.contains(['\\', '%'])).collect();
    let (mut views, whole) = plain_views(&Vec::from_iter(parts).join("\n"));
    views.push(lower.replace('+', " "));
    #[cfg(test)]
    READ.set(READ.get() + views.iter().map(String::len).sum::<usize>());
    if !whole {
        failures.push(format!("{} is encoded too deep", cassette_path.display()));
    }
    let described = (SESSION_DESCRIPTION_PATTERNS.iter())
        .filter(|pattern| views.iter().any(|view| view.contains(**pattern)));
    for pattern in found.chain(described) {
        failures.push(format!("{} contains {pattern:?}", cassette_path.display()));
    }

    // Distinct key-shaped tokens of each kind, named, never echoed.
    let mut keys: Vec<(redact::Kind, BTreeSet<&str>)> = Vec::new();
    for secret in redact::find(contents) {
        let token = contents.get(secret.range).unwrap_or_default();
        match keys.iter_mut().find(|(kind, _)| *kind == secret.kind) {
            Some((_, tokens)) => {
                tokens.insert(token);
            }
            None => keys.push((secret.kind, BTreeSet::from([token]))),
        }
    }
    for (kind, tokens) in keys {
        failures.push(format!(
            "{} contains {} {kind}-shaped token(s)",
            cassette_path.display(),
            tokens.len()
        ));
    }

    failures
}

// The bytes of the texts the session-description patterns were matched in.
#[cfg(test)]
thread_local!(static READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

/// Every text the session-description patterns read: `text` with a form's
/// `+` decoded, and what undoing the JSON escapes, decoding the percent form
/// of every ASCII byte or folding ASCII case makes of any text here, so each
/// order of those, and whether that is all of them: past 16 rounds or 64
/// texts no more is read or kept.
fn plain_views(text: &str) -> (Vec<String>, bool) {
    let (mut views, mut read) = (vec![text.replace('+', " ")], 0);
    for _ in 0..=16 {
        let found = views.len();
        for at in read..found {
            let view = views.get(at).map(String::as_str).unwrap_or_default();
            let mut parts = view.split('%');
            let mut coded = parts.next().unwrap_or_default().to_owned();
            for part in parts {
                let byte = part.get(..2).map(|hex| u8::from_str_radix(hex, 16));
                let byte = byte.and_then(|byte| byte.ok().filter(u8::is_ascii));
                let decoded = byte.map(char::from).zip(part.get(2..));
                let (decoded, rest) = decoded.unwrap_or(('%', part));
                coded.push_str(&format!("{decoded}{rest}"));
            }
            for next in [
                crate::scrub::unescaped(view),
                coded,
                view.to_ascii_lowercase(),
            ] {
                let next = next.replace('+', " ");
                if !views.contains(&next) {
                    if views.len() == 64 {
                        return (views, false);
                    }
                    views.push(next);
                }
            }
        }
        if views.len() == found {
            return (views, true);
        }
        read = found;
    }
    (views, false)
}

/// Scrub live diagnostics with the same credential rules as provider
/// traffic. This is separate evidence, never a canonical effect log.
pub fn scrub_artifact(value: &Value) -> Value {
    let mut value = value.clone();
    Scrubber::default().scrub_json_value(None, &mut value);
    value
}

/// One reply in a cassette that [`reply_account_failure`] classifies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CassetteAccountFailure {
    /// The interaction's position, from 0.
    pub index: usize,
    /// The request method and path.
    pub request: String,
    /// The reply's status.
    pub status: u16,
    /// What kind of account failure it is.
    pub failure: AccountFailure,
}

/// Every reply in the cassette `contents` that is an account failure, by
/// [`reply_account_failure`].
/// Panics if the cassette cannot be parsed.
pub fn cassette_account_failures(contents: &str) -> Vec<CassetteAccountFailure> {
    parse_cassette_interactions(Path::new("<cassette>"), contents)
        .iter()
        .enumerate()
        .filter_map(|(index, interaction)| {
            let body = interaction.then.body.as_deref().unwrap_or_default();
            let body = decode_body(body, interaction.then.body_encoding)
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .unwrap_or_default();
            reply_account_failure(interaction.then.status, &body).map(|failure| {
                CassetteAccountFailure {
                    index,
                    request: format!("{} {}", interaction.when.method, interaction.when.path),
                    status: interaction.then.status,
                    failure,
                }
            })
        })
        .collect()
}

/// Providers whose Responses API stores a response unless the request sends
/// `store: false`.
pub(crate) const STORING_RESPONSES_PROVIDERS: &[&str] = &["openai", "xai"];

/// The stored responses a cassette for `provider` creates and never deletes:
/// each successful Responses request without `store: false` whose response
/// id no successful `DELETE` in the same cassette removes. Only `openai` and
/// `xai` store. Panics if the cassette cannot be parsed.
pub fn cassette_stored_state(provider: &str, contents: &str) -> Vec<String> {
    if !STORING_RESPONSES_PROVIDERS.contains(&provider) {
        return Vec::new();
    }
    let interactions = parse_cassette_interactions(Path::new("<cassette>"), contents);
    let body_bytes = |body: Option<&str>, encoding: BodyEncoding| {
        decode_body(body.unwrap_or_default(), encoding).unwrap_or_default()
    };
    // Only a DELETE the provider accepted (2xx) removed the response.
    let deleted: Vec<&str> = interactions
        .iter()
        .filter(|interaction| {
            interaction.when.method.eq_ignore_ascii_case("DELETE")
                && (200..300).contains(&interaction.then.status)
        })
        .map(|interaction| interaction.when.path.as_str())
        .collect();
    let mut stored = Vec::new();
    for interaction in &interactions {
        if !(200..300).contains(&interaction.then.status) {
            continue;
        }
        let created = ledger::created_resources(
            provider,
            "",
            &interaction.when.method,
            &interaction.when.path,
            &body_bytes(
                interaction.when.body.as_deref(),
                interaction.when.body_encoding,
            ),
            &body_bytes(
                interaction.then.body.as_deref(),
                interaction.then.body_encoding,
            ),
        );
        for resource in created {
            let removed = deleted.iter().any(|path| {
                path.trim_end_matches('/')
                    .ends_with(&format!("/{}", resource.id))
            });
            if resource.kind == ledger::ResourceKind::Response
                && !removed
                && !stored.contains(&resource.id)
            {
                stored.push(resource.id);
            }
        }
    }
    stored
}

const LEARNED: &str = "a secret the session learned is in what it would write";

/// Said for [`LEARNED`] when a learned secret is in that sentence. It is
/// shorter than any value the scrubber learns.
const WITHHELD: &str = "??";

/// Why a finished recording must not become a fixture: each reply that is an
/// account failure the session did not declare, and each response it stored
/// without deleting.
/// A session that dialled a link (`linked`) names no request line and no id.
fn recording_refusals(provider: &str, yaml: &str, expected: u8, linked: bool) -> Vec<String> {
    let mut refusals: Vec<String> = cassette_account_failures(yaml)
        .into_iter()
        .filter(|found| expected & found.failure.bit() == 0)
        .map(|found| {
            let request = if linked { "a request" } else { &found.request };
            format!(
                "interaction {} ({request}) is an undeclared {:?} failure (status {})",
                found.index, found.failure, found.status
            )
        })
        .collect();
    let stored = cassette_stored_state(provider, yaml);
    if !stored.is_empty() {
        let which = match linked {
            true => stored.len().to_string(),
            false => stored.join(", "),
        };
        refusals.push(format!(
            "it stored responses it never deleted ({which}); send `store: false`, or delete \
             them in the same session"
        ));
    }
    refusals
}

/// Where failed and refused recordings go: `RIG_CASSETTE_ATTEMPT_DIR` (a
/// relative path is taken from the current directory), else
/// `cassette-attempts` in the Cargo target directory the running binary was
/// built in, which is where `cargo xtask cassette` looks (a `--target
/// <triple>` build uses `<target>/<triple>` instead). Failing that, an
/// absolute `CARGO_TARGET_DIR`, else the system temporary directory. Never
/// inside the fixture tree.
pub fn attempt_root() -> PathBuf {
    if let Some(dir) = std::env::var_os(ATTEMPT_DIR_ENV) {
        let dir = PathBuf::from(dir);
        return std::env::current_dir()
            .map(|current| current.join(&dir))
            .unwrap_or(dir);
    }
    let target = std::env::current_exe()
        .ok()
        .and_then(|exe| target_dir_of(&exe))
        .or_else(|| {
            std::env::var_os("CARGO_TARGET_DIR")
                .map(PathBuf::from)
                .filter(|dir| dir.is_absolute())
        })
        .unwrap_or_else(std::env::temp_dir);
    target.join("cassette-attempts")
}

/// The Cargo target directory a test or example binary was built in:
/// `<target>/<profile>/deps/<binary>` or `<target>/<profile>/examples/<binary>`.
pub(crate) fn target_dir_of(exe: &Path) -> Option<PathBuf> {
    let kind = exe.parent()?;
    let name = kind.file_name()?;
    (name == "deps" || name == "examples")
        .then(|| kind.parent()?.parent().map(Path::to_path_buf))
        .flatten()
}

/// Write `attempt`, which is [`DirectRecorder::attempt`]'s, to a fresh file
/// under `root`: `<provider>/<scenario>.<unix seconds>-<pid>-<n>.yaml`.
/// Returns the path, or `None` with nothing to keep or when the write failed.
async fn write_attempt(
    root: &Path,
    provider: &str,
    scenario: &str,
    attempt: Option<String>,
) -> Option<PathBuf> {
    let redacted = attempt?;
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = root.join(provider).join(format!(
        "{}.{seconds}-{}-{counter}.yaml",
        scenario
            .split('/')
            .map(sanitize_path_segment)
            .collect::<Vec<_>>()
            .join("/"),
        std::process::id()
    ));
    write_cassette_atomically(&path, redacted.as_bytes())
        .await
        .ok()
        .map(|()| path)
}

async fn write_scrubbed_cassette(cassette_path: &Path, yaml: &str) -> Result<(), CassetteError> {
    let redacted = scrub_cassette_contents(yaml);
    let failures = cassette_safety_failures(cassette_path, &redacted);
    if !failures.is_empty() {
        return Err(CassetteError::UnsafeRecording {
            path: cassette_path.to_path_buf(),
            failures,
        });
    }

    write_cassette_atomically(cassette_path, redacted.as_bytes())
        .await
        .map_err(|source| CassetteError::WriteFixture {
            path: cassette_path.to_path_buf(),
            source,
        })
}

fn decoded_base64_body_texts(interactions: &[CassetteInteraction]) -> Vec<String> {
    (interactions.iter())
        .flat_map(|interaction| {
            [
                (&interaction.when.body, interaction.when.body_encoding),
                (&interaction.then.body, interaction.then.body_encoding),
            ]
        })
        .filter(|(_, encoding)| *encoding == BodyEncoding::Base64)
        .filter_map(|(body, _)| decode_body(body.as_ref()?, BodyEncoding::Base64).ok())
        .map(|body| String::from_utf8_lossy(&body).into_owned())
        .collect()
}

fn serialize_cassette_interactions(interactions: &[CassetteInteraction]) -> String {
    let mut output = String::new();

    for (index, interaction) in interactions.iter().enumerate() {
        if index > 0 {
            output.push_str("---\n");
        }
        output.push_str(
            &serde_yaml::to_string(interaction)
                .expect("scrubbed cassette interaction should serialize"),
        );
    }

    output
}

async fn write_cassette_atomically(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    let temp_path = temporary_cassette_path(path);
    let result = async {
        let mut file = tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .await?;
        file.write_all(contents).await?;
        file.flush().await?;
        file.sync_all().await?;
        drop(file);
        tokio::fs::rename(&temp_path, path).await
    }
    .await;

    if result.is_err() {
        let _ = tokio::fs::remove_file(&temp_path).await;
    }

    result
}

fn temporary_cassette_path(path: &Path) -> PathBuf {
    let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("cassette.yaml");
    let temp_name = format!(".{file_name}.tmp-{}-{counter}", std::process::id());

    path.with_file_name(temp_name)
}

const FORBIDDEN_CASSETTE_PATTERNS: &[&str] = &[
    "authorization:",
    "bearer ",
    "x-api-key:",
    "x-goog-api-key:",
    "openai_api_key",
    "anthropic_api_key",
    "gemini_api_key",
    "venice_api_key",
    // Error bodies can echo inference keys, so scan outside credential fields too.
    "venice_inference_key_",
    "__cf_bm=",
    "proj_",
    "set-cookie",
    "cookie:",
    "chatgpt-account-id:",
    "openai-organization",
    "openai-project",
    "anthropic-organization-id",
    "aws4-hmac-sha256",
    "credential=",
    "signedheaders=",
    "x-amz-credential",
    "x-amz-signature",
    "x-amz-security-token",
];

/// What a session description holds of one connection: an ICE user fragment
/// and password, as its line or as a field of any spelling, a certificate's
/// fingerprint, a media key, a candidate of either side, and an address on
/// any other line, which its grammar writes after the network type and the
/// address family.
const SESSION_DESCRIPTION_PATTERNS: &[&str] = &[
    "ice-ufrag",
    "ice_ufrag",
    "iceufrag",
    "ice-pwd",
    "ice_pwd",
    "icepwd",
    "a=fingerprint:",
    "a=crypto:",
    "a=candidate:",
    "a=remote-candidates:",
    "in ip4 ",
    "in ip6 ",
];

const RECORDED_REQUEST_HEADERS: &[&str] = &[
    "accept",
    "content-type",
    "anthropic-version",
    "anthropic-beta",
    "openai-beta",
];

// AWS SDKs require the error-type header for exception classification and read
// request IDs from headers.
const RESPONSE_HEADER_ALLOWLIST: &[&str] = &[
    "content-type",
    // Replay must follow a redirect where the recording went.
    "location",
    // Replay must retain the provider's retry hint for adapter diagnostics.
    "retry-after",
    "x-amzn-errortype",
    "x-amzn-requestid",
    "request-id",
    "x-request-id",
    "mistral-correlation-id",
];

/// Whether the recorder normalizes `key`, at any depth and in any ASCII
/// case, in recorded JSON bodies (a timestamp that changes on every
/// recording). A recording pass therefore sees a live value the fixture does
/// not hold; compare such keys by JSON type there and exactly in replay.
pub fn is_volatile_json_key(key: &str) -> bool {
    VOLATILE_JSON_KEYS
        .iter()
        .any(|volatile| volatile.eq_ignore_ascii_case(key))
}

/// Every key [`is_volatile_json_key`] accepts.
pub fn volatile_json_keys() -> &'static [&'static str] {
    VOLATILE_JSON_KEYS
}

/// The cassette's own steps of the shared [`Scrubber`].
impl Scrubber {
    fn scrub_interactions(&mut self, interactions: &mut [CassetteInteraction]) {
        let prepared: Vec<_> = interactions
            .iter()
            .map(|interaction| {
                let query = url::form_urlencoded::Serializer::new(String::new())
                    .extend_pairs(
                        interaction
                            .when
                            .query_param
                            .iter()
                            .map(|pair| (&pair.name, &pair.value)),
                    )
                    .finish();
                self.learn_request(
                    &format!("{}?{}", interaction.when.path, query),
                    interaction.when.header.iter().map(|header| {
                        (
                            header.name.as_str(),
                            crate::scrub::HeaderText::Utf8(header.value.as_str()),
                        )
                    }),
                );
                for header in &interaction.then.header {
                    self.learn_header(&header.name, &header.value);
                }
                let prepare =
                    |body: Option<&str>,
                     encoding,
                     headers: &[NameValue],
                     withheld: &Option<crate::scrub::OpaqueBody>| {
                        if let Some(summary) = withheld {
                            return Some(crate::scrub::PreparedBody::withheld(summary.clone()));
                        }
                        let bytes = decode_body(body?, encoding).ok()?;
                        let headers: Vec<_> = headers
                            .iter()
                            .map(|header| (header.name.as_str(), header.value.as_str()))
                            .collect();
                        Some(crate::scrub::PreparedBody::fixture(&bytes, &headers))
                    };
                let prepared = crate::scrub::PreparedExchange {
                    header_inspection: crate::scrub::HeaderInspection::Readable,
                    request_body: prepare(
                        interaction.when.body.as_deref(),
                        interaction.when.body_encoding,
                        &interaction.when.header,
                        &interaction.when.withheld,
                    ),
                    response_body: prepare(
                        interaction.then.body.as_deref(),
                        interaction.then.body_encoding,
                        &interaction.then.header,
                        &interaction.then.withheld,
                    ),
                };
                for body in prepared.request_body.iter().chain(&prepared.response_body) {
                    self.learn_fixture_body(body);
                }
                prepared
            })
            .collect();
        for (interaction, mut prepared) in interactions.iter_mut().zip(prepared) {
            self.finish_preparing(&mut prepared);
            let request_withheld = prepared.request_withheld().cloned();
            let response_withheld = prepared.response_withheld().cloned();
            for header in &mut interaction.then.header {
                header.value = prepared.scrub_response_header(self, &header.name, &header.value);
            }
            if let Some(summary) = request_withheld {
                interaction.when.body = None;
                interaction.when.body_encoding = BodyEncoding::Utf8;
                interaction.when.withheld = Some(summary);
            } else if let Some(body) = prepared.request_body {
                interaction.when.body =
                    Some(self.scrub_encoded_body(body, interaction.when.body_encoding));
            }
            if let Some(summary) = response_withheld {
                interaction.then.body = None;
                interaction.then.body_encoding = BodyEncoding::Utf8;
                interaction.then.withheld = Some(summary);
            } else if let Some(body) = prepared.response_body {
                interaction.then.body =
                    Some(self.scrub_encoded_body(body, interaction.then.body_encoding));
            }
            self.scrub_request(&mut interaction.when);
            self.scrub_response(&mut interaction.then);
            if let Some(link) = &mut interaction.then.link {
                link.scrub(self);
            }
        }
    }

    fn scrub_request(&mut self, request: &mut CassetteRequest) {
        request.path = self.scrub_text(&request.path);
        scrub_headers(self, &mut request.header, HeaderMode::Request);
        scrub_query_params(self, &mut request.query_param);
    }

    fn scrub_response(&mut self, response: &mut CassetteResponse) {
        scrub_headers(self, &mut response.header, HeaderMode::Response);

        // A retry hint is protocol data, not an arbitrary diagnostic string.
        // Canonicalize valid values and discard malformed/credential-bearing text.
        response.header.retain_mut(|header| {
            if !header.name.eq_ignore_ascii_case("retry-after") {
                return true;
            }
            let value = header.value.trim();
            let canonical = if value.len() <= 20 && value.bytes().all(|b| b.is_ascii_digit()) {
                value.parse::<u64>().ok().map(|seconds| seconds.to_string())
            } else if value.len() <= 128 {
                httpdate::parse_http_date(value)
                    .ok()
                    .map(httpdate::fmt_http_date)
            } else {
                None
            };
            if let Some(value) = canonical {
                header.value = value;
                true
            } else {
                false
            }
        });
    }

    fn scrub_encoded_body(
        &mut self,
        body: crate::scrub::PreparedBody,
        encoding: BodyEncoding,
    ) -> String {
        let bytes = self.scrub_prepared(body);
        match encoding {
            BodyEncoding::Utf8 => String::from_utf8_lossy(&bytes).into_owned(),
            BodyEncoding::Base64 => BASE64_STANDARD.encode(bytes),
        }
    }
}

#[derive(Clone, Copy)]
enum HeaderMode {
    Request,
    Response,
}

fn scrub_headers(scrubber: &mut Scrubber, headers: &mut Vec<NameValue>, mode: HeaderMode) {
    if matches!(mode, HeaderMode::Response) {
        headers.retain(|header| contains_case_insensitive(RESPONSE_HEADER_ALLOWLIST, &header.name));
    }
    for header in headers {
        header.value = scrubber.scrub_header_value(&header.name, &header.value);
    }
}

fn scrub_query_params(scrubber: &mut Scrubber, query_params: &mut [NameValue]) {
    for pair in query_params {
        pair.value = scrubber.scrub_param_value(&pair.name, &pair.value);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod explicit_destination_tests;
#[cfg(test)]
mod paths;
#[cfg(test)]
mod recording_guard_tests;
#[cfg(test)]
mod replay_session_tests;
#[cfg(test)]
mod try_session_tests;
