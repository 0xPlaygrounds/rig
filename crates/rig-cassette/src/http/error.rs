//! Why a provider cassette session could not start or finish.

use std::borrow::Cow;
use std::error::Error;
use std::path::{Path, PathBuf};

use axum::http;

/// A failure reported by [`ProviderCassette::try_start_at`] or
/// [`ProviderCassette::try_finish`]. Every variant carries the fixture path of
/// its session, also available through [`CassetteError::path`]. The display
/// text is the message [`ProviderCassette::start_at`] and
/// [`ProviderCassette::finish`] panic with.
///
/// [`ProviderCassette::try_start_at`]: super::ProviderCassette::try_start_at
/// [`ProviderCassette::try_finish`]: super::ProviderCassette::try_finish
/// [`ProviderCassette::start_at`]: super::ProviderCassette::start_at
/// [`ProviderCassette::finish`]: super::ProviderCassette::finish
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CassetteError {
    /// The provider base URL does not parse.
    #[error("invalid provider base URL {url:?}: {source}")]
    InvalidBaseUrl {
        /// The session's fixture path.
        path: PathBuf,
        /// The URL as given.
        url: String,
        /// Why it does not parse.
        source: url::ParseError,
    },
    /// Replay found no fixture to serve.
    #[error(
        "missing provider cassette {}; run with RIG_PROVIDER_TEST_MODE=record and the real API key to create it",
        .path.display()
    )]
    MissingFixture {
        /// The fixture path replay looked for.
        path: PathBuf,
    },
    /// A file of the session could not be read, parsed or written.
    #[error("{kind} {} should {step}: {source}", .kind.at(.path).display())]
    File {
        /// The fixture path.
        path: PathBuf,
        /// Which of the session's files it is.
        kind: SessionFile,
        /// What failed.
        step: FileStep,
        /// Why.
        source: Box<dyn Error + Send + Sync>,
    },
    /// A fixture interaction holds a body or response the replay server
    /// cannot serve.
    #[error(
        "provider cassette {} interaction {index} cannot be replayed: {source}",
        .path.display()
    )]
    InvalidInteraction {
        /// The fixture path.
        path: PathBuf,
        /// The interaction's position in the fixture, from zero.
        index: usize,
        /// What is wrong with it.
        source: Unplayable,
    },
    /// A local replay server or recording proxy could not start: its socket
    /// did not bind, or the proxy's client could not be built.
    #[error("cassette server for {} should start: {source}", .path.display())]
    Bind {
        /// The fixture path.
        path: PathBuf,
        /// The socket or client error.
        source: std::io::Error,
    },
    /// Replay left recorded interactions unplayed or refused requests the
    /// fixture does not hold. At least one list is non-empty.
    #[error("{}", replay_mismatch_message(.path, .unused_interactions, .unexpected_requests))]
    ReplayMismatch {
        /// The fixture path.
        path: PathBuf,
        /// Each unplayed interaction as `[index] METHOD path`.
        unused_interactions: Vec<String>,
        /// A diagnostic for each refused request, in arrival order.
        unexpected_requests: Vec<String>,
    },
    /// Replay used fewer clock readings than the recording took.
    #[error(
        "replay read {used} of the {recorded} clock readings in {}: the code under test \
         reads time differently from its recording; re-record the fixture",
        SessionFile::Clock.at(.path).display()
    )]
    UnusedClockReadings {
        /// The fixture path.
        path: PathBuf,
        /// How many readings replay handed out.
        used: usize,
        /// How many readings the recording holds.
        recorded: usize,
    },
    /// The recording captured no exchange, or its export failed.
    #[error(
        "provider cassette {} should contain at least one interaction",
        .path.display()
    )]
    EmptyRecording {
        /// The fixture path.
        path: PathBuf,
    },
    /// The recording holds an undeclared account failure, stored state it
    /// never deleted, or a successful reply that did not arrive whole, so it
    /// did not become the fixture.
    #[error(
        "provider cassette {} was not written: {}\nthe recording was kept at {}",
        .path.display(),
        .refusals.join("; "),
        .kept_at.as_deref().map_or_else(
            || "<nowhere: nothing to keep, or the write failed>".to_owned(),
            |kept| kept.display().to_string()
        )
    )]
    RecordingRefused {
        /// The fixture path, left untouched.
        path: PathBuf,
        /// Why the recording was refused.
        refusals: Vec<String>,
        /// Where the scrubbed recording was kept under the attempt root, or
        /// `None` when it kept no interaction or that write failed.
        kept_at: Option<PathBuf>,
    },
    /// Scrubbing left secrets or other unsafe material in the recording, so
    /// it was not written anywhere.
    #[error(
        "provider cassette {} still contains unsafe artifacts after scrubbing:\n{}",
        .path.display(),
        .failures.join("\n")
    )]
    UnsafeRecording {
        /// The fixture path, left untouched.
        path: PathBuf,
        /// One diagnostic per unsafe finding.
        failures: Vec<String>,
    },
    /// `RIG_CASSETTE_SNAPSHOTS` holds a value other than `off`, `check` or
    /// `write`.
    #[error(
        "RIG_CASSETTE_SNAPSHOTS must be off, check or write; got {value:?} (replaying {})",
        .path.display()
    )]
    InvalidSnapshotMode {
        /// The fixture path.
        path: PathBuf,
        /// The value as set.
        value: String,
    },
    /// `RIG_CASSETTE_MATCHING` holds a value other than `exact` or `shape`.
    #[error(
        "RIG_CASSETTE_MATCHING must be exact or shape; got {value:?} (replaying {})",
        .path.display()
    )]
    InvalidMatchingMode {
        /// The fixture path.
        path: PathBuf,
        /// The value as set.
        value: String,
    },
    /// The request snapshot beside the fixture cannot be read, does not
    /// parse, or does not apply to the fixture's recorded requests.
    #[error(
        "request snapshot {} cannot be used: {source}; rewrite it with RIG_CASSETTE_SNAPSHOTS=write",
        SessionFile::Snapshot.at(.path).display()
    )]
    InvalidSnapshot {
        /// The fixture path.
        path: PathBuf,
        /// What is wrong with it.
        source: Unplayable,
    },
    /// Replay received requests that differ from the fixture's request
    /// snapshot.
    #[error(
        "requests replayed from {} differ from their snapshot {}:\n{}\nif the change is intended, \
         rewrite the snapshot with RIG_CASSETTE_SNAPSHOTS=write and review its diff",
        .path.display(),
        SessionFile::Snapshot.at(.path).display(),
        .differences.join("\n")
    )]
    SnapshotMismatch {
        /// The fixture path.
        path: PathBuf,
        /// One readable difference per differing request, in arrival order.
        differences: Vec<String>,
    },
    /// Replay of a link failed.
    #[error("replay of a link of {} failed: {fault}", .path.display())]
    Link {
        /// The fixture path.
        path: PathBuf,
        /// How it failed.
        fault: LinkFault,
    },
}

impl CassetteError {
    /// The fixture path of the session that failed.
    pub fn path(&self) -> &Path {
        match self {
            Self::InvalidBaseUrl { path, .. }
            | Self::MissingFixture { path }
            | Self::InvalidInteraction { path, .. }
            | Self::Bind { path, .. }
            | Self::ReplayMismatch { path, .. }
            | Self::UnusedClockReadings { path, .. }
            | Self::EmptyRecording { path }
            | Self::RecordingRefused { path, .. }
            | Self::UnsafeRecording { path, .. }
            | Self::File { path, .. }
            | Self::InvalidSnapshotMode { path, .. }
            | Self::InvalidMatchingMode { path, .. }
            | Self::InvalidSnapshot { path, .. }
            | Self::SnapshotMismatch { path, .. }
            | Self::Link { path, .. } => path,
        }
    }
}

/// A file of a cassette session.
#[derive(Clone, Copy, Debug, thiserror::Error, PartialEq, Eq)]
pub enum SessionFile {
    /// The recorded exchanges.
    #[error("provider cassette")]
    Fixture,
    /// The clock readings beside the fixture.
    #[error("clock readings")]
    Clock,
    /// The request snapshot beside the fixture.
    #[error("request snapshot")]
    Snapshot,
}

/// What could not be done with a [`SessionFile`].
#[derive(Clone, Copy, Debug, thiserror::Error, PartialEq, Eq)]
pub enum FileStep {
    /// Read it.
    #[error("be readable")]
    Read,
    /// Make sense of its content.
    #[error("deserialize")]
    Parse,
    /// Write or remove it.
    #[error("be writable")]
    Write,
}

impl SessionFile {
    /// Where it is for the fixture at `path`.
    pub fn at(self, path: &Path) -> PathBuf {
        match self {
            Self::Fixture => path.to_path_buf(),
            Self::Clock => super::clock_sidecar(path),
            Self::Snapshot => super::request_snapshot(path),
        }
    }

    /// The failure of `step` on this file of the fixture at `path`.
    pub(super) fn failed(
        self,
        step: FileStep,
        path: &Path,
        source: impl Into<Box<dyn Error + Send + Sync>>,
    ) -> CassetteError {
        CassetteError::File {
            path: path.to_path_buf(),
            kind: self,
            step,
            source: source.into(),
        }
    }
}

/// Why a recorded interaction or its request snapshot cannot be replayed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Unplayable {
    /// The recorded request body is not the base64 it claims to be.
    #[error("request body does not decode: {0}")]
    RequestBody(#[source] base64::DecodeError),
    /// The recorded response body is not the base64 it claims to be.
    #[error("response body does not decode: {0}")]
    ResponseBody(#[source] base64::DecodeError),
    /// The recorded status is not an HTTP status.
    #[error("response status {0}: {1}")]
    Status(u16, #[source] http::status::InvalidStatusCode),
    /// A response header of this name cannot be sent.
    #[error("invalid response header name {0:?}: {1}")]
    HeaderName(String, #[source] http::header::InvalidHeaderName),
    /// The value of the response header of this name cannot be sent.
    #[error("invalid value for response header {0:?}: {1}")]
    HeaderValue(String, #[source] http::header::InvalidHeaderValue),
    /// The response holds more headers than can be sent.
    #[error("too many response headers: {0}")]
    HeaderCount(#[from] http::header::MaxSizeReached),
    /// The tape of a link breaks a rule of tapes.
    #[error("{detail}")]
    Link {
        /// Which rule, and where.
        detail: Cow<'static, str>,
    },
    /// The request snapshot does not apply to the recording.
    #[error("{detail}")]
    Snapshot {
        /// What does not fit, and where.
        detail: Cow<'static, str>,
    },
    /// The request snapshot cannot be read.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The request snapshot, or a message of a link, is not the JSON it must be.
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

/// How replay of a link failed.
#[derive(Debug, thiserror::Error)]
pub enum LinkFault {
    /// A message the session sent differs from the one recorded in its place.
    #[error("{at} differs from what the session sent, at {pointer:?} of the recording")]
    Mismatch {
        /// The recorded entry the message was compared with.
        at: LinkEntry,
        /// The JSON pointer of the first difference, by the recording's keys;
        /// empty for the whole message. No value of either side is given.
        pointer: String,
    },
    /// The session sent a message where the tape holds no send, or a send of
    /// another kind.
    #[error(
        "the session sent a {sent} on the link of interaction {interaction} where the tape holds {}",
        .next.as_ref().map_or_else(|| "no further send".to_owned(), ToString::to_string)
    )]
    Unexpected {
        /// The interaction that holds the link.
        interaction: usize,
        /// The kind of frame sent: `text`, `close`, or one no tape holds.
        sent: &'static str,
        /// The next recorded send, when one is left.
        next: Option<LinkEntry>,
    },
    /// The session made a send before it read the event the wire's rules say
    /// that send needs.
    #[error(
        "{at} was sent before the session read {needs}, which it needs ({gap_us} us apart when recorded)"
    )]
    Early {
        /// The recorded send.
        at: LinkEntry,
        /// The recorded event it needs.
        needs: LinkEntry,
        /// The recorded time between the two, as context only.
        gap_us: u64,
    },
    /// The driven body is pending, nothing woke it, no entry can be delivered
    /// and no timer is left to fire. It holds the entry the tape waits to
    /// deliver and the recorded send that holds it back, when one does.
    #[error("it stalled waiting for {}", match .0 {
        Some((waits, by)) => format!("{waits}: the send recorded as entry {} was not made", by.entry),
        None => "nothing: no entry is left to deliver and no timer is left to fire".to_owned(),
    })]
    Stalled(Option<(LinkEntry, LinkEntry)>),
    /// A taped socket's reader or a timer of the link clock, named here, was
    /// polled outside [`Links::drive`](super::link::Links::drive).
    #[error(
        "{0} was polled outside `Links::drive`: keep the session and its waits in the driven body"
    )]
    Undriven(&'static str),
    /// Replay ended with these entries of a tape not sent or read.
    #[error(
        "link entries were left unplayed:\n{}",
        .0.iter().map(ToString::to_string).collect::<Vec<_>>().join("\n")
    )]
    Unplayed(Vec<LinkEntry>),
}

/// One entry of a link's tape, as a replay failure names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkEntry {
    /// The interaction that holds the link, from zero.
    pub interaction: usize,
    /// The entry's number on the tape, from zero.
    pub entry: usize,
    /// `up` or `down`.
    pub dir: &'static str,
    /// `open`, `text`, `close` or `end`; `none` for an entry the tape does
    /// not hold, and `invalid` for one that is none of those.
    pub kind: &'static str,
}

impl std::fmt::Display for LinkEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            interaction,
            entry,
            dir,
            kind,
        } = self;
        write!(
            f,
            "interaction {interaction} link entry {entry} ({dir} {kind})"
        )
    }
}

fn replay_mismatch_message(
    path: &Path,
    unused_interactions: &[String],
    unexpected_requests: &[String],
) -> String {
    let mut failures = Vec::new();
    if !unused_interactions.is_empty() {
        failures.push(format!(
            "left unused interactions:\n{}",
            unused_interactions.join("\n")
        ));
    }
    if !unexpected_requests.is_empty() {
        let numbered = unexpected_requests
            .iter()
            .enumerate()
            .map(|(index, diagnostic)| format!("[{index}] {diagnostic}"))
            .collect::<Vec<_>>()
            .join("\n");
        failures.push(format!(
            "received unexpected replay request(s):\n{numbered}"
        ));
    }
    format!(
        "provider cassette replay failed for {}:\n{}",
        path.display(),
        failures.join("\n\n")
    )
}
