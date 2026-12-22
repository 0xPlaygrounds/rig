//! OpenAI Realtime transcription: speech in, text out, and never a reply.
//!
//! [`RealtimeTranscription`] is a machine of its own rather than a mode of
//! [`Realtime`](super::Realtime), so it has no command that asks for a
//! response. The app ends each turn with [`TranscriptionCommand::Commit`],
//! unless it asks the provider to detect turns.
//!
//! A commit carries a value of the app's, such as the turn it closes. The
//! provider names the item a commit became only later, and other commits can
//! be made in between. The machine hands the value back with that item, so
//! the app needs no table of its own. Each commit is settled once: as
//! [`Committed`](TranscriptionEvent::Committed), or as
//! [`CommitRefused`](TranscriptionEvent::CommitRefused).
//!
//! Audio waits for the link and is never dropped for its age, because a gap
//! would be missing words. A link that falls too far behind fails the session
//! instead, by the reliable [`Limits`](crate::session::Limits).
//!
//! ```no_run
//! use rig_core::link::socket::Sockets;
//! use rig_core::providers::openai::{OpenAIConfig, realtime::RealtimeTranscription};
//! use rig_core::session::LinkSession;
//!
//! # fn open(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
//! let config = OpenAIConfig::from_env()?;
//! let machine = RealtimeTranscription::<u64>::new("gpt-live-transcribe");
//! let session = LinkSession::open(machine, &Sockets::new(backend), config.transcription_socket()?);
//! # drop(session); Ok(())
//! # }
//! ```

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::time::Duration;

use bytes::Bytes;
use serde::Deserialize;
use serde_json::{Value, value::RawValue};

use super::{FORMAT, ParsedProviderError, encode_audio_format, parse_provider_error};
use crate::error::{EncodeError, ProviderError};
use crate::http_client::{NoBody, Request};
use crate::live::{
    AudioFormat, ErrorClass, LanguageTag, LiveError, LiveLane, LiveSocket, MAX_PENDING_RECEIPTS,
    OptObj, OptStr, OptU64, SetupError, encode_audio_frame, parse_object,
};
use crate::providers::internal::{object, set_fields};
use crate::providers::openai::OpenAIConfig;
use crate::session::{Input, Machine, Tx};

/// The code of a commit that held too little audio.
const EMPTY_COMMIT: &str = "input_audio_buffer_commit_empty";

/// What the app asks of a [`RealtimeTranscription`]. Commands keep their order
/// and can be given before the link opens.
#[derive(Clone, PartialEq)]
pub enum TranscriptionCommand<C> {
    /// Speech, in the machine's format.
    Audio(Bytes),
    /// End the turn: transcribe the audio since the last commit or clear.
    Commit(C),
    /// Forget the audio since the last commit.
    Clear,
    /// Close the link.
    Close,
}

impl<C> std::fmt::Debug for TranscriptionCommand<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Audio(_) => "Audio([redacted])",
            Self::Commit(_) => "Commit",
            Self::Clear => "Clear",
            Self::Close => "Close",
        })
    }
}

/// What the provider billed for one item.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TranscriptionUsage {
    /// Tokens, for a model billed by them.
    Tokens {
        /// Reported input tokens, audio and text.
        input: Option<u64>,
        /// Reported output tokens.
        output: Option<u64>,
        /// Reported total, never inferred from the parts.
        total: Option<u64>,
    },
    /// Seconds of audio, for a model billed by its length.
    Seconds(f64),
}

/// What a [`RealtimeTranscription`] tells the app. Transcripts are the
/// person's words: keep them out of ordinary logs.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum TranscriptionEvent<C> {
    /// The provider accepted the setup. Audio may go before this.
    Ready {
        /// The provider's id of the session, where it gave one.
        session: Option<String>,
    },
    /// The provider heard speech begin. Only with turn detection.
    SpeechStarted {
        /// The item the speech becomes, empty where the provider names none.
        item: String,
    },
    /// The provider heard speech end. Only with turn detection.
    SpeechStopped {
        /// The item, empty where the provider names none.
        item: String,
    },
    /// Audio became an item. Its text can come before this and after it.
    Committed {
        /// The provider's id of the item.
        item: String,
        /// The value of the oldest commit not settled yet, or `None` when the
        /// app made none and the provider ended the turn itself. With turn
        /// detection on, commits of both kinds cannot be told apart.
        commit: Option<C>,
    },
    /// A commit became no item, such as one of too little audio. The session
    /// goes on unless it ended.
    CommitRefused {
        /// The value the commit carried.
        commit: C,
        /// Why.
        error: LiveError,
    },
    /// More text of an item. It adds to what came before.
    Delta {
        /// The item, empty where the provider names none.
        item: String,
        /// The part of the item, where the provider names one.
        content_index: Option<u64>,
        /// The text.
        text: String,
    },
    /// The whole text of an item. It replaces the pieces.
    Completed {
        /// The item, empty where the provider names none.
        item: String,
        /// The part of the item, where the provider names one.
        content_index: Option<u64>,
        /// The text.
        text: String,
        /// What the provider billed for it, where it said.
        usage: Option<TranscriptionUsage>,
    },
    /// The provider could not transcribe an item. The session goes on.
    Failed {
        /// The item, empty where the provider names none.
        item: String,
        /// Why.
        error: LiveError,
    },
    /// The provider sent a frame that is not JSON. It was skipped: one lost
    /// frame does not end a transcription.
    Unreadable {
        /// Its size in bytes.
        bytes: usize,
    },
    /// The provider refused something other than a commit, or closed the link
    /// with a status other than a normal end.
    Error(LiveError),
}

impl OpenAIConfig {
    /// The handshake request of a transcription-only Realtime WebSocket. The
    /// model is named in the setup: a URL that names one opens a conversation,
    /// which refuses this setup.
    pub fn transcription_socket(&self) -> Result<Request<NoBody>, EncodeError> {
        self.realtime_ws("intent", "transcription")
    }
}

/// The OpenAI Realtime transcription machine. See the [module](self) docs for
/// what `C` is.
pub struct RealtimeTranscription<C = ()> {
    model: String,
    language: Option<LanguageTag>,
    turn_detection: Value,
    format: AudioFormat,
    ready: bool,
    /// The app closed the session: nothing is heard any more.
    closed: bool,
    /// Commits the provider has not settled, oldest first, with their numbers.
    commits: VecDeque<(u64, C)>,
    next: u64,
}

impl<C> RealtimeTranscription<C> {
    /// A machine that transcribes with `model`, takes 24 kHz PCM16, lets the
    /// provider detect the language and ends turns only at a commit.
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            language: None,
            turn_detection: Value::Null,
            format: FORMAT,
            ready: false,
            closed: false,
            commits: VecDeque::new(),
            next: 1,
        }
    }

    /// Name the language spoken.
    #[must_use]
    pub fn with_language(mut self, language: LanguageTag) -> Self {
        self.language = Some(language);
        self
    }

    /// Let the provider end turns too, by `detection`: its own
    /// `turn_detection` object, such as `{"type": "server_vad"}`. Not every
    /// model takes one.
    #[must_use]
    pub fn with_turn_detection(mut self, detection: Value) -> Self {
        self.turn_detection = detection;
        self
    }

    /// Take audio in `format`: 24 kHz PCM16, or G.711.
    #[must_use]
    pub fn with_audio_format(mut self, format: AudioFormat) -> Self {
        self.format = format;
        self
    }

    /// Check the setup before opening a connection.
    ///
    /// # Errors
    /// Returns [`SetupError`] naming the field the provider would refuse.
    pub fn validate_setup(&self) -> Result<(), SetupError> {
        if self.model.trim().is_empty() {
            let why = "model must not be empty";
            return Err(SetupError::new("model", &self.model, why));
        }
        if !matches!(self.turn_detection, Value::Null | Value::Object(_)) {
            let why = "turn detection must be a JSON object or null";
            return Err(SetupError::new("turn_detection", "invalid", why));
        }
        if !matches!(
            self.format,
            FORMAT | AudioFormat::G711Mu | AudioFormat::G711A
        ) {
            let why = "transcription takes 24 kHz PCM16 or G.711";
            return Err(SetupError::new("format", format!("{:?}", self.format), why));
        }
        Ok(())
    }

    fn setup(&self) -> Result<String, SetupError> {
        self.validate_setup()?;
        let language = self.language.as_ref().map(|tag| tag.as_str().into());
        let transcription = set_fields([
            ("model", Some(self.model.as_str().into())),
            ("language", language),
        ]);
        let input = object! {
            "format": encode_audio_format(self.format),
            "transcription": transcription,
            "turn_detection": self.turn_detection.clone(),
        };
        let session = object! {"type": "transcription", "audio": object! {"input": input}};
        Ok(object! {"type": "session.update", "session": session}.to_string())
    }

    /// Settle every open commit with `why`: the link is gone.
    fn abandon(
        &mut self,
        why: &LiveError,
        out: &mut Tx<LiveSocket, TranscriptionEvent<C>>,
    ) -> Result<(), ProviderError> {
        self.commits.drain(..).try_for_each(|(_, commit)| {
            let error = why.clone();
            out.emit(TranscriptionEvent::CommitRefused { commit, error })
        })
    }

    fn command(
        &mut self,
        command: TranscriptionCommand<C>,
        out: &mut Tx<LiveSocket, TranscriptionEvent<C>>,
    ) -> Result<(), ProviderError> {
        // One lane keeps a commit behind the audio it ends.
        match command {
            TranscriptionCommand::Audio(samples) if samples.is_empty() => Ok(()),
            TranscriptionCommand::Audio(samples) => {
                let prefix = r#"{"type":"input_audio_buffer.append","audio":""#;
                out.send(
                    LiveLane::Audio,
                    encode_audio_frame(prefix, &samples, r#""}"#),
                )
            }
            TranscriptionCommand::Commit(commit) if self.closed => {
                let error = closed_here();
                out.emit(TranscriptionEvent::CommitRefused { commit, error })
            }
            TranscriptionCommand::Commit(commit) if self.commits.len() == MAX_PENDING_RECEIPTS => {
                let limit = MAX_PENDING_RECEIPTS;
                let error = LiveError::TooManyPendingCommands { limit };
                out.emit(TranscriptionEvent::CommitRefused { commit, error })
            }
            TranscriptionCommand::Commit(commit) => {
                let number = self.next;
                self.next = number.saturating_add(1);
                self.commits.push_back((number, commit));
                let frame =
                    format!(r#"{{"type":"input_audio_buffer.commit","event_id":"tr-{number}"}}"#);
                out.send(LiveLane::Audio, frame)
            }
            TranscriptionCommand::Clear => {
                let frame = r#"{"type":"input_audio_buffer.clear"}"#;
                out.send(LiveLane::Audio, frame.to_owned())
            }
            TranscriptionCommand::Close => {
                out.close(None);
                self.closed = true;
                self.abandon(&closed_here(), out)
            }
        }
    }

    /// The commit an error refuses: the one it names, or the oldest when it
    /// names none and its code can only be a commit's.
    fn refused(&mut self, error: &ParsedProviderError) -> Option<C> {
        let named = error.client_event_id.as_ref().or(error.event_id.as_ref());
        let at = match named.and_then(|id| id.strip_prefix("tr-")?.parse::<u64>().ok()) {
            Some(number) => self.commits.iter().position(|(n, _)| *n == number)?,
            None if error.code.as_deref() == Some(EMPTY_COMMIT) => 0,
            None => return None,
        };
        self.commits.remove(at).map(|(_, commit)| commit)
    }

    fn frame(
        &mut self,
        frame: &str,
        out: &mut Tx<LiveSocket, TranscriptionEvent<C>>,
    ) -> Result<(), ProviderError> {
        let event = match parse_object::<Frame<'_>>(frame) {
            Ok(Some(event)) => event,
            Ok(None) => return Ok(()),
            Err(_) => {
                let bytes = frame.len();
                return out.emit(TranscriptionEvent::Unreadable { bytes });
            }
        };
        let item = event.item_id.into_owned();
        let content_index = event.content_index.0;
        out.emit(match event.kind.as_str() {
            "session.updated" if !std::mem::replace(&mut self.ready, true) => {
                let id = event.session.0.map(|session| session.id.into_owned());
                let session = id.filter(|id| !id.is_empty());
                TranscriptionEvent::Ready { session }
            }
            "input_audio_buffer.speech_started" => TranscriptionEvent::SpeechStarted { item },
            "input_audio_buffer.speech_stopped" => TranscriptionEvent::SpeechStopped { item },
            "input_audio_buffer.committed" => {
                let commit = self.commits.pop_front().map(|(_, commit)| commit);
                TranscriptionEvent::Committed { item, commit }
            }
            "conversation.item.input_audio_transcription.delta" => {
                let text = event.delta.into_owned();
                if text.is_empty() {
                    return Ok(());
                }
                TranscriptionEvent::Delta {
                    item,
                    content_index,
                    text,
                }
            }
            "conversation.item.input_audio_transcription.completed" => {
                TranscriptionEvent::Completed {
                    item,
                    content_index,
                    text: event.transcript.into_owned(),
                    usage: event.usage.0.and_then(Usage::read),
                }
            }
            "conversation.item.input_audio_transcription.failed" => {
                let error = survivable(parse_provider_error(event.error));
                TranscriptionEvent::Failed { item, error }
            }
            "error" => {
                let parsed = parse_provider_error(event.error);
                match self.refused(&parsed) {
                    Some(commit) => TranscriptionEvent::CommitRefused {
                        commit,
                        error: survivable(parsed),
                    },
                    None => TranscriptionEvent::Error(survivable(parsed)),
                }
            }
            _ => return Ok(()),
        })
    }
}

/// The provider ends a session by closing it. Its error only refuses.
fn survivable(error: ParsedProviderError) -> LiveError {
    LiveError::Provider {
        code: error.code,
        message: error.message,
        param: error.param,
        class: ErrorClass::Survivable,
    }
}

/// Why no commit is answered once the app closed the session.
fn closed_here() -> LiveError {
    let (code, reason) = (1000, "closed by the app".to_owned());
    LiveError::Closed { code, reason }
}

impl<C> Machine for RealtimeTranscription<C> {
    type Link = LiveSocket;
    type Command = TranscriptionCommand<C>;
    type Event = TranscriptionEvent<C>;

    fn step(
        &mut self,
        _: Duration,
        input: Input<Self::Command, LiveSocket>,
        out: &mut Tx<LiveSocket, Self::Event>,
    ) -> Result<ControlFlow<()>, ProviderError> {
        let done = match input {
            // Control goes before the audio that already waits.
            Input::Opened(_) => self
                .setup()
                .map_err(|error| ProviderError::request(error.to_string()))
                .and_then(|setup| out.send(LiveLane::Control, setup)),
            Input::Command(command) => self.command(command, out),
            Input::Frame(_, frame) => self.frame(&frame, out),
            Input::Closed(close) => {
                let why = LiveError::from_close(close.as_ref());
                self.abandon(&why, out)?;
                if close.is_some_and(|close| close.code != 1000) {
                    out.emit(TranscriptionEvent::Error(why))?;
                }
                return Ok(ControlFlow::Break(()));
            }
            Input::Failed(error) => Err(error),
            Input::Tick | Input::Lane(..) | Input::Datagram(_) => Ok(()),
        };
        if done.is_err() {
            self.transport_failed(out);
        }
        done.map(|()| ControlFlow::Continue(()))
    }

    fn transport_failed(&mut self, out: &mut Tx<LiveSocket, Self::Event>) {
        let _ = self.abandon(&LiveError::abnormal("link failed"), out);
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Frame<'a> {
    #[serde(rename = "type", borrow)]
    kind: OptStr<'a>,
    item_id: OptStr<'a>,
    content_index: OptU64,
    delta: OptStr<'a>,
    transcript: OptStr<'a>,
    session: OptObj<Session<'a>>,
    usage: OptObj<Usage<'a>>,
    error: Option<&'a RawValue>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Session<'a> {
    #[serde(borrow)]
    id: OptStr<'a>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Usage<'a> {
    #[serde(rename = "type", borrow)]
    kind: OptStr<'a>,
    input_tokens: OptU64,
    output_tokens: OptU64,
    total_tokens: OptU64,
    seconds: Option<Value>,
}

impl Usage<'_> {
    fn read(self) -> Option<TranscriptionUsage> {
        match self.kind.as_str() {
            "tokens" => Some(TranscriptionUsage::Tokens {
                input: self.input_tokens.0,
                output: self.output_tokens.0,
                total: self.total_tokens.0,
            }),
            "duration" => {
                let seconds = self.seconds?.as_f64()?;
                (seconds >= 0.0).then_some(TranscriptionUsage::Seconds(seconds))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
