//! Length-limited JSON records over a private local stream or the same
//! stream carried by SSH. Entity handles, credentials and screen geometry
//! are not part of this contract.

use rig_harness::prelude::{CallRef, DeliveryMode, Entry, NoticeLevel, ToolCall};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::io::{self, BufRead, Read, Write};
use uuid::Uuid;

/// A connection starts with this version. Unknown versions cannot act.
pub const VERSION: u32 = rig_harness::harness_protocol::MUX_VERSION;

/// Whether this build can take over from its launcher's previous build.
pub fn compatible() -> bool {
    std::env::var_os(rig_harness::harness_protocol::env::MUX_VERSION).is_none_or(|value| {
        value
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
            .is_some_and(|v| (MIN_VERSION..=VERSION).contains(&v))
    })
}
/// The oldest supported client contract.
pub const MIN_VERSION: u32 = 1;
/// Required features of the first complete session protocol.
pub const CAPABILITIES: [&str; 10] = [
    "history",
    "receipts",
    "status",
    "models",
    "look",
    "paths",
    "recall",
    "fragments",
    "questions",
    "optional-ticks",
];
/// Maximum bytes in a record, including its delimiter.
pub const MAX: u64 = 16 << 20;
/// Entries in the initial history window.
pub const PAGE: usize = 64;
/// Maximum span of a requested history window, including filtered entries.
pub const WINDOW: usize = 4 * PAGE;

/// One request. Actions are never implied by a subscription.
#[derive(Serialize, Deserialize)]
pub enum Request {
    Subscribe {
        version: u32,
        session: String,
    },
    Older {
        agent: String,
        before: usize,
        #[serde(default)]
        from: Option<usize>,
        revision: u64,
    },
    Status(Uuid),
    Act {
        runtime: Uuid,
        id: Uuid,
        intent: Intent,
    },
    /// Where a reader is in an open list: the item it highlights and the
    /// items it ticked, whole each time. It is a view, not a command: it has
    /// no receipt, the last one counts, and one for a list since replaced
    /// is dropped.
    Look {
        runtime: Uuid,
        token: Uuid,
        highlighted: Option<usize>,
        /// None for a highlight or initial display, never a settings edit.
        ticked: Option<Vec<usize>>,
    },
}

/// A command addressed before leaving the client. Picker answers name no
/// command: only the owner resolves a position against the original items.
#[derive(Serialize, Deserialize)]
pub enum Intent {
    Submit {
        agent: String,
        text: String,
        mode: DeliveryMode,
        literal: bool,
    },
    /// A binding or picker command, never typed text to recall on refusal.
    Command {
        agent: String,
        line: String,
    },
    Pick {
        token: Uuid,
        answer: Option<(Vec<usize>, Option<String>)>,
    },
    Interrupt {
        agent: String,
    },
    Stop,
}

/// Handed to the agent does not mean the requested work has finished.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Receipt {
    Delivered,
    Stale,
    Busy,
    Unknown,
    Conflict,
    Rejected,
}

#[derive(Serialize, Deserialize)]
pub enum Update {
    Welcome {
        version: u32,
        session: String,
        runtime: Uuid,
        capabilities: Vec<String>,
    },
    State {
        sequence: u64,
        state: State,
    },
    History {
        agent: String,
        revision: u64,
        start: usize,
        #[serde(default)]
        requested: bool,
        entries: Vec<Entry>,
    },
    Outcome {
        id: Uuid,
        receipt: Receipt,
    },
    Refused(String),
    /// Text a reader sent that was not taken: a refused command, or what a
    /// failed turn gave back, with why. Only the reader that sent it gets it.
    Recalled {
        agent: String,
        text: String,
        why: Option<String>,
    },
    /// The project's files and the directories that hold them, relative to
    /// its root, directories ending in `/`: what `@` completes. Sent once to
    /// a reader that subscribed, apart from the state. `more` says the list
    /// was cut.
    Paths {
        paths: Vec<String>,
        more: bool,
    },
}

/// A coherent replacement of the volatile facts. History is sent separately
/// only when its revision changes or an older range was requested.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub shown: Option<String>,
    pub agents: Vec<AgentState>,
    pub choices: Vec<ChoiceList>,
    pub commands: Vec<(String, String, bool)>,
    pub notices: Vec<(u64, Option<String>, NoticeLevel, String)>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentState {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub parent: Option<String>,
    pub revision: u64,
    pub len: usize,
    pub busy: bool,
    pub calls: Vec<LiveCall>,
    pub partial: Option<(String, String, Vec<ToolCall>)>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveCall {
    pub at: CallRef,
    pub started: bool,
    pub progress: Option<String>,
    pub output: String,
}

/// How to present an owner question rather than a command picker.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Question {
    pub initial: Option<String>,
    pub multiline: bool,
    pub inline: bool,
}

#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChoiceList {
    #[serde(default)]
    pub question: Option<Question>,
    /// The list while its items stay the same ones in the same places: an
    /// answer's positions are good for this token alone.
    pub token: Uuid,
    /// Counts the changes that keep the token: ticks, texts, the preview.
    #[serde(default)]
    pub revision: u64,
    /// What the list's plugin shows beside it for the highlighted item.
    #[serde(default)]
    pub preview: Option<String>,
    /// Whether the answering key ticks the highlighted item, and closing
    /// the list leaves with the ticks.
    #[serde(default)]
    pub enter_ticks: bool,
    pub title: String,
    pub body: String,
    pub items: Vec<Item>,
    pub selected: usize,
    pub multiple: bool,
    pub open_all: bool,
    pub free_text: bool,
    pub secret: bool,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Item {
    pub label: String,
    pub detail: Option<String>,
    pub more: Option<String>,
    pub checked: bool,
    pub parent: Option<usize>,
}

/// Read one bounded record, rejecting a partial record at EOF.
pub fn read<T: DeserializeOwned>(reader: &mut impl BufRead) -> io::Result<T> {
    let mut bytes = Vec::new();
    reader.take(MAX).read_until(b'\n', &mut bytes)?;
    if bytes.last() != Some(&b'\n') {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "missing or oversized mux record",
        ));
    }
    serde_json::from_slice(&bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid mux record"))
}

/// Write a record and make it visible to the other side immediately.
pub fn write(writer: &mut impl Write, value: &impl Serialize) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    if bytes.len() as u64 > MAX {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "oversized mux record",
        ));
    }
    writer.write_all(&bytes)?;
    writer.flush()
}

// Only an owner may fragment a large update. Keep actions and handshake
// records single-frame, and never expose a partial page to the reducer.
const MAX_UPDATE: usize = 128 << 20;

/// Writes an update in bounded frames. A leading `+` indicates another
/// frame follows. JSON has no raw newlines and cannot start with `+`.
#[cfg(feature = "owner")]
pub(crate) fn write_update(writer: &mut impl Write, update: &Update) -> io::Result<()> {
    let bytes = serde_json::to_vec(update)?;
    frames(writer, &bytes)
}

#[cfg(feature = "owner")]
fn frames(writer: &mut impl Write, mut bytes: &[u8]) -> io::Result<()> {
    let limit = MAX as usize;
    if bytes.len() > MAX_UPDATE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "oversized mux update",
        ));
    }
    // Mark the final frame of a split update explicitly. Its first byte
    // could itself be `+` or part of a UTF-8 sequence.
    let split = bytes.len() >= limit;
    while bytes.len() >= limit || (split && bytes.len() == limit - 1) {
        let Some((part, rest)) = bytes.split_at_checked(limit - 2) else {
            return Err(io::Error::other("invalid mux frame size"));
        };
        writer.write_all(b"+")?;
        writer.write_all(part)?;
        writer.write_all(b"\n")?;
        bytes = rest;
    }
    if split {
        writer.write_all(b"=")?;
    }
    writer.write_all(bytes)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

/// Reads a complete update after the peer negotiated fragmented updates.
pub fn read_update(reader: &mut impl BufRead) -> io::Result<Update> {
    let mut bytes = Vec::new();
    loop {
        let start = bytes.len();
        let n = reader.take(MAX).read_until(b'\n', &mut bytes)?;
        if n == 0 || bytes.pop() != Some(b'\n') {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "incomplete mux update",
            ));
        }
        if bytes.len() > MAX_UPDATE + 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "oversized mux update",
            ));
        }
        if bytes.get(start) != Some(&b'+') {
            if start != 0 {
                if bytes.get(start) != Some(&b'=') {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "missing final mux fragment",
                    ));
                }
                bytes.remove(start);
            }
            break;
        }
        if n != MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "short mux fragment",
            ));
        }
        bytes.remove(start);
    }
    serde_json::from_slice(&bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid mux update"))
}
