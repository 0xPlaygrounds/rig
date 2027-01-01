//! A conversation as rows, as the terminal at the machine shows it. They are
//! made from the conversation itself, so there is no second record of it.

use std::collections::BTreeMap;

use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::pairing::answered_by;
use rig_harness::rig_core::conversation::{
    Author, AuthorKind, CallRef, Conversation, Entry, MessageId, ResultFacts, TurnEnd,
    attached_file, unattached,
};
use rig_harness::rig_core::message::{AssistantContent, Message, ToolResult, UserContent};
use rig_harness::rig_core::tool::{ContextValue, ToolResultContext};
use rig_memory::{summary_author, summary_body};
use rig_nodes::{Call, CallStatus, Row, RowKind};
use serde::{Deserialize, Serialize};

/// What a result tells the model and the person when nobody knows what came of
/// its call. [`Ended`] says it to a program.
pub(crate) const UNCERTAIN: &str = "The effect is uncertain.";

/// The most of one text that is sent. Escaped six times as long, two of them
/// fit in a reply still.
const LONGEST: usize = 32 * 1024;
/// How much of the end of a longer one is kept.
const TAIL: usize = 8 * 1024;

/// `text`, or its beginning and end with a line between them that says what is
/// missing. Whether something is.
fn fit(text: &str, whole: bool) -> (String, bool) {
    if whole || text.len() <= LONGEST {
        return (text.to_owned(), false);
    }
    let (head, rest) = text.split_at(text.floor_char_boundary(LONGEST - TAIL));
    let (gone, tail) = rest.split_at(rest.ceil_char_boundary(rest.len() - TAIL));
    let gone = gone.chars().count();
    let text = format!("{head}\n[{gone} characters are left out here]\n{tail}");
    (text, true)
}

/// What is not in the conversation yet.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Live {
    /// The calls of the last reply: whether each started, and what came of it
    /// if its results are not in yet.
    pub(crate) calls: Vec<(CallRef, bool, Option<(bool, Option<Ended>, String)>)>,
    /// What the reply on its way has so far.
    pub(crate) partial: String,
    /// The messages the agent has not taken, each with an id of its own.
    pub(crate) waiting: Vec<(u64, Author, String)>,
}

/// What the text of a call's result does not say for a program to read. It is
/// saved with the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Ended {
    /// It never started.
    Refused,
    /// It started, and nobody knows what came of it.
    Uncertain,
}

impl ContextValue for Ended {
    const KEY: &'static str = "rig.node.ended";
}

impl Ended {
    pub(crate) fn of(facts: &ToolResultContext) -> Option<Self> {
        facts.get().ok().flatten()
    }
}

/// What is known of the calls of `reply`, whose id is `id` and whose results
/// the entry with `facts` has.
pub(crate) fn ends(id: MessageId, reply: &Message, facts: &ResultFacts) -> Vec<Option<Ended>> {
    let Message::Assistant(reply) = reply else {
        return Vec::new();
    };
    let calls = reply.tool_calls().enumerate();
    let calls = calls.map(|(index, call)| (CallRef { reply: id, index }, &call.id));
    let facts = facts.of(calls).into_iter();
    facts.map(|facts| facts.and_then(Ended::of)).collect()
}

fn status(failed: bool, ended: Option<Ended>) -> CallStatus {
    match (failed, ended) {
        (false, _) => CallStatus::Done,
        (true, Some(Ended::Uncertain)) => CallStatus::Uncertain,
        (true, Some(Ended::Refused)) => CallStatus::Refused,
        (true, None) => CallStatus::Failed,
    }
}

fn result_text(result: &ToolResult) -> String {
    let parts = result.content.iter().map(|part| part.to_text("[image]"));
    parts.collect::<Vec<_>>().join("\n")
}

struct Rows<'a> {
    rows: Vec<Row>,
    replaced: &'a BTreeMap<MessageId, Vec<Entry>>,
    live: &'a Live,
    /// The row that is not to be cut.
    whole: Option<&'a str>,
}

impl Rows<'_> {
    fn push(&mut self, id: String, kind: RowKind, text: &str, by: Option<String>) {
        if !text.trim().is_empty() {
            let (text, cut) = fit(text.trim(), self.whole == Some(id.as_str()));
            self.rows.push(Row {
                id,
                kind,
                text,
                by,
                call: None,
                cut,
            });
        }
    }

    /// The entry `id`, after what it stands for. `next` has the results of its
    /// calls.
    fn entry(
        &mut self,
        id: Option<MessageId>,
        message: &Message,
        author: Option<&Author>,
        next: Option<(&Message, &ResultFacts)>,
    ) {
        let replaced = self.replaced;
        let taken = id.and_then(|id| replaced.get(&id));
        for (at, entry) in taken.into_iter().flatten().enumerate() {
            // A summary among them is in the log with what it stood for too.
            let next = taken
                .and_then(|all| all.get(at + 1))
                .map(|it| (&*it.message, &it.facts));
            let (id, author) = (entry.id.filter(|inner| Some(*inner) != id), &entry.author);
            self.entry(id, &entry.message, author.as_ref(), next);
        }
        let name = id.map_or_else(|| format!("old {}", self.rows.len()), |id| id.to_string());
        match message {
            Message::System { .. } => {}
            Message::User { content } => self.user(&name, content, author),
            Message::Assistant(reply) => {
                let ends = id
                    .zip(next)
                    .map(|(id, (_, facts))| ends(id, message, facts));
                let mut ends = ends.unwrap_or_default().into_iter();
                let results = next.into_iter().flat_map(|(next, _)| next.results());
                let results = results.map(|result| (&result.call, result));
                let calls = reply.tool_calls().map(|call| &call.id);
                let mut results = answered_by(calls, results).into_iter();
                let mut place = 0;
                for (at, block) in reply.content.iter().enumerate() {
                    match block {
                        AssistantContent::Text(text) => {
                            self.push(format!("{name}.{at}"), RowKind::Agent, &text.text, None);
                        }
                        AssistantContent::ToolCall(call) => {
                            let at = id.map(|reply| CallRef {
                                reply,
                                index: place,
                            });
                            self.call(
                                format!("{name}/{place}"),
                                at,
                                call,
                                (results.next().flatten(), ends.next().flatten()),
                            );
                            place += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    fn user(&mut self, name: &str, content: &[UserContent], author: Option<&Author>) {
        let summary = author == Some(&summary_author());
        let (kind, by) = match author {
            _ if summary => (RowKind::Summary, None),
            None => (RowKind::User, None),
            Some(author) => match author.kind {
                AuthorKind::User => (RowKind::User, author.title.clone()),
                AuthorKind::Rig => (RowKind::Notice, None),
                AuthorKind::Agent | AuthorKind::Plugin(_) => {
                    (RowKind::Report, Some(author.label()))
                }
            },
        };
        let header = author.and_then(Author::header).unwrap_or_default();
        for (at, part) in content.iter().enumerate() {
            let id = format!("{name}.{at}");
            match part {
                UserContent::Text(text) => {
                    let text = text.text.as_str();
                    if unattached(text).is_some() {
                        // A notice said so when it was typed.
                    } else if let Some((label, body)) = attached_file(text) {
                        let lines = body.lines().count();
                        let text = format!("[{label}, {lines} lines]");
                        self.push(id, RowKind::Notice, &text, None);
                    } else if summary {
                        self.push(id, kind, summary_body(text), None);
                    } else {
                        let text = text.strip_prefix(&header).unwrap_or(text);
                        self.push(id, kind, text, by.clone());
                    }
                }
                UserContent::Image(_) => self.push(id, RowKind::Notice, "[image]", None),
                _ => {}
            }
        }
    }

    fn call(
        &mut self,
        id: String,
        at: Option<CallRef>,
        call: &ToolCall,
        (result, ended): (Option<&ToolResult>, Option<Ended>),
    ) {
        let live = at.and_then(|at| self.live.calls.iter().find(|(place, ..)| *place == at));
        let (status, text) = match (result, live) {
            // It goes on in the background, and its result only says so.
            (Some(result), Some((_, true, None))) => (CallStatus::Running, result_text(result)),
            (Some(result), _) => (status(result.is_error, ended), result_text(result)),
            (None, Some((_, _, Some((failed, ended, text))))) => {
                (status(*failed, *ended), text.clone())
            }
            (None, Some((_, true, None))) => (CallStatus::Running, String::new()),
            (None, Some((_, false, None))) => (CallStatus::Waiting, String::new()),
            // Nothing runs it, and nothing says what came of it.
            (None, None) => (CallStatus::Uncertain, String::new()),
        };
        let arguments = serde_json::to_string(&call.function.arguments).unwrap_or_default();
        let whole = self.whole == Some(id.as_str());
        let (arguments, short) = fit(&arguments, whole);
        let (text, cut) = fit(&text, whole);
        self.rows.push(Row {
            id,
            kind: RowKind::Tool,
            text,
            by: None,
            call: Some(Call {
                tool: call.function.name.as_str().to_owned(),
                arguments,
                status,
            }),
            cut: cut || short,
        });
    }
}

/// The rows of `conversation`, with what its summaries `replaced` above each.
/// A long one is cut, unless its id is `whole`.
pub(crate) fn rows(
    conversation: &Conversation,
    replaced: &BTreeMap<MessageId, Vec<Entry>>,
    live: &Live,
    whole: Option<&str>,
) -> Vec<Row> {
    let mut all = Rows {
        rows: Vec::new(),
        replaced,
        live,
        whole,
    };
    // A turn that ended without an answer says so below its last entry, which
    // is where the next one begins.
    let turns: Vec<_> = conversation.turns().map(|(_, turn)| turn).collect();
    let mut ends = Vec::new();
    for (at, turn) in turns.iter().enumerate() {
        let text = match &turn.end {
            Some(TurnEnd::Failed { why, .. }) => format!("The turn failed: {why}"),
            Some(TurnEnd::Stopped { by: Some(by), .. }) => format!("Stopped: {by}."),
            Some(TurnEnd::Stopped { by: None, .. }) => "Stopped.".to_owned(),
            _ => continue,
        };
        let below = turns.get(at + 1).map(|next| next.start);
        ends.push((below, format!("turn {}", turn.index), text));
    }
    let mut ends = ends.into_iter().peekable();
    let entries: Vec<_> = conversation.entries().collect();
    for (at, entry) in entries.iter().enumerate() {
        while let Some((_, id, text)) =
            ends.next_if(|(below, ..)| below.is_some_and(|below| below <= entry.id))
        {
            all.push(id, RowKind::Notice, &text, None);
        }
        // The stop's notice says it.
        if !entry.is_stop_marker() {
            let next = entries.get(at + 1);
            let next = next.map(|next| (next.message, next.facts));
            all.entry(Some(entry.id), entry.message, entry.author, next);
        }
    }
    for (_, id, text) in ends {
        all.push(id, RowKind::Notice, &text, None);
    }
    all.push("live".to_owned(), RowKind::Agent, &live.partial, None);
    for (id, author, text) in &live.waiting {
        let by = (author.kind != AuthorKind::User).then(|| author.label());
        all.push(format!("waiting {id}"), RowKind::Waiting, text, by);
    }
    all.rows
}

/// The most that the rows of one reply take as JSON. The link ends a reply of
/// more than 512 KiB. The newest row goes in any case, and is never as long.
const ROOM: usize = 384 * 1024;

/// Where the newest of `rows` begin that fit in a reply.
pub(crate) fn newest<T: Serialize>(rows: &[T]) -> usize {
    let mut room = ROOM;
    let fits = rows.iter().rev().take_while(|row| {
        let size = serde_json::to_string(row).map_or(ROOM, |row| row.len() + 1);
        let first = room == ROOM;
        let fits = first || size <= room;
        room = room.saturating_sub(size);
        fits
    });
    rows.len() - fits.count()
}

/// The first row that differs, or `None` when none does.
pub(crate) fn first_change(before: &[Row], now: &[Row]) -> Option<usize> {
    let same = before.iter().zip(now).take_while(|(a, b)| a == b).count();
    (before.len() != now.len() || same < now.len()).then_some(same)
}
