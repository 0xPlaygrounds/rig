//! A conversation as rows, as the terminal at the machine shows it. They are
//! made from the conversation itself, so there is no second record of it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::pairing::answered_by;
use rig_harness::rig_core::conversation::{
    AsideId, Author, AuthorKind, CallRef, Conversation, Entry, Halt, MessageId, Note, ResultFacts,
    TurnEnd, attached_file, unattached,
};
use rig_harness::rig_core::message::{AssistantContent, Message, ToolResult, UserContent};
use rig_harness::rig_core::tool::{ContextValue, ToolResultContext};
use rig_memory::{ordered_history, summary_author, summary_body};
use rig_nodes::{Call, CallStatus, Row, RowKind};
use serde::{Deserialize, Serialize};

use crate::sent;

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
/// the entry with `facts` has: what each published, if anything.
pub(crate) fn published<'a>(
    id: MessageId,
    reply: &Message,
    facts: &'a ResultFacts,
) -> Vec<Option<&'a ToolResultContext>> {
    let Message::Assistant(reply) = reply else {
        return Vec::new();
    };
    let calls = (0..).zip(reply.tool_calls());
    let calls = calls.map(|(index, call)| (CallRef { reply: id, index }, &call.id));
    facts.of(calls)
}

/// What was sent from elsewhere and never answered, as its turn failed: who sent it,
/// and the note that is in its place.
pub(crate) fn unanswered(
    conversation: &Conversation,
) -> impl Iterator<Item = (AsideId, &Author, Note)> {
    let asides = conversation.asides();
    let sent = asides.filter(|(_, aside)| sent(Some(&aside.author)).is_some());
    sent.filter_map(|(id, aside)| Some((id, &aside.author, Note::of(aside)?)))
}

/// Where the messages begin in `conversation` that no turn took, as those that a
/// restart brought back.
pub(crate) fn kept(conversation: &Conversation) -> Option<usize> {
    let halted = conversation.halted() == Some(Halt::Kept);
    halted.then(|| conversation.start_of(conversation.turn_start()))
}

/// Whether someone wrote the message to the agent, and not Rig or a tool.
pub(crate) fn is_said(message: &Message, author: Option<&Author>) -> bool {
    let Message::User { content } = message else {
        return false;
    };
    let text = |part: &UserContent| matches!(part, UserContent::Text(_));
    content.iter().any(text) && author.is_none_or(|author| author.kind != AuthorKind::Rig)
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
    live: &'a Live,
    background: HashMap<CallRef, BackgroundEnd>,
    /// Whether no turn took the entry that is read now.
    kept: bool,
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
                sent: None,
            });
        }
    }

    /// Names the command that sent the row pushed last. None is empty, so it was
    /// pushed.
    fn sent(&mut self, author: Option<&Author>) {
        if let (Some(row), Some((_, id))) = (self.rows.last_mut(), sent(author)) {
            row.sent = Some(id.to_owned());
        }
    }

    /// The entry `id`. `next` has the results of its calls.
    fn entry(
        &mut self,
        id: Option<MessageId>,
        message: &Message,
        author: Option<&Author>,
        next: Option<(&Message, &ResultFacts)>,
    ) {
        let name = id.map_or_else(|| format!("old {}", self.rows.len()), |id| id.to_string());
        match message {
            Message::System { .. } => {}
            Message::User { content } => self.user(&name, content, author),
            Message::Assistant(reply) => {
                let facts = id
                    .zip(next)
                    .map(|(id, (_, facts))| published(id, message, facts));
                let mut facts = facts.unwrap_or_default().into_iter();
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
                                (results.next().flatten(), facts.next().flatten()),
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
        let kind = match kind {
            RowKind::User | RowKind::Report if self.kept => RowKind::Kept,
            kind => kind,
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
                        self.sent(author);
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
        (result, facts): (Option<&ToolResult>, Option<&ToolResultContext>),
    ) {
        let live = at.and_then(|at| self.live.calls.iter().find(|(place, ..)| *place == at));
        // Its result only says that it goes on in the background.
        let detached = facts.and_then(|facts| facts.get::<InBackground>().ok().flatten());
        let end = detached.map(|InBackground(call)| self.background.get(&call));
        let (status, text) = match (result, live) {
            (Some(result), Some((_, started, None))) => {
                let status = match started {
                    true => CallStatus::Running,
                    false => CallStatus::Waiting,
                };
                (status, result_text(result))
            }
            (Some(result), Some((_, _, Some((failed, ended, _))))) if end.is_some() => {
                (status(*failed, *ended), result_text(result))
            }
            (Some(result), _) => {
                let status = match end {
                    Some(Some(end)) => status(end.failed, Ended::of(&end.facts)),
                    // It was cut off with the session.
                    Some(None) => CallStatus::Uncertain,
                    None => status(result.is_error, facts.and_then(Ended::of)),
                };
                (status, result_text(result))
            }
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
            sent: None,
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
        live,
        background: InBackground::ends(conversation),
        kept: false,
        whole,
    };
    // A turn that ended without an answer says so below its last entry, which
    // is where the next one begins.
    // So does what it was asked from elsewhere, which is out of the conversation.
    let mut notes = unanswered(conversation).peekable();
    let turns: Vec<_> = conversation.turns().collect();
    let mut ends = Vec::new();
    for (at, (_, turn)) in turns.iter().enumerate() {
        let (below, until) = turns
            .get(at + 1)
            .map(|(id, next)| (next.start, *id))
            .unzip();
        let count = ends.len();
        while let Some((id, author, note)) =
            notes.next_if(|(id, ..)| until.is_none_or(|until| *id < until))
        {
            let who = match author.kind {
                AuthorKind::User => "You".to_owned(),
                _ => author.label(),
            };
            let text = format!("{}\n{who} wrote: {}", note.title, note.text);
            ends.push((below, format!("note {id}"), text, Some(author)));
        }
        if ends.len() > count {
            continue;
        }
        let text = match &turn.end {
            Some(TurnEnd::Failed { why, .. }) => format!("The turn failed: {why}"),
            Some(TurnEnd::Stopped { by: Some(by), .. }) => format!("Stopped: {by}."),
            Some(TurnEnd::Stopped { by: None, .. }) => "Stopped.".to_owned(),
            _ => continue,
        };
        ends.push((below, format!("turn {}", turn.index), text, None));
    }
    let mut ends = ends.into_iter().peekable();
    let kept = kept(conversation);
    let kept = kept
        .into_iter()
        .flat_map(|from| conversation.entries().skip(from));
    let kept: BTreeSet<_> = kept.map(|entry| entry.id).collect();
    let entries = ordered_history(conversation, Some(replaced));
    for (at, entry) in entries.iter().enumerate() {
        // A summary is newer than what follows it, so no turn begins there.
        let began = entry.id.filter(|_| entry.summary.is_none());
        while let Some((_, id, text, author)) =
            ends.next_if(|(below, ..)| began.zip(*below).is_some_and(|(id, below)| below <= id))
        {
            all.push(id, RowKind::Notice, &text, None);
            all.sent(author);
        }
        // The stop's notice says it.
        if entry.first && !entry.stop {
            all.kept = !entry.archived && entry.id.is_some_and(|id| kept.contains(&id));
            let next = entries.get(at + 1);
            let next = next.map(|next| (&**next.message, next.facts));
            all.entry(entry.id, entry.message, entry.author, next);
        }
    }
    for (_, id, text, author) in ends {
        all.push(id, RowKind::Notice, &text, None);
        all.sent(author);
    }
    all.push("live".to_owned(), RowKind::Agent, &live.partial, None);
    for (id, author, text) in &live.waiting {
        let by = (author.kind != AuthorKind::User).then(|| author.label());
        all.push(format!("waiting {id}"), RowKind::Waiting, text, by);
        all.sent(Some(author));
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
