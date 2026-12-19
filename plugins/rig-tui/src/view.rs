//! View state, kept apart from the agent core: the shown agent (the
//! harness's [`ShownAgent`]), the input's completion, the pickers and questions
//! waiting to be shown, each transcript pane as plugins read and steer it
//! ([`TranscriptView`]): what is selected, the text lit and
//! where it is scrolled, and the recent notices ([`Notices`]), which a
//! reload keeps in the session's [`PluginData`] for the build it starts.

use std::ops::Range;

use bevy_ecs::message::MessageCursor;
use bevy_ecs::prelude::*;
use bevy_ecs::system::RunSystemOnce;
use bevy_log::warn;
use bevy_reflect::prelude::*;
use ratatui::style::Style;
use rig_core::completion::Message;
use rig_core::conversation;
use rig_core::conversation::CallRef;
use serde::de::IntoDeserializer;
use serde::{Deserialize, Deserializer, Serialize};

use super::complete::CompletionState;
use super::editor::{Editor, MainEditor};
use super::history::PromptHistory;
use super::jsonl::{self, Kept};
use super::keys::KeyPress;
use super::pane::{MainPane, PaneState, TranscriptPane, TranscriptSource};
use super::selection::{ClickStreak, Selection, Surfaces};
use super::transcript::ShownEntries;
use rig_ecs::agent::{Agent, AgentId, Conversation, Notice, NoticeLevel};
use rig_ecs::inbox::Recalled;
use rig_ecs::model::Connection;
use rig_ecs::prelude::{Aside, AsideId, MessageId};
use rig_harness::main_agent::ShownAgent;
use rig_harness::prelude::{ExitReason, PluginData};

/// Notices kept for display, and for the build a reload starts.
const KEPT_NOTICES: usize = 200;

/// The file of the session's [`PluginData`] that keeps the notices shown
/// for the build a reload starts, until it reads them.
const NOTICES_FILE: &str = "tui/notices.jsonl";

/// The file of the session's [`PluginData`] that keeps what was typed and
/// not sent for the build a reload starts.
const DRAFT_FILE: &str = "tui/draft.txt";

/// Whether pasting or dropping local image paths may attach them as `@path`
/// references. Defaults to `true`; set to `false` for remote sessions so local
/// filesystem probing and local clipboard image attachments are disabled.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalAttachments(pub bool);

impl Default for LocalAttachments {
    fn default() -> Self {
        Self(true)
    }
}

/// Keeps each [`Editor`]'s local-attachment policy in sync with
/// [`LocalAttachments`] without triggering editor change detection.
pub(crate) fn sync_local_attachments(
    local: Res<LocalAttachments>,
    mut editors: Query<&mut Editor>,
) {
    for mut editor in &mut editors {
        if editor.local_attachments() != local.0 {
            editor
                .bypass_change_detection()
                .set_local_attachments(local.0);
        }
    }
}

/// Per-tab terminal view state for local tab switching.
///
/// Serializes only `draft`, `cursor`, `selected`, and `top` for handoff.
/// Prompt history, notices, and refused-command state remain in memory per tab
/// (`#[serde(skip)]`) and are never written to disk. Never stores secret
/// picker/question answers or raw `Entity` IDs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewState {
    /// Unsent draft in the main editor (never a question's answer or an
    /// unmodified recalled history entry).
    #[serde(default)]
    pub draft: String,
    /// Byte offset of the cursor in [`Self::draft`].
    #[serde(default)]
    pub cursor: usize,
    /// Selected item on the main transcript pane.
    #[serde(default)]
    pub selected: Option<TranscriptItem>,
    /// Scrolled-up top item and row on the main transcript pane (`None` =
    /// following newest output).
    #[serde(default)]
    pub top: Option<(TranscriptItem, usize)>,
    #[serde(skip)]
    refused: Option<String>,
    #[serde(skip)]
    history: Vec<String>,
    #[serde(skip)]
    notices: Vec<ShownNotice>,
    #[serde(skip)]
    dropped_notices: usize,
}

impl ViewState {
    /// Captures the active tab's view state from `world`, flushing unread
    /// notices and pending dropped prompts into the outgoing tab first so
    /// nothing leaks to the next tab.
    pub fn capture(world: &mut World) -> Self {
        if world.contains_resource::<Messages<Notice>>()
            && world.contains_resource::<Notices>()
            && world.contains_resource::<ShownAgent>()
        {
            let _ = world.run_system_once(collect_notices);
        }
        // A tab switch can happen between two keys, before Update records
        // the outgoing editor's Sent messages. Advance the same cursor now.
        if world.contains_resource::<Messages<crate::history::Sent>>()
            && world.contains_resource::<PromptHistory>()
        {
            let _ = world.run_system_once(crate::history::record);
        }
        let (draft, cursor) = world
            .query_filtered::<&Editor, With<MainEditor>>()
            .single(world)
            .map(|editor| {
                let draft = editor.unsent().to_owned();
                let cursor = if draft == editor.text() {
                    editor.cursor()
                } else {
                    draft.len()
                };
                (draft, cursor)
            })
            .unwrap_or_default();
        let history = world
            .get_resource::<PromptHistory>()
            .map(|h| h.entries.clone())
            .unwrap_or_default();
        let refused = world
            .get_resource::<TuiView>()
            .and_then(|view| view.refused.clone());
        let (notices, dropped_notices) = world
            .get_resource::<Notices>()
            .map_or_else(|| (Vec::new(), 0), |n| (n.shown.clone(), n.dropped));
        let (selected, top) = {
            let mut query = world.query_filtered::<&TranscriptView, With<MainPane>>();
            match query.single(world) {
                Ok(view) => (view.selected.clone(), view.top().cloned()),
                Err(_) => (None, None),
            }
        };
        Self {
            draft,
            cursor,
            selected,
            top,
            refused,
            history,
            notices,
            dropped_notices,
        }
    }

    /// Restores this tab's view state into `world`, replacing the main editor
    /// without recording the previous tab's text into history, resetting
    /// transient completion/input state, restoring history and notices, and
    /// scrolling the main pane.
    pub fn apply(&self, world: &mut World) {
        {
            let mut query = world.query_filtered::<&mut Editor, With<MainEditor>>();
            if let Ok(mut editor) = query.single_mut(world) {
                editor.replace_without_history(&self.draft, self.cursor);
            }
        }
        if let Some(mut view) = world.get_resource_mut::<TuiView>() {
            view.completion = CompletionState::Idle;
            view.pasted = false;
            view.pending.clear();
            view.selection = None;
            view.click_streak = None;
            view.refused = self.refused.clone();
        }
        if let Some(mut history) = world.get_resource_mut::<PromptHistory>() {
            history.entries.clear();
            history.seed(self.history.iter().cloned());
        }
        if world.contains_resource::<Notices>() {
            let read = world
                .get_resource::<Messages<Notice>>()
                .map(|messages| {
                    let mut cursor = MessageCursor::default();
                    cursor.read(messages).for_each(drop);
                    cursor
                })
                .unwrap_or_default();
            if let Some(mut notices) = world.get_resource_mut::<Notices>() {
                notices.shown = self.notices.clone();
                notices.dropped = self.dropped_notices;
                notices.read = read;
            }
        }
        self.apply_transcript(world);
    }

    /// Applies only the saved selection and scroll position. A history page
    /// arriving after the editor became usable must not replace its input.
    pub fn apply_transcript(&self, world: &mut World) {
        let pane = {
            let mut query = world.query_filtered::<(Entity, &mut TranscriptView), With<MainPane>>();
            query.single_mut(world).ok().map(|(pane, mut view)| {
                view.selected = self.selected.clone();
                pane
            })
        };
        if let Some(pane) = pane {
            let (item, row) = self
                .top
                .clone()
                .map_or((None, 0), |(item, row)| (Some(item), row));
            world.trigger(ScrollTo {
                pane,
                item,
                row: ItemRow::Top(row),
            });
        }
    }
}

/// Ask the view to show the agent and send what is typed to it, such as
/// a subagent picked with `/agents`.
#[derive(EntityEvent, Reflect, Clone, Debug)]
#[reflect(Event, Clone, Debug)]
pub struct ShowAgent {
    /// The agent.
    pub entity: Entity,
}

/// The terminal view's state. Never saved and never read by the core.
#[derive(Resource, Default)]
pub(crate) struct TuiView {
    /// Completion popup or dismissal state for the main editor.
    pub(crate) completion: CompletionState,
    /// Text was pasted into the main input since the completion last
    /// followed it: the word the paste ends in opens no list.
    pub(crate) pasted: bool,
    /// The pickers and questions to show, in the order they came; the
    /// first is shown over the transcript and takes the keys.
    pub(crate) queue: Vec<Entity>,
    /// The keys pressed so far of a binding of several.
    pub(crate) pending: Vec<KeyPress>,
    /// A refused command put back in the input: sent again unchanged, it
    /// goes to the model as a message. Forgotten once the input changes.
    pub(crate) refused: Option<String>,
    /// The open questions shown beside the work, oldest first; the first
    /// is shown.
    pub(crate) inline: Vec<Entity>,
    /// What the mouse dragged over, until the next click, key or scroll.
    pub(crate) selection: Option<Selection>,
    pub(crate) click_streak: Option<ClickStreak>,
    /// The last painted surfaces, used to identify where a press landed.
    pub(crate) surfaces: Surfaces,
}

/// An item of a transcript, as plugins name it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TranscriptItem {
    /// A message, by id.
    Message(MessageId),
    /// A tool call, by its place.
    Call(CallItem),
    /// An aside a look draws, such as a plugin's
    /// [`Note`](rig_harness::rig_core::conversation::Note), by its id
    /// ([`RenderBatch::asides_mut`](crate::RenderBatch::asides_mut)).
    Aside(AsideId),
    /// A notice the view shows, by its number: 0 for the first the session
    /// showed, those dropped since counted.
    Notice(usize),
    /// A content block of a message, an image, audio, a video or a
    /// document, by the message's id and the block's place in it
    /// ([`ContentRender`](crate::ContentRender)).
    Content(MessageId, usize),
    /// The rows a named decoration drew under a call, by the call's place
    /// and the decoration's name
    /// ([`RenderOutput::decorate`](crate::RenderOutput::decorate)),
    /// inside the call's rows. Selecting moves past it.
    Decoration(CallItem, String),
}

/// Where a tool call of the transcript is, as its items name it: a reply's
/// call by its place, which a reply that repeats a provider's call id does
/// not share; a call still streaming in, which has none yet, by its
/// position among the streaming reply's calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CallItem {
    /// A call of a reply of the shown conversation.
    Reply(CallRef),
    /// A call of the reply streaming in.
    Streaming(usize),
}

/// A transcript pane's view, as plugins read and steer it: on each
/// [`TranscriptPane`] (the default screen's is the
/// [`MainPane`](crate::MainPane)). A change to it draws the
/// pane again.
///
/// ```no_run
/// use rig_harness::prelude::*;
/// use rig_tui::ratatui::style::{Style, Stylize};
/// use rig_tui::{Highlight, ItemRow, MainPane, ScrollTo, TranscriptItem, TranscriptView};
///
/// /// Lights a search's matches and shows the first in the message `hit`.
/// fn show_match(
///     hit: MessageId,
///     mut panes: Query<(Entity, &mut TranscriptView), With<MainPane>>,
///     mut commands: Commands,
/// ) {
///     let Ok((pane, mut view)) = panes.single_mut() else { return };
///     let style = Style::new().on_yellow();
///     let flaky = Highlight { text: "flaky".into(), style, ..Highlight::default() };
///     view.highlights = vec![flaky];
///     commands.trigger(ScrollTo { pane, item: Some(TranscriptItem::Message(hit)), row: ItemRow::Lit(0) });
/// }
/// ```
#[derive(Component, Clone, Debug, Default)]
pub struct TranscriptView {
    /// The item the user selected, drawn marked.
    pub selected: Option<TranscriptItem>,
    /// Text lit where the transcript draws it, such as a search's
    /// matches; text a wrap splits across two rows is lit on both.
    pub highlights: Vec<Highlight>,
    /// Labels drawn inside replies' text, such as a seam where a plugin
    /// joined two replies. Never saved, never sent to a model.
    pub marks: Vec<TextMark>,
    /// The item and the row of it at the top while the view is scrolled
    /// up; `None` while it follows the newest output.
    top: Option<(TranscriptItem, usize)>,
    /// The transcript's width at the last frame.
    width: Option<u16>,
}

/// The notices the view shows, oldest first, those an earlier build of
/// the session showed included: each drawn in the transcript of the agent
/// it is about ([`ShownNotice::slot`]), and one about every agent where it
/// was written. [`TranscriptItem::Notice`] names one by its number: its
/// index here plus the older ones dropped.
#[derive(Resource, Default)]
pub(crate) struct Notices {
    shown: Vec<ShownNotice>,
    dropped: usize,
    /// The notices collected, shared by each run of [`collect_notices`].
    read: MessageCursor<Notice>,
}

/// Whose text a [`TextMark`] is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MarkIn {
    /// Text block `block` (its index among the content) of an assistant
    /// message.
    Message {
        /// The message.
        id: MessageId,
        /// The text block's index among the message's content: not always
        /// 0, as reasoning comes first when there is any.
        block: usize,
    },
    /// The reply a model call is streaming (its `Partial` text), by the
    /// call's entity.
    Streaming(Entity),
}

/// A short label the transcript draws inside a reply's text, before byte
/// `at` of it, markdown kept on both sides: a mark past the end goes at
/// the end, one inside a character goes before it.
///
/// ```
/// use rig_tui::ratatui::style::{Style, Stylize};
/// use rig_tui::{MarkIn, TextMark, TranscriptView};
///
/// fn mark_seam(view: &mut TranscriptView, call: bevy_ecs::entity::Entity, so_far: &str) {
///     view.marks.push(TextMark {
///         r#in: MarkIn::Streaming(call),
///         at: so_far.len(),
///         label: " ⟳ continued ".into(),
///         style: Style::new().dim(),
///     });
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextMark {
    /// Whose text it is in.
    pub r#in: MarkIn,
    /// The byte of the text it goes before.
    pub at: usize,
    /// What it shows.
    pub label: String,
    /// Its style.
    pub style: Style,
}

/// Text to light in the transcript: wherever its `text` is drawn, or
/// only its `spans`. Where matches of two highlights overlap, the one
/// placed first in [`TranscriptView::highlights`] lights them and the
/// other's match there is not lit, so a highlight placed first, in a style
/// of its own, sets its text apart from the rest's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Highlight {
    /// The text.
    pub text: String,
    /// The style laid over it.
    pub style: Style,
    /// Whether its case must match too; else it is matched without regard
    /// to case.
    pub match_case: bool,
    /// The matches a plugin found itself, such as a regular expression's,
    /// each lit and counted as a match of `text` is; with any, `text` is
    /// not sought. A span the transcript does not draw is not lit.
    pub spans: Vec<LineSpan>,
}

/// A match a plugin found in a line of the transcript, as
/// [`DrawnTranscript::lines`] gives them, to light with a [`Highlight`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LineSpan {
    /// The item whose lines `line` counts, from its first; `None` counts
    /// the whole transcript's, for rows of no item.
    pub item: Option<TranscriptItem>,
    /// The line, by its index among the item's
    /// [`lines`](DrawnTranscript::lines), counted from the one at the
    /// first of its [`rows_of`](DrawnTranscript::rows_of).
    pub line: usize,
    /// Its bytes in the line's text; a match a wrap split is lit on each
    /// of its rows and counted in the row it starts in.
    pub bytes: Range<usize>,
}

/// Scrolls the transcript pane `pane` so that `row` of `item` is shown;
/// `item: None` follows the newest output again. An item not drawn leaves
/// the pane where it is. Its [`TranscriptView::top`] reads where it is.
/// To show another agent in the main pane, trigger [`ShowAgent`] first.
#[derive(Event, Clone, Debug)]
pub struct ScrollTo {
    /// The pane ([`TranscriptPane`]).
    pub pane: Entity,
    /// The item to show, or `None` for the newest output.
    pub item: Option<TranscriptItem>,
    /// Which row of the item to show, and where.
    pub row: ItemRow,
}

/// A row of a [`TranscriptItem`] to scroll to, counted in the rows the
/// view draws, which the view works out, wrapping included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemRow {
    /// This row of the item, put at the top as far as the transcript
    /// reaches, as [`TranscriptView::top`] reads it back.
    Top(usize),
    /// The item's first row, put at the top when it is not on screen.
    Reveal,
    /// The row of the item's match `n` (from 0) of the
    /// [`TranscriptView::highlights`], counted top to bottom in the rows
    /// drawn, put at the top when it is not on screen. With fewer matches
    /// drawn, the item is revealed.
    Lit(usize),
}

/// The transcript as the view drew it at its last frame: every row laid
/// out, on screen or not, as drawn (wrapped, as its render systems drew it),
/// with the items they belong to and the matches the view lit in each. A
/// plugin counts and scrolls over this, not over the source text.
/// [`TranscriptLayout`](crate::TranscriptLayout) lays one out without
/// drawing it, for any agent; a plugin's test, with no terminal to draw,
/// inserts such a one as this resource.
///
/// It costs nothing until a plugin adds it to a pane. From then on, each
/// frame that lays out the pane, in
/// [`TuiSystems::Layout`](crate::TuiSystems::Layout), copies the text of
/// every row of it, and with [`TranscriptView::highlights`] set counts
/// their matches in each, so its work and memory grow with the
/// transcript; a streaming reply draws at most about 30 frames a second.
/// Frames that draw the same rows leave it unchanged, so
/// `Ref::is_changed` says what is drawn changed.
///
/// ```no_run
/// use rig_harness::prelude::*;
/// use rig_tui::{DrawnTranscript, ItemRow, ScrollTo, TranscriptItem};
///
/// /// Shows the first item with a lit match, by its first one.
/// fn first_match(panes: Query<(Entity, Ref<DrawnTranscript>)>, mut commands: Commands) {
///     for (pane, drawn) in panes.iter().filter(|(_, drawn)| drawn.is_changed()) {
///         let mut lit = drawn.items().iter().filter(|(item, _)| drawn.lit_in(item) > 0);
///         if let Some((item, _)) = lit.next() {
///             commands.trigger(ScrollTo { pane, item: Some(item.clone()), row: ItemRow::Lit(0) });
///         }
///     }
/// }
/// ```
#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawnTranscript {
    agent: Option<Entity>,
    area: ratatui::layout::Rect,
    rows: Vec<DrawnRow>,
    items: Vec<(TranscriptItem, Range<usize>)>,
    on_screen: Range<usize>,
}

/// A row of the [`DrawnTranscript`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawnRow {
    /// Its text, as drawn.
    pub text: String,
    /// How it continues the row before it, when the view wrapped one
    /// line into both; [`DrawnTranscript::lines`] rejoins them.
    pub continues: Option<RowWrap>,
    /// How many matches of each highlight the view lit starting in it,
    /// by its index in [`TranscriptView::highlights`] (where two overlap,
    /// the one placed first lit it); a match a wrap splits counts in the
    /// row it starts in. Empty with no highlights.
    pub lit: Vec<usize>,
}

/// A line of a [`DrawnTranscript`] as it was before the view wrapped it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawnLine {
    /// Its rows in the transcript.
    pub rows: Range<usize>,
    /// Its text: its rows rejoined, as each one's [`RowWrap`] says.
    pub text: String,
    /// Where each of its rows starts in `text`, by byte; the blanks a wrap
    /// dropped end the row before.
    pub starts: Vec<usize>,
}

/// Restores wrap gaps and leaves out the synthetic continuation indent.
pub(crate) fn join_rows<'a>(
    rows: Range<usize>,
    source: impl Iterator<Item = (impl AsRef<str>, Option<&'a RowWrap>)>,
) -> DrawnLine {
    let mut text = String::new();
    let mut starts = Vec::with_capacity(rows.len());
    for (row, joint) in source {
        let (gap, content) = unwrapped_row(row.as_ref(), joint);
        text.push_str(gap);
        starts.push(text.len());
        text.push_str(content);
    }
    DrawnLine { rows, text, starts }
}

/// The dropped gap before `row` and its content without hanging indent.
pub(crate) fn unwrapped_row<'a>(row: &'a str, joint: Option<&'a RowWrap>) -> (&'a str, &'a str) {
    joint.map_or(("", row), |joint| {
        (joint.gap.as_str(), row.get(joint.indent..).unwrap_or(row))
    })
}

impl DrawnLine {
    /// The row of the transcript byte `at` of its text is drawn in.
    pub fn row_at(&self, at: usize) -> usize {
        let before = self.starts.partition_point(|&start| start <= at);
        self.rows.start + before.saturating_sub(1)
    }
}

/// How a [`DrawnRow`] continues the row before it, the view having
/// wrapped one line into both.
pub use rig_markdown::wrap::RowWrap;

impl DrawnRow {
    /// How many matches of every highlight the view lit in it.
    pub fn lit_total(&self) -> usize {
        self.lit.iter().sum()
    }
}

impl DrawnTranscript {
    /// The transcript `agent`'s `rows` make, `items` among them, with
    /// `on_screen` on screen.
    pub(crate) fn new(
        agent: Option<Entity>,
        rows: Vec<DrawnRow>,
        items: Vec<(TranscriptItem, Range<usize>)>,
        on_screen: Range<usize>,
    ) -> Self {
        Self {
            agent,
            area: ratatui::layout::Rect::default(),
            rows,
            items,
            on_screen,
        }
    }

    /// The same transcript, its rows on screen drawn in `area`.
    pub(crate) fn at(mut self, area: ratatui::layout::Rect) -> Self {
        self.area = area;
        self
    }

    /// The agent whose transcript it is; `None` for a conversation no
    /// agent holds, or with no agent shown, when the pane draws the
    /// notices about every agent.
    pub fn agent(&self) -> Option<Entity> {
        self.agent
    }

    /// Where its rows on screen are drawn: the first at the top; empty in
    /// one laid out without drawing it.
    pub fn area(&self) -> ratatui::layout::Rect {
        self.area
    }

    /// Its rows, top to bottom.
    pub fn rows(&self) -> &[DrawnRow] {
        &self.rows
    }

    /// Its lines as they were before the view wrapped them, top to
    /// bottom, each with its rows. Text a wrap split across two rows is
    /// whole here, for a search or a copy.
    pub fn lines(&self) -> impl Iterator<Item = DrawnLine> + '_ {
        let mut start = 0;
        let lines = self.rows.chunk_by(|_, next| next.continues.is_some());
        lines.map(move |rows| {
            let range = start..start + rows.len();
            start = range.end;
            join_rows(
                range,
                rows.iter().map(|row| (&row.text, row.continues.as_ref())),
            )
        })
    }

    /// Each item's rows, top to bottom by first row. An item's rows hold
    /// those of the items drawn inside it: a message's, its calls and the
    /// notices and notes written inside it. Rows of no item, such as the
    /// reply streaming in, are in none.
    pub fn items(&self) -> &[(TranscriptItem, Range<usize>)] {
        &self.items
    }

    /// The rows of `item`, or `None` when it is not drawn.
    pub fn rows_of(&self, item: &TranscriptItem) -> Option<Range<usize>> {
        let found = self.items.iter().find(|(drawn, _)| drawn == item);
        found.map(|(_, rows)| rows.clone())
    }

    /// The innermost item `row` belongs to, such as a call rather than
    /// its message, or a decoration's rows rather than their call.
    pub fn item_at(&self, row: usize) -> Option<&TranscriptItem> {
        let holding = self.items.iter().filter(|(_, rows)| rows.contains(&row));
        holding
            .max_by_key(|(_, rows)| rows.start)
            .map(|(item, _)| item)
    }

    /// How many matches of every highlight the view lit in `item`'s rows:
    /// `n` in [`ItemRow::Lit`] counts these, so it finds a row for each `n`
    /// below this.
    pub fn lit_in(&self, item: &TranscriptItem) -> usize {
        let rows = self.rows_of(item).unwrap_or_default();
        let rows = self.rows.get(rows).unwrap_or_default();
        rows.iter().map(DrawnRow::lit_total).sum()
    }

    /// The rows on screen; none in one laid out without drawing it.
    pub fn on_screen(&self) -> Range<usize> {
        self.on_screen.clone()
    }
}

/// A notice placed in a transcript.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ShownNotice {
    /// The agent it is about, or `None` for every agent.
    pub agent: Option<AgentId>,
    /// Where it was written in its agent's transcript (the one shown, for
    /// a notice about every agent); `None` before that agent had a
    /// message, or with no agent shown.
    at: Option<Anchor>,
    /// Whether it informs, warns or reports a failure, saved as its word.
    #[serde(deserialize_with = "level_word")]
    pub level: NoticeLevel,
    /// The text.
    pub text: String,
}

/// Where a notice was written: after the first `items` content items of
/// message `message` of `agent`'s conversation, which it stays after as
/// messages are added, merged or spliced.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Anchor {
    agent: AgentId,
    message: MessageId,
    items: usize,
}

/// Where a notice or a note is drawn in an agent's transcript, by the
/// index of a message in its [`Conversation`]. Those in the same slot are
/// drawn in the order they came.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TranscriptSlot {
    /// Before the first message.
    Top,
    /// After this message.
    After(usize),
    /// Inside this message, before this content item.
    Inside(usize, usize),
}

impl TranscriptSlot {
    /// Where `aside` is drawn in `conversation`: after the entry it
    /// follows while that is there, else after the first item of the entry
    /// that stands for it now, such as the summary of a compaction that
    /// took it out.
    pub(crate) fn of_aside(
        aside: &Aside,
        conversation: &conversation::Conversation,
        shown: Option<&ShownEntries<'_>>,
    ) -> Self {
        let Some(after) = aside.after else {
            return Self::Top;
        };
        let index = match shown {
            Some(entries) => entries.of_id(after),
            None => conversation.index_of(after),
        };
        if let Some(index) = index {
            return Self::After(index);
        }
        let Some(last) = conversation.messages().len().checked_sub(1) else {
            return Self::Top;
        };
        let standing = conversation.start_of(after).min(last);
        let index = shown
            .and_then(|entries| entries.of_live(standing))
            .unwrap_or(standing);
        Self::after_items(index, 1, items(conversation, standing))
    }

    fn after_items(index: usize, at: usize, total: usize) -> Self {
        if at < total {
            Self::Inside(index, at)
        } else {
            Self::After(index)
        }
    }
}

impl ShownNotice {
    /// Where it is drawn in the transcript of the agent `id` with
    /// `conversation`, or `None` when it is no part of it: it is about
    /// another agent, or about every agent and was written in another's.
    /// One whose message is gone goes where that message was.
    pub(crate) fn slot(
        &self,
        id: &AgentId,
        conversation: &conversation::Conversation,
        shown: &ShownEntries<'_>,
    ) -> Option<TranscriptSlot> {
        if self.agent.as_ref().is_some_and(|agent| agent != id) {
            return None;
        }
        let Some(at) = &self.at else {
            return Some(TranscriptSlot::Top);
        };
        if &at.agent != id {
            return None;
        }
        if let Some(index) = shown.of_id(at.message) {
            let total = message_items(shown.ordered.get(index)?.message);
            return Some(TranscriptSlot::after_items(index, at.items, total));
        }
        Some(match conversation.start_of(at.message).checked_sub(1) {
            Some(index) => TranscriptSlot::After(shown.of_live(index)?),
            None => TranscriptSlot::Top,
        })
    }
}

/// The content items of message `index`.
fn items(conversation: &conversation::Conversation, index: usize) -> usize {
    conversation
        .messages()
        .get(index)
        .map_or(0, |message| message_items(message))
}

/// The content items of `message`.
fn message_items(message: &Message) -> usize {
    match message {
        Message::User { content } => content.len(),
        Message::Assistant(assistant) => assistant.content.len(),
        Message::System { .. } => 0,
    }
}

/// The end of `id`'s conversation, where a notice written now goes.
fn anchor(id: &AgentId, conversation: &conversation::Conversation) -> Option<Anchor> {
    let last = conversation.messages().len().checked_sub(1)?;
    Some(Anchor {
        agent: id.clone(),
        message: conversation.id(last)?,
        items: items(conversation, last),
    })
}

/// A [`NoticeLevel`] read only from its word, as it is saved.
fn level_word<'de, D: Deserializer<'de>>(input: D) -> Result<NoticeLevel, D::Error> {
    NoticeLevel::deserialize(String::deserialize(input)?.into_deserializer())
}

impl TranscriptView {
    /// The item and its row at the top while the view is scrolled up;
    /// `None` while it follows the newest output.
    pub fn top(&self) -> Option<&(TranscriptItem, usize)> {
        self.top.as_ref()
    }

    /// The pane's width in columns at the last frame laid out; `None`
    /// before one, as in a run without the terminal. The view is changed
    /// when it or [`top`](Self::top) changes, in
    /// [`TuiSystems::Layout`](crate::TuiSystems::Layout), so `is_changed`
    /// on it says so.
    pub fn width(&self) -> Option<u16> {
        self.width
    }

    /// Mark the view changed only when the placement changed.
    pub(crate) fn place(mut view: Mut<Self>, top: Option<(TranscriptItem, usize)>, width: u16) {
        if view.top != top || view.width != Some(width) {
            view.top = top;
            view.width = Some(width);
        }
    }
}

impl Notices {
    /// The notices, oldest first, each with its number.
    pub(crate) fn numbered(&self) -> impl Iterator<Item = (usize, &ShownNotice)> {
        let numbers = self.dropped..;
        numbers.zip(&self.shown)
    }

    /// Drops the notices `restored` matches. Only for Startup, before a
    /// [`TranscriptItem::Notice`] names one by its number.
    pub(crate) fn forget(&mut self, restored: impl Fn(&ShownNotice) -> bool) {
        self.shown.retain(|notice| !restored(notice));
    }

    /// Keeps `notice` for display, dropping the oldest past
    /// [`KEPT_NOTICES`].
    fn keep(&mut self, notice: ShownNotice) {
        self.shown.push(notice);
        let excess = self.shown.len().saturating_sub(KEPT_NOTICES);
        self.shown.drain(..excess);
        self.dropped += excess;
    }
}

/// Reads back the notices the build before a reload kept, once: a run
/// started any other way shows none of another run's.
pub(crate) fn load_notices(data: Option<Res<PluginData>>, mut notices: ResMut<Notices>) {
    let Some(data) = data else {
        return;
    };
    notices.shown = jsonl::tail(&Kept(data.session.clone(), NOTICES_FILE), KEPT_NOTICES);
    data.session.remove_file(NOTICES_FILE).ok();
}

/// Keeps the notices shown for the build a reload starts.
pub(crate) fn keep_notices(
    reason: Option<Res<ExitReason>>,
    data: Option<Res<PluginData>>,
    notices: Res<Notices>,
) {
    let (Some(reason), Some(data)) = (reason, data) else {
        return;
    };
    if *reason != ExitReason::Reload || notices.shown.is_empty() {
        return;
    }
    if let Err(failure) = jsonl::write(&Kept(data.session.clone(), NOTICES_FILE), &notices.shown) {
        warn!("could not keep the notices for the next build: {failure}");
    }
}

/// Keeps what was typed and not sent for the build a reload starts, such
/// as a command typed during the rebuild that only the new build knows.
/// While a question is answered in the input, what was typed before it.
pub(crate) fn keep_draft(
    reason: Option<Res<ExitReason>>,
    data: Option<Res<PluginData>>,
    input: Query<&Editor, With<MainEditor>>,
) {
    let (Some(reason), Some(data)) = (reason, data) else {
        return;
    };
    let text = input.single().ok().map(Editor::unsent).unwrap_or_default();
    if *reason != ExitReason::Reload || text.is_empty() {
        return;
    }
    if let Err(failure) = data.session.write_file(DRAFT_FILE, text.as_bytes()) {
        warn!("could not keep the input for the next build: {failure}");
    }
}

/// Puts back in the input what the build before a reload kept.
pub(crate) fn load_draft(
    data: Option<Res<PluginData>>,
    mut input: Query<&mut Editor, With<MainEditor>>,
) {
    let (Some(data), Ok(mut input)) = (data, input.single_mut()) else {
        return;
    };
    if let Ok(text) = data.session.read_file(DRAFT_FILE) {
        data.session.remove_file(DRAFT_FILE).ok();
        input.set(String::from_utf8_lossy(&text).into_owned());
    }
}

/// Shows the agent a [`ShowAgent`] names: the panes of the shown agent follow
/// its newest output.
pub(crate) fn on_focus(
    focus: On<ShowAgent>,
    agents: Query<(), With<Agent>>,
    mut shown: ResMut<ShownAgent>,
    mut view: ResMut<TuiView>,
    mut panes: Query<(&TranscriptPane, &mut PaneState)>,
) {
    if !agents.contains(focus.entity) || shown.0 == Some(focus.entity) {
        return;
    }
    shown.0 = Some(focus.entity);
    let following = panes
        .iter_mut()
        .filter(|(pane, _)| matches!(pane.source, TranscriptSource::Shown));
    for (_, mut state) in following {
        state.scroll.follow();
    }
    view.completion.close();
}

/// Scrolls the pane a [`ScrollTo`] names to its item, which the next frame
/// finds.
pub(crate) fn on_scroll_to(scroll: On<ScrollTo>, mut panes: Query<&mut PaneState>) {
    let Ok(mut state) = panes.get_mut(scroll.pane) else {
        return;
    };
    match &scroll.item {
        Some(item) => state.scroll.to(item.clone(), scroll.row),
        None => state.scroll.follow(),
    }
}

/// Keeps the latest notices for display, each placed where its agent's
/// conversation ended when it arrived. One about an agent gone before it
/// is read, such as a helper retired in the pass its model call failed,
/// has no transcript left to be drawn in, and is not taken for one about
/// every agent. It runs after the agent loop and again on exit, after the
/// session log's last write, whose failure it keeps too.
pub(crate) fn collect_notices(
    notices: Res<Messages<Notice>>,
    agents: Query<(&AgentId, &Conversation)>,
    shown: Res<ShownAgent>,
    mut kept: ResMut<Notices>,
) {
    if kept.read.is_empty(&notices) {
        return;
    }
    let mut read = std::mem::take(&mut kept.read);
    for notice in read.read(&notices) {
        let Ok(about) = notice.agent.map(|agent| agents.get(agent)).transpose() else {
            continue;
        };
        let written = about.or_else(|| shown.0.and_then(|agent| agents.get(agent).ok()));
        kept.keep(ShownNotice {
            agent: about.map(|(id, _)| id.clone()),
            at: written.and_then(|(id, conversation)| anchor(id, conversation)),
            level: notice.level,
            text: notice.text.clone(),
        });
    }
    kept.read = read;
}

/// What the view says of a message it puts back in the input.
const BACK: &str = "Your message is back in the input: press Enter to send it again.";

/// What the view says of a refused command: why, and that Enter sends it
/// to the model, when the agent has one connected to send it to.
pub(crate) fn refused_notice(why: &str, connected: bool) -> String {
    if connected {
        format!("{why} Enter sends it to the model as it is.")
    } else {
        why.to_owned()
    }
}

/// Puts what was typed and not sent back in the input, before what is
/// typed there now, and says so, or why a refused command was. What comes back
/// to an agent not shown waits until it is, and all of it while a question
/// is answered in the input.
pub(crate) fn recall_messages(
    mut recalled: MessageReader<Recalled>,
    mut waiting: Local<Vec<Recalled>>,
    agents: Query<(&AgentId, &Conversation, Has<Connection>)>,
    shown: Res<ShownAgent>,
    (mut view, mut notices): (ResMut<TuiView>, ResMut<Notices>),
    mut input: Query<&mut Editor, With<MainEditor>>,
) {
    waiting.extend(recalled.read().cloned());
    waiting.retain(|recalled| agents.contains(recalled.agent));
    let Ok(mut input) = input.single_mut() else {
        return;
    };
    if waiting.is_empty() || input.answering().is_some() {
        return;
    }
    let Some(agent) = shown.0 else { return };
    let Ok((id, conversation, connected)) = agents.get(agent) else {
        return;
    };
    let mut back = Vec::new();
    for recalled in waiting.extract_if(.., |message| message.agent == agent) {
        let (level, text) = match &recalled.why {
            Some(why) => {
                view.refused = Some(recalled.text.clone());
                (NoticeLevel::Error, refused_notice(why, connected))
            }
            None => (NoticeLevel::Info, BACK.to_owned()),
        };
        notices.keep(ShownNotice {
            agent: Some(id.clone()),
            at: anchor(id, conversation),
            level,
            text,
        });
        back.push(recalled.text);
    }
    if back.is_empty() {
        return;
    }
    let typed = input.take();
    if !typed.trim().is_empty() {
        back.push(typed);
    }
    input.set(back.join("\n\n"));
}

#[cfg(test)]
mod tests;
