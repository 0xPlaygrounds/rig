//! The frame: when one is due ([`needs_redraw`]), where each panel goes
//! ([`layout`]), how a transcript is laid out and lit
//! ([`TranscriptLayout`]), and the compositor that copies every panel's
//! canvas to the terminal under the view's overlays ([`render`]).

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::time::{Duration, Instant};

use bevy_ecs::change_detection::Tick;
use bevy_ecs::entity_disabling::Disabled;
use bevy_ecs::prelude::*;
use bevy_ecs::query::{Allow, SpawnDetails};
use bevy_ecs::schedule::ScheduleLabel;
use bevy_ecs::system::{SystemChangeTick, SystemParam};
use crossterm::cursor::MoveTo;
use crossterm::event::KeyCode;
use ratatui::Frame;
use ratatui::backend::Backend;
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, List, ListState, Padding, Paragraph};
use unicode_width::UnicodeWidthStr;

use super::complete::Completion;
use super::editor::{Caret, Editor};
use super::hints::KeyHint;
use super::input::InputContext;
use super::keys::KeyFocus;
use super::pane::{PaneState, TranscriptPane};
use super::panel::{
    self, PanelCanvas, Placement, RedrawArea, RequestRedraw, TerminalSize, TuiPanel,
};
use super::pick::{
    ChoiceAction, Choices, InlineStrip, Item, Listing, PickerInput, Row, detail_column,
};
use super::renderers::{
    CallState, LookLine, RenderKey, Renderers, ToolRender, UNNAMED_HOLD, reasoning_lines,
};
use super::selection::{Selection, SurfaceId, Surfaces};
use super::status::{AppStatus, StatusItems, StatusLine};
use super::terminal::{CopyToClipboard, ExternalScreen, ExternalScreenSize, Tui, TuiTestScreen};
use super::theme::Theme;
use super::transcript::{
    Annotation, CallFacts, CallTree, Look, Part, Replaced, ShownEntries, Stops, Transcript,
    live_call, notice_lines, on_band, plain_lines,
};
use super::view::{
    CallItem, DrawnRow, DrawnTranscript, Highlight, MarkIn, Notices, RowWrap, TranscriptItem,
    TranscriptSlot, TranscriptView, TuiView, unwrapped_row,
};
use super::wrap::wrap_all;
use rig_core::conversation;
use rig_core::conversation::CallRef;
use rig_ecs::agent::{ActiveTurn, AgentId, Calls, Conversation, Partial};
use rig_ecs::fork::ForkedFrom;
use rig_ecs::inbox::{DeliveryMode, Incoming};
use rig_ecs::stage::{Effect, ForAgent, Holds, Outcome, Settled, Started, SupersededBy};
use rig_ecs::tasks::Wake;
use rig_ecs::tools::{InReply, ToolRequest};
use rig_ecs::turn::{ModelRequest, SentTo};
use rig_harness::main_agent::ShownAgent;
use rig_harness::pick::{PickPreview, Picker, TickBox};
use rig_harness::prelude::{CallOutput, ToolProgress};

/// Most items the completion list shows at once.
const COMPLETION_ROWS: usize = 8;

/// The shortest time between two frames drawn only for a streaming
/// reply's new text: the loop's own limit of 60 frames a second would lay
/// the whole reply out again for every few tokens.
const STREAM_FRAME: Duration = Duration::from_millis(33);

/// When [`needs_redraw`] last drew, and whether streamed text waits to be
/// drawn.
#[derive(Default)]
pub(crate) struct Paced {
    drawn: Option<Instant>,
    waiting: bool,
}

/// Whether anything drawn changed since the last frame; the parameters
/// are the list. A streaming reply alone draws at most every
/// [`STREAM_FRAME`]; its waiting text is drawn by one of the frames the
/// kernel runs after the wake that brought it ([`Wake`](rig_ecs::tasks::Wake)).
pub(crate) fn needs_redraw(
    (view, notices, facts): (Res<TuiView>, Res<Notices>, Res<CallFacts>),
    (focus, shown, screen): (Res<KeyFocus>, Res<ShownAgent>, Res<TerminalSize>),
    changed: Query<
        (),
        Or<(
            Changed<Conversation>,
            Changed<ForkedFrom>,
            Changed<Replaced>,
            Changed<ActiveTurn>,
            Changed<Calls>,
            Changed<StatusItems>,
            Changed<TuiPanel>,
            Changed<KeyHint>,
        )>,
    >,
    widgets: Query<
        (),
        Or<(
            Changed<TranscriptPane>,
            Changed<TranscriptView>,
            Changed<PaneState>,
            Changed<Editor>,
            Changed<StatusLine>,
            Changed<PickerInput>,
            Changed<PickPreview>,
            Changed<Picker>,
        )>,
    >,
    partials: Query<(), Changed<Partial>>,
    messages: Query<(), (With<Incoming>, Or<(Added<Started>, Added<Outcome>)>)>,
    calls: Query<
        (),
        (
            With<ToolRequest>,
            Or<(
                Added<Started>,
                Added<Outcome>,
                Changed<Holds>,
                Changed<ToolProgress>,
            )>,
        ),
    >,
    (app_status, hidden, test, external): (
        Option<Res<AppStatus>>,
        Option<Res<crate::status::StatusSettings>>,
        Option<Res<TuiTestScreen>>,
        Option<Res<ExternalScreenSize>>,
    ),
    (mut requests, mut repaints): (MessageReader<RequestRedraw>, MessageReader<RedrawArea>),
    revision: Res<crate::RenderRevision>,
    mut paced: Local<Paced>,
) -> bool {
    // Both readers are drained, so neither redraws again for the same change.
    let requested = requests.read().count() + repaints.read().count() > 0;
    let changed = requested
        || revision.is_changed()
        || view.is_changed()
        || notices.is_changed()
        || facts.is_changed()
        || shown.is_changed()
        || !widgets.is_empty()
        || focus.is_changed()
        || screen.is_changed()
        || app_status.is_some_and(|status| status.is_changed())
        || hidden.is_some_and(|hidden| hidden.is_changed())
        || test.is_some_and(|test| test.is_changed())
        || external.is_some_and(|external| external.is_changed())
        || !changed.is_empty()
        || !messages.is_empty()
        || !calls.is_empty();
    paced.waiting |= !partials.is_empty();
    let now = Instant::now();
    let next = paced.drawn.map(|drawn| drawn + STREAM_FRAME);
    if changed || (paced.waiting && next.is_none_or(|next| now >= next)) {
        paced.drawn = Some(now);
        paced.waiting = false;
        return true;
    }
    false
}

/// Redraws once something drawn went away.
pub(crate) fn redraw_on_remove(
    _: On<
        Remove<(
            TuiPanel,
            ForkedFrom,
            StatusItems,
            Holds,
            ToolProgress,
            TranscriptPane,
            Editor,
            PickerInput,
            KeyHint,
        )>,
    >,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    redraw.write(RequestRedraw);
}

/// Redraws when a [`KeyHint`] is disabled at runtime.
pub(crate) fn redraw_on_hint_disabled(
    event: On<Add<Disabled>>,
    hints: Query<(), (With<KeyHint>, Allow<Disabled>)>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    if hints.contains(event.entity) {
        redraw.write(RequestRedraw);
    }
}

/// Redraws when a [`KeyHint`] is re-enabled at runtime.
pub(crate) fn redraw_on_hint_enabled(
    event: On<Remove<Disabled>>,
    hints: Query<(), (With<KeyHint>, Allow<Disabled>)>,
    mut redraw: MessageWriter<RequestRedraw>,
) {
    if hints.contains(event.entity) {
        redraw.write(RequestRedraw);
    }
}

/// Whether [`layout`] laid out a frame that [`render`] did not draw yet.
#[derive(Resource, Default)]
pub(crate) struct FrameLayout {
    due: bool,
    /// The area of the picker shown with a preview, the screen: its list
    /// at the left and its preview at the right, over its keys row.
    picker: Option<Rect>,
}

/// Whether [`layout`] laid out a frame that is not drawn yet: the
/// condition of [`TuiSystems::Draw`](super::TuiSystems::Draw) and
/// [`render`].
pub(crate) fn frame_due(frame: Res<FrameLayout>) -> bool {
    frame.due
}

/// The view's layout of a frame: the panels ([`layout`]), then the panes
/// in what they leave, each scroll placed
/// ([`lay_out_panes`](crate::pane::lay_out_panes)). Run in
/// [`TuiSystems::Layout`](crate::TuiSystems::Layout) ([`lay_out_frame`]),
/// and again after [`TuiSystems::Fit`](crate::TuiSystems::Fit) when a
/// panel changed there ([`lay_out_fitted`]).
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LayOut;

/// When [`lay_out_frame`] last ran [`LayOut`].
#[derive(Resource, Default)]
pub(crate) struct LaidOutAt(Option<Tick>);

/// Lays out the frame ([`LayOut`]), in
/// [`TuiSystems::Layout`](crate::TuiSystems::Layout).
pub(crate) fn lay_out_frame(world: &mut World) {
    if world.try_run_schedule(LayOut).is_ok() {
        let now = world.change_tick();
        world.insert_resource(LaidOutAt(Some(now)));
    }
}

/// Lays out the frame again when a panel was spawned or changed since
/// [`lay_out_frame`], in [`TuiSystems::Fit`](crate::TuiSystems::Fit), so
/// a panel fitted to a pane's scroll is drawn in the frame that placed it.
pub(crate) fn lay_out_fitted(world: &mut World, panels: &mut QueryState<Ref<TuiPanel>>) {
    let Some(at) = world.get_resource::<LaidOutAt>().and_then(|laid| laid.0) else {
        return;
    };
    let now = world.read_change_tick();
    let fitted = panels
        .iter(world)
        .any(|panel| panel.last_changed().is_newer_than(at, now));
    if fitted {
        world.try_run_schedule(LayOut).ok();
    }
}

/// Lays out a frame: every panel by its placement, in the order spawned
/// (the default screen's first), an editor as tall as its text and a strip
/// as tall as what it shows.
pub(crate) fn layout(
    screens: (
        Option<Res<Tui>>,
        Option<Res<TuiTestScreen>>,
        Option<Res<ExternalScreenSize>>,
    ),
    (view, previewed): (
        Res<TuiView>,
        Query<(Entity, &PickerInput), With<PickPreview>>,
    ),
    mut frame: ResMut<FrameLayout>,
    mut panels: Query<(
        Entity,
        &TuiPanel,
        &mut PanelCanvas,
        Option<&Editor>,
        Has<InlineStrip>,
    )>,
    (spawns, ticks): (Query<SpawnDetails, With<TuiPanel>>, SystemChangeTick),
) {
    let size = match screens {
        (Some(tui), ..) => tui.terminal.size().ok(),
        (None, Some(test), _) => Some(test.size()),
        (None, None, Some(external)) => external.0,
        (None, None, None) => None,
    };
    let Some(size) = size else {
        return;
    };
    let screen = Rect::new(0, 0, size.width, size.height);
    let inline = u16::from(!view.inline.is_empty());
    let mut panels: Vec<_> = panels.iter_mut().collect();
    panels.sort_by_key(|(entity, ..)| panel::spawn_order(ticks.this_run(), &spawns, *entity));
    let panels = panels
        .into_iter()
        .map(|(entity, panel, canvas, editor, strip)| {
            let fits = editor.map(|editor| editor.fit_rows(screen.width));
            (entity, panel, fits.or(strip.then_some(inline)), canvas)
        });
    // A picker with a preview takes the screen; what is laid out within it
    // stays above its keys row.
    let previewed = previewed.iter().find(|(_, state)| !state.in_input());
    let above_keys = Rect {
        height: screen.height.saturating_sub(1),
        ..screen
    };
    let within = previewed.map(|(entity, _)| (entity, above_keys));
    panel::lay_out(panels, screen, within.as_slice());
    *frame = FrameLayout {
        due: true,
        picker: previewed.map(|_| screen),
    };
}

/// What the transcript reads of where a turn's tool calls stand.
#[derive(SystemParam)]
pub(crate) struct CallStates<'w, 's> {
    calls: Query<
        'w,
        's,
        (
            Option<&'static InReply>,
            Option<&'static Holds>,
            Has<Started>,
            Has<Outcome>,
            Option<&'static ToolProgress>,
        ),
        With<ToolRequest>,
    >,
    names: Query<'w, 's, &'static Name>,
    outputs:
        Query<'w, 's, (&'static InReply, &'static CallOutput), (With<Started>, Without<Outcome>)>,
}

impl CallStates<'_, '_> {
    /// Where the tool call `call` stands, with its place in its reply if
    /// it has one: held while it has holds, else done once answered,
    /// running (with its progress line) once started, else waiting.
    pub(crate) fn state(&self, call: Entity) -> Option<(Option<CallRef>, CallState)> {
        let (at, holds, started, answered, progress) = self.calls.get(call).ok()?;
        let state = match holds {
            Some(holds) => CallState::Held(holds.iter().map(|hold| self.name(hold)).collect()),
            None if answered => CallState::Done,
            None if started => CallState::Running(progress.map(|ToolProgress(line)| line.clone())),
            None => CallState::Waiting,
        };
        Some((at.map(InReply::at), state))
    }

    /// A hold's name, which says why it holds.
    fn name(&self, hold: Entity) -> String {
        let name = self.names.get(hold).map_or(UNNAMED_HOLD, Name::as_str);
        name.to_owned()
    }
}

/// Lays out an agent's transcript through [`crate::TranscriptRender`],
/// including pane-less exports. Call from an exclusive system so render
/// systems can access the world synchronously.
///
/// ```no_run
/// use rig_harness::prelude::*;
/// use rig_tui::{TranscriptLayout, TranscriptView};
/// fn export(world: &mut World, agent: Entity) {
///     let rows = TranscriptLayout::lay_out(world, &TranscriptView::default(), agent, 80);
/// }
/// ```
pub struct TranscriptLayout;

impl TranscriptLayout {
    /// Draw `agent` at `width` using global render systems (`pane = None`).
    /// Returns `None` if the entity has no conversation.
    pub fn lay_out(
        world: &mut World,
        view: &TranscriptView,
        agent: Entity,
        width: u16,
    ) -> Option<DrawnTranscript> {
        world.get::<AgentId>(agent)?;
        world.get::<Conversation>(agent)?;
        let mut transcript = Transcript::default();
        let showing = Showing::Agent(agent, true);
        lay_out_rendered(world, &mut transcript, None, view, &showing, width)
            .then(|| transcript.laid_out(Some(agent), &view.highlights, 0..0))
    }
}

/// What a layout draws.
pub(crate) enum Showing<'v> {
    /// This agent, live; its conversation changed since the last frame or
    /// not.
    Agent(Entity, bool),
    /// A conversation no agent holds; changed or not.
    Value(&'v conversation::Conversation, bool),
    /// No agent: the notices about every agent.
    Nothing,
}

/// The [`LayoutSources`] state, kept between layouts.
#[derive(Resource)]
struct SourcesState(bevy_ecs::system::SystemState<LayoutSources<'static, 'static>>);

/// Brings `transcript` up to date with `showing` through
/// [`crate::TranscriptRender`] and commits its parts. One pass draws the
/// default lines and collects the requests of what is not cached, the
/// render systems run, and a second pass lays out only what they changed.
/// Returns false when the sources cannot be read.
pub(crate) fn lay_out_rendered(
    world: &mut World,
    transcript: &mut Transcript,
    pane: Option<Entity>,
    view: &TranscriptView,
    showing: &Showing<'_>,
    width: u16,
) -> bool {
    let agent = match *showing {
        Showing::Agent(agent, _) => Some(agent),
        _ => None,
    };
    let cached = std::mem::take(&mut transcript.rendered);
    let mut renderers = Renderers::new((pane, agent, width), cached);
    let mut state = match world.remove_resource::<SourcesState>() {
        Some(state) => state,
        None => SourcesState(bevy_ecs::system::SystemState::new(world)),
    };
    let mut pass = |world: &World, renderers: &Renderers| {
        let from = state.0.get(world).ok()?;
        Some(lay_out_transcript(
            transcript,
            &from,
            (view, renderers),
            showing,
            width,
        ))
    };
    let mut parts = pass(world, &renderers);
    if parts.is_some() && renderers.run(world) {
        parts = pass(world, &renderers);
    }
    world.insert_resource(state);
    let complete = parts.is_some();
    transcript.rendered = renderers.cached;
    transcript.commit(parts.unwrap_or_default());
    complete
}

#[derive(SystemParam)]
struct LayoutSources<'w, 's> {
    agents: Query<
        'w,
        's,
        (
            &'static AgentId,
            &'static Conversation,
            Option<&'static Replaced>,
        ),
    >,
    /// The agents forked from another.
    forks: Query<'w, 's, &'static ForkedFrom>,
    active: Query<'w, 's, &'static ActiveTurn>,
    turns: Query<'w, 's, &'static Calls>,
    /// The replies streaming in that nothing superseded, such as a race's
    /// running members.
    partials: Query<'w, 's, &'static Partial, Without<SupersededBy>>,
    accepted: Query<
        'w,
        's,
        (&'static Effect, &'static Incoming, &'static ForAgent),
        (With<Started>, Without<Outcome>),
    >,
    calls: CallStates<'w, 's>,
    live: Query<
        'w,
        's,
        (
            Entity,
            &'static Effect,
            (
                Option<&'static ToolRequest>,
                Option<&'static ModelRequest>,
                Option<&'static SentTo>,
            ),
            (
                Option<&'static ForAgent>,
                Option<&'static Outcome>,
                Option<&'static InReply>,
            ),
            (Has<Started>, Has<Partial>),
        ),
        Without<Settled>,
    >,
    names: Query<'w, 's, &'static Name>,
    facts: Res<'w, CallFacts>,
    notices: Res<'w, Notices>,
    theme: Res<'w, Theme>,
}

impl LayoutSources<'_, '_> {
    /// The effects not settled yet, by the effects that started them, the
    /// calls standing as they stand now.
    fn live_calls(&self) -> CallTree {
        let mut live = CallTree::default();
        for (entity, effect, requests, (agent, outcome, in_reply), (started, streams)) in &self.live
        {
            let state = match requests.0 {
                Some(_) => self.calls.state(entity).map(|(_, state)| state),
                None if outcome.is_some() => Some(CallState::Done),
                None if streams => Some(CallState::Streaming),
                None if started => Some(CallState::Running(None)),
                None => None,
            };
            let agent = agent.map(|ForAgent(agent)| *agent);
            let name = agent.and_then(|agent| self.names.get(agent).ok());
            let state = state.unwrap_or(CallState::Waiting);
            let child = live_call(requests, (name, outcome), state);
            live.add(effect.parent, effect.id(), child, None);
            let id = agent.and_then(|agent| self.agents.get(agent).ok());
            if let (Some(at), Some((id, ..))) = (in_reply, id) {
                live.tool_call(effect.id(), &id.0, at.at());
            }
        }
        live
    }
}

/// Brings `transcript` up to date with the shown agent and returns its
/// parts at `width`: each message, with the notices written inside it,
/// after the notes and notices written before it, and after the archived
/// entries it stands for and a line saying how many; then those after the
/// last message, the reply streaming in with the tool calls it streams,
/// and the messages the agent accepted and has not sent yet. Without an
/// agent, the notices about every agent. `view` is what plugins mark and
/// `renderers` the looks they added.
fn lay_out_transcript(
    transcript: &mut Transcript,
    from: &LayoutSources<'_, '_>,
    (view, renderers): (&TranscriptView, &Renderers),
    showing: &Showing<'_>,
    width: u16,
) -> Vec<Part> {
    let (notices, facts, theme) = (&*from.notices, &*from.facts, &*from.theme);
    let wrap_width = usize::from(width.max(1));
    let mut parts = Vec::new();
    let source = match *showing {
        Showing::Agent(entity, changed) => {
            from.agents
                .get(entity)
                .ok()
                .map(|(id, conversation, replaced)| {
                    (&conversation.0, changed, Some((entity, id)), replaced)
                })
        }
        Showing::Value(value, changed) => Some((value, changed, None, None)),
        Showing::Nothing => None,
    };
    let Some((conversation, changed, agent, replaced)) = source else {
        // Rows kept from a conversation are not its rows once it is back.
        transcript.clear();
        let (mut extra, mut marks) = (Vec::new(), Vec::new());
        let notices = notices.numbered();
        for notice in notices.filter(|(_, notice)| notice.agent.is_none()) {
            marks.push(notice_lines(notice, &mut extra));
        }
        parts.push(Part::rows(extra, marks, wrap_width));
        return parts;
    };
    let turn = agent.and_then(|(entity, _)| from.active.get(entity).ok());
    let active = turn.and_then(|turn| from.turns.get(turn.turn()).ok());
    let mut calls = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    for call in active.into_iter().flat_map(Calls::iter) {
        if let Some((Some(at), state)) = from.calls.state(call) {
            calls.insert(at, state);
        }
        if let Ok((at, output)) = from.calls.outputs.get(call) {
            let text = output.text();
            if !text.is_empty() {
                outputs.insert(at.at(), text);
            }
        }
    }
    let forked_from = agent.and_then(|(entity, _)| from.forks.get(entity).ok());
    let children = agent
        .map(|(_, id)| facts.children(&from.live_calls(), &id.0, forked_from))
        .unwrap_or_default();
    let entries = ShownEntries::new(conversation, replaced);
    let count = entries.ordered.len();
    // Notes and notices before the first message, after each message,
    // and notices inside one, by where it is among the entries drawn.
    let mut gaps = vec![Vec::new(); count + 1];
    let stops = Stops::of(conversation, &entries);
    let mut look = Look {
        renderers,
        agent: agent.map(|(_, id)| id.0.as_str()),
        forked_from,
        calls: &calls,
        outputs: &outputs,
        inside: BTreeMap::new(),
        facts,
        theme,
        width: wrap_width,
        children: &children,
        marks: &view.marks,
        stops: &stops,
    };
    let mut place = |slot: TranscriptSlot, annotation| {
        let gap = match slot {
            TranscriptSlot::Top => 0,
            TranscriptSlot::After(index) => index + 1,
            TranscriptSlot::Inside(index, item) => {
                look.inside
                    .entry(index)
                    .or_default()
                    .push((item, annotation));
                return;
            }
        };
        if let Some(gap) = gaps.get_mut(gap) {
            gap.push(annotation);
        }
    };
    if let Some((_, id)) = agent {
        for (at, notice) in notices.numbered() {
            if let Some(slot) = notice.slot(id, conversation, &entries) {
                place(slot, Annotation::Notice(at, notice));
            }
        }
    }
    for (id, aside) in conversation.asides() {
        let slot = TranscriptSlot::of_aside(aside, conversation, Some(&entries));
        place(slot, Annotation::Aside(id, aside));
    }
    transcript.update(&entries, changed, &look);
    for (index, gap) in gaps.into_iter().enumerate() {
        let (mut extra, mut marks) = (Vec::new(), Vec::new());
        // Asides have their own parts above the notices that share the next part.
        for annotation in gap {
            match annotation {
                Annotation::Aside(..) => {
                    let mut lines = Vec::new();
                    if let Some(mark) = annotation.draw(&look, None, &mut lines) {
                        parts.push(Part::rows(lines, vec![mark], wrap_width));
                    }
                }
                Annotation::Notice(..) => marks.extend(annotation.draw(&look, None, &mut extra)),
            }
        }
        if index == count {
            // In a race, show the newest stream that was not superseded.
            let partial = active
                .into_iter()
                .flat_map(Calls::iter)
                .rev()
                .find_map(|call| Some((call, from.partials.get(call).ok()?)));
            if let Some((call, partial)) = partial {
                extra.extend(reasoning_lines(&partial.reasoning, wrap_width, theme));
                if !partial.text.is_empty() {
                    let marks = view
                        .marks
                        .iter()
                        .filter(|mark| mark.r#in == MarkIn::Streaming(call));
                    look.reply(&partial.text, marks, &mut extra);
                }
                for (at, call) in partial.calls.iter().enumerate() {
                    let item = Some(CallItem::Streaming(at));
                    let call = || ToolRender {
                        theme: *theme,
                        item,
                        ..ToolRender::new(call.shown(), None, CallState::Streaming)
                    };
                    look.call_lines(
                        RenderKey::Streaming(at),
                        item,
                        call,
                        (&mut extra, &mut marks),
                    );
                }
            }
            if let Some((entity, _)) = agent {
                inbox_lines(from, entity, theme, &mut extra);
            }
            parts.push(Part::rows(extra, marks, wrap_width));
            break;
        }
        let stands_for = entries
            .ordered
            .get(index)
            .map_or(0, |entry| entry.stands_for);
        if stands_for > 0 {
            let text = match stands_for {
                1 => "── 1 message above was compacted ──".to_owned(),
                n => format!("── {n} messages above were compacted ──"),
            };
            extra.extend([
                LookLine::default(),
                Line::styled(text, Style::new().dim()).into(),
            ]);
        }
        if !extra.is_empty() {
            parts.push(Part::rows(extra, marks, wrap_width));
        }
        parts.push(Part::Message(index));
    }
    parts
}

/// `rows`, the first being row `first` of the transcript, with the rows of
/// the `selected` item on `theme`'s selected color, over their bands.
pub(crate) fn decorate(
    rows: Vec<Line<'static>>,
    first: usize,
    selected: Option<Range<usize>>,
    theme: &Theme,
) -> Vec<Line<'static>> {
    let on = theme.selection();
    rows.into_iter()
        .enumerate()
        .map(|(index, row)| match &selected {
            Some(rows) if rows.contains(&(first + index)) => {
                let spans = row.spans.into_iter().map(|span| span.patch_style(on));
                Line::from(spans.collect::<Vec<_>>()).style(row.style.patch(on))
            }
            _ => row,
        })
        .collect()
}

/// The highlights to light, and where the spans of those with any are:
/// by the highlight's index and the first row of their line in the
/// transcript.
#[derive(Default)]
pub(crate) struct Lights<'a> {
    pub(crate) highlights: &'a [Highlight],
    pub(crate) placed: HashMap<(usize, usize), Vec<Range<usize>>>,
}

impl Lights<'_> {
    /// Whether any of them lights anything.
    pub(crate) fn any(&self) -> bool {
        let lights =
            |highlight: &Highlight| !highlight.text.is_empty() || !highlight.spans.is_empty();
        self.highlights.iter().any(lights)
    }

    /// Count matches on the exported rows. Only the viewport needs to paint them.
    pub(crate) fn rows<'a>(
        &self,
        source: impl Iterator<Item = (&'a Line<'static>, Option<&'a RowWrap>)>,
        first: usize,
        mut paint: Option<&mut [Line<'static>]>,
    ) -> Vec<DrawnRow> {
        let mut rows: Vec<_> = source
            .map(|(line, joint)| DrawnRow {
                text: line.to_string(),
                continues: joint.cloned(),
                lit: Vec::new(),
            })
            .collect();
        if !self.any() {
            return rows;
        }
        let mut start = 0;
        for line in rows.chunk_by_mut(|_, next| next.continues.is_some()) {
            let mut text = String::new();
            let mut ends = Vec::with_capacity(line.len());
            for row in line.iter_mut() {
                row.lit.resize(self.highlights.len(), 0);
                let (gap, content) = unwrapped_row(&row.text, row.continues.as_ref());
                text.push_str(gap);
                text.push_str(content);
                ends.push(text.len());
            }
            // A match starting in a dropped gap counts on the following row.
            let owners = self.matches(&text, first + start, |at, index| {
                let row = ends.partition_point(|&end| end <= at);
                if let Some(count) = line.get_mut(row).and_then(|r| r.lit.get_mut(index)) {
                    *count += 1;
                }
            });
            if let Some(paint) = paint.as_deref_mut() {
                for (at, (row, end)) in line.iter().zip(ends).enumerate() {
                    let indent = row.continues.as_ref().map_or(0, |joint| joint.indent);
                    let from = end - row.text.len().saturating_sub(indent);
                    if let (Some(row), Some(mask)) =
                        (paint.get_mut(start + at), owners.get(from..end))
                    {
                        Self::paint(row, indent, mask);
                    }
                }
            }
            start += line.len();
        }
        rows
    }

    /// First highlight to claim each byte of one logical line. A match must
    /// claim its entire range, including any gap dropped by wrapping.
    fn matches(
        &self,
        text: &str,
        start: usize,
        mut count: impl FnMut(usize, usize),
    ) -> Vec<Option<&Style>> {
        let mut owners = vec![None; text.len()];
        for (index, highlight) in self.highlights.iter().enumerate() {
            let mut claim = |bytes: Range<usize>| {
                if !bytes.is_empty()
                    && text.get(bytes.clone()).is_some()
                    && let Some(range) = owners.get_mut(bytes.clone())
                    && range.iter().all(Option::is_none)
                {
                    range.fill(Some(&highlight.style));
                    count(bytes.start, index);
                    return true;
                }
                false
            };
            if !highlight.spans.is_empty() {
                for bytes in self.placed.get(&(index, start)).into_iter().flatten() {
                    claim(bytes.clone());
                }
            } else if !highlight.text.is_empty() {
                let mut chars = text.char_indices();
                while chars.offset() < text.len() {
                    let mut window = chars.clone();
                    let found = highlight.text.chars().all(|expected| {
                        window.next().is_some_and(|(_, c)| {
                            c == expected
                                || !highlight.match_case
                                    && c.to_lowercase().eq(expected.to_lowercase())
                        })
                    });
                    if found && claim(chars.offset()..window.offset()) {
                        chars = window;
                    } else {
                        chars.next();
                    }
                }
            }
        }
        owners
    }

    fn paint(line: &mut Line<'static>, indent: usize, owners: &[Option<&Style>]) {
        if owners.iter().all(Option::is_none) {
            return;
        }
        let mut offset: usize = 0;
        let mut spans: Vec<Span<'static>> = Vec::new();
        for span in &line.spans {
            for character in span.content.chars() {
                let owner = offset
                    .checked_sub(indent)
                    .and_then(|i| owners.get(i))
                    .copied()
                    .flatten();
                let style = owner.map_or(span.style, |style| span.style.patch(*style));
                match spans.last_mut() {
                    Some(span) if span.style == style => span.content.to_mut().push(character),
                    _ => spans.push(Span::styled(character.to_string(), style)),
                }
                offset += character.len_utf8();
            }
        }
        line.spans = spans;
    }
}

/// Paint matches over the original styles, leaving unlit rows untouched.
pub(crate) fn light(
    rows: &[Line<'static>],
    continues: &[Option<RowWrap>],
    first: usize,
    lights: &Lights<'_>,
) -> Vec<Line<'static>> {
    let mut painted = rows.to_vec();
    let source = rows.iter().zip(continues.iter().map(Option::as_ref));
    lights.rows(source, first, Some(&mut painted));
    painted
}

/// Draws the frame [`layout`] laid out: a compositor. It copies every
/// panel's canvas in z-order (the sides and the rest, then the boxes over
/// the screen), then draws the view's own overlays over everything: the
/// text of a question answered in the input above the editor with the
/// keys, the picker or question shown, the completion list, and the caret
/// of the editor with the keys.
/// Shared compositor inputs used by both built-in screens and
/// [`ExternalScreen`] backends.
#[derive(SystemParam)]
pub(crate) struct RenderState<'w, 's> {
    drew: ResMut<'w, TuiFrame>,
    draw_state: ResMut<'w, TuiDrawState>,
    view: ResMut<'w, TuiView>,
    state: Res<'w, InputContext>,
    focus: Res<'w, KeyFocus>,
    choices: Choices<'w, 's>,
    frame_layout: ResMut<'w, FrameLayout>,
    panels: Query<'w, 's, (Entity, &'static TuiPanel, &'static PanelCanvas)>,
    carets: Query<'w, 's, &'static Caret>,
    panes: Query<'w, 's, &'static PaneState, With<TranscriptPane>>,
    spawns: PanelSpawns<'w, 's>,
    ticks: SystemChangeTick,
    showing: Query<
        'w,
        's,
        (
            Entity,
            &'static mut PickerInput,
            Option<&'static PickPreview>,
        ),
    >,
    copies: MessageWriter<'w, CopyToClipboard>,
    theme: Res<'w, Theme>,
    wake: Option<Res<'w, Wake>>,
}

impl RenderState<'_, '_> {
    /// Composes the due frame and passes its draw closure and caret to `submit`.
    fn render_with(
        self,
        submit: impl FnOnce(Option<Position>, &mut dyn FnMut(&mut Frame)) -> std::io::Result<()>,
    ) -> Result {
        let RenderState {
            mut drew,
            mut draw_state,
            mut view,
            state,
            focus,
            choices,
            mut frame_layout,
            panels,
            carets,
            panes,
            spawns,
            ticks,
            mut showing,
            mut copies,
            theme,
            wake,
        } = self;
        if !std::mem::take(&mut frame_layout.due) {
            return Ok(());
        }
        let picker = showing
            .iter()
            .find(|(_, c, _)| !c.in_input())
            .map(|(e, ..)| e);
        // The panels at the sides, then the boxes over the screen, then those
        // within another, those within the picker over it.
        let layer = |panel: &TuiPanel| match panel.placement {
            Placement::Over { .. } => 1,
            Placement::Within { panel, .. } if Some(panel) == picker => 3,
            Placement::Within { .. } => 2,
            _ => 0,
        };
        let keyed = state
            .editor()
            .and_then(|e| panels.get(e).ok())
            .map(|(.., c)| c.area());
        let mut panels: Vec<_> = panels.iter().collect();
        let order = |entity| panel::spawn_order(ticks.this_run(), &spawns, entity);
        panels.sort_by_key(|(entity, panel, _)| (layer(panel), order(*entity)));
        let (under, over_picker): (Vec<_>, Vec<_>) = panels
            .into_iter()
            .partition(|(_, panel, _)| layer(panel) < 3);
        // The question the editor with the keys holds the answer to.
        let edit = state.answering().and_then(|ask| choices.shown(ask));
        let cursor = carets.iter().find_map(|caret| caret.0);
        let pending = matches!(view.selection, Some(Selection::CopyPending(_)));
        let mut released = None;
        let mut areas = TuiFrame::default();
        let mut surfaces = Surfaces::default();
        let mut draw_frame = |frame: &mut Frame| {
            let screen = frame.area();
            let mut overlays = Vec::new();
            let mut drawn = Vec::new();
            surfaces.0.push((SurfaceId::Screen, screen));
            let mut copy = |frame: &mut Frame,
                            (entity, panel, canvas): &(Entity, &TuiPanel, &PanelCanvas),
                            surfaces: &mut Surfaces| {
                canvas.copy_to(frame.buffer_mut());
                drawn.push((*entity, canvas.area()));
                surfaces.0.push((
                    SurfaceId::Panel(*entity),
                    canvas.area().intersection(screen),
                ));
                if layer(panel) > 0 {
                    overlays.push(canvas.area());
                }
            };
            for panel in &under {
                copy(frame, panel, &mut surfaces);
            }
            let body = edit.as_ref().zip(keyed);
            let body = body.and_then(|(edit, at)| draw_body(frame, &theme, edit.body, at));
            // Drawing the picker keeps its scroll within its body: drawing's
            // own bookkeeping, not a change to redraw for.
            let shown = picker.and_then(|picker| {
                let (_, choosing, preview) = showing.get_mut(picker).ok()?;
                Some((choices.shown(picker)?, choosing, preview))
            });
            let mut over = body.into_iter().collect::<Vec<_>>();
            surfaces
                .0
                .extend(body.map(|area| (SurfaceId::Overlay(0), area)));
            match (shown, view.completion.open(), keyed) {
                (Some((shown, mut choosing, preview)), ..) => {
                    let preview = preview.zip(frame_layout.picker);
                    let choosing = choosing.bypass_change_detection();
                    let area = draw_choice(frame, &theme, choosing, &shown, preview);
                    over.push(area);
                    surfaces.0.push((SurfaceId::Overlay(1), area));
                    if side_by_side(&shown, preview) {
                        for panel in &over_picker {
                            copy(frame, panel, &mut surfaces);
                        }
                    }
                }
                (None, Some(completion), Some(at)) if focus.0.is_none() => {
                    if let Some(area) = draw_completion(frame, &theme, completion, at) {
                        surfaces.0.push((SurfaceId::Overlay(2), area));
                        over.push(area);
                    }
                }
                _ => {}
            }
            overlays.extend(over);
            if theme.plain {
                for cell in &mut frame.buffer_mut().content {
                    (cell.fg, cell.bg, cell.underline_color) =
                        (Color::Reset, Color::Reset, Color::Reset);
                }
            }
            let pane = |entity: Option<Entity>| panes.get(entity?).ok();
            let buffer = frame.buffer_mut();
            match &view.selection {
                Some(Selection::Dragging(drag)) | Some(Selection::CopyPending(drag)) => {
                    let hit = pane(surfaces.panel_at(drag.from));
                    let resolved = drag.resolve(buffer, &surfaces, hit);
                    if let Some(resolved) = &resolved {
                        resolved.mark(buffer, &surfaces, hit);
                    }
                    if pending {
                        released = resolved;
                    }
                }
                Some(Selection::Done(done)) => done.mark(buffer, &surfaces, pane(done.panel())),
                None => {}
            }
            areas = TuiFrame {
                screen,
                areas: drawn,
                overlays,
            };
        };
        let drawn = submit(cursor, &mut draw_frame);
        drew.set_if_neq(areas);
        drawn?;
        draw_state.generation = draw_state.generation.wrapping_add(1);
        draw_state.cursor = cursor;
        view.bypass_change_detection().surfaces = surfaces;
        if pending {
            if let Some(resolved) = released {
                copies.write(CopyToClipboard(resolved.text.clone()));
                // The status line has already drawn. Ask for the frame that shows the count.
                view.selection = Some(Selection::Done(resolved));
                if let Some(wake) = wake.as_deref() {
                    wake.wake();
                }
            } else {
                view.bypass_change_detection().selection = None;
            }
        }
        Ok(())
    }
}

/// Draws the frame [`layout`] laid out: a compositor. It copies every
/// panel's canvas in z-order (the sides and the rest, then the boxes over
/// the screen), then draws the view's own overlays over everything: the
/// text of a question answered in the input above the editor with the
/// keys, the picker or question shown, the completion list, and the caret
/// of the editor with the keys.
pub(crate) fn render(
    (mut tui, mut test): (Option<ResMut<Tui>>, Option<ResMut<TuiTestScreen>>),
    mut repaints: MessageReader<RedrawArea>,
    state: RenderState,
) -> Result {
    let repaint: Vec<Rect> = repaints.read().map(|repaint| repaint.0).collect();
    state.render_with(
        |cursor, draw_frame| match (tui.as_deref_mut(), test.as_mut()) {
            (Some(tui), _) => {
                tui.begin_frame()?;
                let cells = tui
                    .terminal
                    .draw(|frame| draw_frame(frame))
                    .map(|completed| {
                        let buf = completed.buffer;
                        repaint
                            .iter()
                            .flat_map(|area| area.intersection(buf.area).positions())
                            .filter_map(|at| Some((at.x, at.y, buf.cell(at)?.clone())))
                            .collect::<Vec<_>>()
                    });
                let drawn = cells.and_then(|cells| {
                    tui.terminal
                        .backend_mut()
                        .draw(cells.iter().map(|(x, y, cell)| (*x, *y, cell)))
                });
                let cursor = cursor.map(|at| MoveTo(at.x, at.y));
                tui.end_frame(cursor.filter(|_| drawn.is_ok()))?;
                drawn
            }
            (None, Some(test)) => {
                // Drawing is not a change to redraw for; a resize is.
                test.bypass_change_detection()
                    .draw(|frame| draw_frame(frame), &repaint);
                Ok(())
            }
            (None, None) => Ok(()),
        },
    )
}

/// Draws the due frame to an [`ExternalScreen`] backend.
pub(crate) fn render_external<S: ExternalScreen>(
    mut screen: ResMut<S::Res>,
    mut repaints: MessageReader<RedrawArea>,
    state: RenderState,
) -> Result {
    // Drain repaint requests so they do not re-trigger built-in redraw checks.
    let _ = repaints.read().count();
    state.render_with(|cursor, draw_frame| {
        S::draw_screen(&mut screen, cursor, |frame| draw_frame(frame))
    })
}

/// Whether a selection moves through `item`: all but a decoration's rows,
/// which belong to their call.
pub(crate) fn selectable(item: &TranscriptItem) -> bool {
    !matches!(item, TranscriptItem::Decoration(..))
}

/// Where the last frame drew each part of the screen: for a plugin that
/// writes to the terminal itself after the frame ([`TerminalWrite`]),
/// such as an image over the rows its render system left blank,
/// which finds those rows in a pane's [`DrawnTranscript`] (see
/// [`TuiFrame::screen_row`]) and leaves out what an overlay covers. The
/// view writes it after each frame it draws, in
/// [`TuiSystems::Render`](crate::TuiSystems::Render); read it after that.
/// All empty in a run without the terminal.
///
/// [`TerminalWrite`]: crate::TerminalWrite
/// Generation and cursor position of the most recently drawn TUI frame.
///
/// Unlike [`TuiFrame`], which only marks change when panel geometry changes,
/// `generation` increments on every actual draw so external hosts can observe
/// fresh pixels separately from layout changes.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TuiDrawState {
    /// Monotonic counter incremented each time a frame is drawn.
    pub generation: u64,
    /// Caret cell placed by the focused editor during the last drawn frame.
    pub cursor: Option<Position>,
}

#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct TuiFrame {
    /// The whole screen.
    pub screen: Rect,
    /// Each panel drawn, the default screen's transcript, input and status
    /// line among them, with its area, in the order drawn.
    pub areas: Vec<(Entity, Rect)>,
    /// What was drawn over the rest: the panels placed over the screen,
    /// the picker or question, the completion list, a question's text
    /// above the input.
    pub overlays: Vec<Rect>,
}

impl TuiFrame {
    /// The screen row the `row` of `drawn` (a pane's transcript this frame
    /// drew) is on, when it is on screen.
    pub fn screen_row(&self, drawn: &DrawnTranscript, row: usize) -> Option<u16> {
        let on_screen = drawn.on_screen();
        if !on_screen.contains(&row) {
            return None;
        }
        let below_top = u16::try_from(row - on_screen.start).ok()?;
        Some(drawn.area().y.saturating_add(below_top))
    }

    /// Where the panel `entity` was drawn, if it was.
    pub fn area(&self, entity: Entity) -> Option<Rect> {
        let drawn = self.areas.iter().find(|(drawn, _)| *drawn == entity);
        drawn.map(|(_, area)| *area)
    }

    /// Whether an overlay covers any of `area`.
    pub fn covered(&self, area: Rect) -> bool {
        self.overlays.iter().any(|over| over.intersects(area))
    }
}

/// What a question answered in the input is about, on a raised surface
/// just above the input; where, if it is drawn.
fn draw_body(frame: &mut Frame, theme: &Theme, body: &str, input: Rect) -> Option<Rect> {
    if body.trim().is_empty() {
        return None;
    }
    let lines = wrap_all(
        &plain_lines(body, Style::new()),
        usize::from(input.width.saturating_sub(2).max(1)),
    );
    let rows = u16::try_from(lines.len()).unwrap_or(u16::MAX);
    let height = rows.saturating_add(2).min(input.y);
    if height < 3 {
        return None;
    }
    let area = Rect::new(input.x, input.y - height, input.width, height);
    frame.render_widget(Clear, area);
    frame.render_widget(Paragraph::new(lines).block(theme.raised("")), area);
    Some(area)
}

/// The completion list on a raised surface just above the input, its keys
/// on its last row; where, if it fit.
fn draw_completion(
    frame: &mut Frame,
    theme: &Theme,
    completion: &Completion,
    input: Rect,
) -> Option<Rect> {
    let rows = completion.items.len().min(COMPLETION_ROWS);
    let height = u16::try_from(rows + 2).unwrap_or(3).min(input.y);
    if height < 3 {
        return None;
    }
    let area = Rect::new(input.x, input.y - height, input.width, height);
    frame.render_widget(Clear, area);
    let marker = completion
        .kind
        .marker()
        .map(String::from)
        .unwrap_or_default();
    let items: Vec<Line<'static>> = completion
        .items
        .iter()
        .map(|item| {
            let mut spans = vec![Span::from(format!("{marker}{}", item.text))];
            if !item.detail.is_empty() {
                spans.push(Span::from(format!("  {}", item.detail)).dim());
            }
            Line::from(spans)
        })
        .collect();
    let mut state = ListState::default().with_selected(Some(completion.selected));
    frame.render_stateful_widget(
        List::new(items)
            .block(with_keys(
                theme.raised(""),
                "Tab or Enter completes · Esc closes",
            ))
            .highlight_style(theme.selection()),
        area,
        &mut state,
    );
    Some(area)
}

/// The rows a picker's list keeps, at least, when a long body takes the
/// rest of its box.
const LEAST_LIST: usize = 3;

fn side_by_side(shown: &Listing<'_>, preview: Option<(&PickPreview, Rect)>) -> bool {
    preview.is_some_and(|(_, at)| !shown.open_all || at.width >= 96)
}

/// The picker or question on a raised surface centred over the
/// transcript, titled, its keys on its last row: its body,
/// scrolled to `choosing.scroll` (kept within it), what is typed, then the
/// rows it leaves, each with its detail at the right and, in a choice of
/// several, its tick box; for free text, the typed answer. With a preview,
/// it takes the whole of the preview's area instead, its keys on the last
/// row under both columns.
fn draw_choice(
    frame: &mut Frame,
    theme: &Theme,
    choosing: &mut PickerInput,
    shown: &Listing<'_>,
    preview: Option<(&PickPreview, Rect)>,
) -> Rect {
    let area = frame.area();
    // With a preview, the list takes the left of its area, the preview the
    // right: text drawn here, a conversation by its pane.
    let boxed = preview
        .filter(|_| side_by_side(shown, preview))
        .map(|(preview, at)| {
            let [columns, keys] =
                Layout::vertical([Constraint::Fill(1), Constraint::Length(1)]).areas(at);
            let [list, beside] =
                Layout::horizontal([Constraint::Fill(1), Constraint::Fill(1)]).areas(columns);
            (at, list, preview, beside, keys)
        });
    let width = boxed.map_or(area.width.saturating_mul(4) / 5, |(_, list, ..)| list.width);
    let rows = shown.rows(choosing);
    let more = rows
        .get(choosing.selected)
        .filter(|_| choosing.more)
        .and_then(|row| shown.item(row)?.1.more);
    let body = wrap_all(
        &plain_lines(more.unwrap_or(shown.body), Style::new()),
        usize::from(width.saturating_sub(2).max(1)),
    );
    // Room for the body, the typed line and the rows, up to 3/4 of the
    // screen.
    let wanted = body.len() + usize::from(!body.is_empty()) + 1 + rows.len() + 2;
    let height = u16::try_from(wanted)
        .unwrap_or(u16::MAX)
        .min(area.height.saturating_mul(3) / 4)
        .max(5);
    let popup = match boxed {
        Some((_, list, ..)) => list,
        None => area.centered(Constraint::Length(width), Constraint::Length(height)),
    };
    frame.render_widget(Clear, boxed.map_or(popup, |(whole, ..)| whole));
    if let Some((_, _, PickPreview::Text(text), beside, _)) = boxed {
        let wide = usize::from(beside.width.saturating_sub(2).max(1));
        let lines = wrap_all(&plain_lines(text, Style::new()), wide);
        frame.render_widget(Clear, beside);
        let block = theme.raised("preview");
        frame.render_widget(Paragraph::new(lines).block(block), beside);
    }
    let inner = theme.raised("").inner(popup);
    // The body takes what the typed line, a gap and the list's least
    // leave, and scrolls when that is not all of it.
    let list_least = rows.len().clamp(1, LEAST_LIST);
    let room = usize::from(inner.height).saturating_sub(2 + list_least);
    let body_height = body.len().min(room);
    choosing.scroll = choosing.scroll.min(body.len() - body_height);
    let mut keys = vec![if shown.secret {
        "type or paste it"
    } else if shown.free_text {
        "type to filter or answer"
    } else {
        "type to filter"
    }];
    if body_height < body.len() {
        keys.push("Shift+↑↓ scrolls");
    }
    let enter_ticks = (shown.keys.iter())
        .any(|(code, action)| *code == KeyCode::Enter && *action == ChoiceAction::Tick);
    if shown.ticks && !enter_ticks {
        keys.push("Tab ticks");
    }
    // A picker whose Enter ticks closes only to say what to do next.
    let (enter, esc) = if enter_ticks {
        ("Enter ticks", "Esc leaves")
    } else {
        ("Enter picks", "Esc closes")
    };
    let width = usize::from(inner.width);
    let tree = shown.tree();
    // A tree's rows start with a fold mark, `▸ ` or `▾ `, or room for one.
    let ticks = if shown.ticks { "[ ] ".len() } else { 0 } + if tree { 2 } else { 0 };
    let column = detail_column(&shown.items, width.saturating_sub(ticks));
    // A detail standing in for more says more only where its row cuts it.
    let room = width.saturating_sub(ticks + column);
    let says_more = |item: &Item<'_>| {
        item.more
            .is_some_and(|more| Some(more) != item.detail || more.width() > room)
    };
    if more.is_some() {
        keys.push("← hides more");
    } else if tree {
        keys.push("→ opens ← closes");
    } else if shown.items.iter().any(says_more) {
        keys.push("→ shows more");
    }
    let title = theme.raised(shown.title);
    let hint_width = boxed.map_or(popup.width, |(.., row)| row.width);
    let hint = keys_hint(
        &keys,
        (enter, esc),
        usize::from(hint_width.saturating_sub(2)),
    );
    match boxed {
        Some((.., row)) => {
            let line = Line::from(format!("{hint} ")).dim().right_aligned();
            let surface = Style::new().bg(theme.raised_surface);
            frame.render_widget(Paragraph::new(line).style(surface), row);
            frame.render_widget(title, popup);
        }
        None => frame.render_widget(with_keys(title, &hint), popup),
    }
    let [body_area, _, typed, list] = Layout::vertical([
        Constraint::Length(u16::try_from(body_height).unwrap_or(u16::MAX)),
        Constraint::Length(u16::from(body_height > 0)),
        Constraint::Length(1),
        Constraint::Min(1),
    ])
    .areas(inner);
    let scroll = u16::try_from(choosing.scroll).unwrap_or(u16::MAX);
    frame.render_widget(Paragraph::new(body).scroll((scroll, 0)), body_area);
    let typed_text = shown.typed(&choosing.filter);
    frame.render_widget(Line::from(format!("› {typed_text}▏")), typed);
    // A branch is drawn open while the row after it sits under it.
    let opens = |at: usize, index: usize| matches!(rows.get(at + 1), Some(Row::Item(next)) if shown.parent(*next) == Some(index));
    let items: Vec<Line<'static>> = (rows.iter().enumerate())
        .map(|(at, row)| match row {
            Row::Item(index) => {
                let Some(item) = shown.items.get(*index) else {
                    return Line::default();
                };
                let depth = shown.branches(*index).count();
                let fold = match (tree, shown.is_branch(*index)) {
                    (false, _) => "",
                    (true, false) => "  ",
                    (true, true) if opens(at, *index) => "▾ ",
                    (true, true) => "▸ ",
                };
                let tick = match (shown.ticks, shown.multiple) {
                    (false, _) => "",
                    (true, true) => match shown.tick(*index, &choosing.ticked) {
                        TickBox::On => "[x] ",
                        TickBox::Mixed => "[~] ",
                        TickBox::Off => "[ ] ",
                    },
                    (true, false) if choosing.ticked.contains(index) => "(x) ",
                    (true, false) => "( ) ",
                };
                let lead = format!("{}{fold}{tick}", "  ".repeat(depth));
                let indent = lead.width().saturating_sub(ticks);
                let mut line = item.line(
                    width.saturating_sub(lead.width()),
                    column.saturating_sub(indent),
                );
                line.spans.insert(0, Span::from(lead));
                line
            }
            Row::Typed if choosing.filter.trim().is_empty() => {
                Line::from("✎ or type an answer").dim()
            }
            Row::Typed if choosing.ticked.is_empty() => {
                Line::from(format!("✎ {}", shown.typed(choosing.filter.trim())))
            }
            Row::Typed => Line::from(format!(
                "✎ {} (with the ticked)",
                shown.typed(choosing.filter.trim())
            )),
        })
        .collect();
    let mut state = ListState::default().with_selected(Some(choosing.selected));
    frame.render_stateful_widget(
        List::new(items).highlight_style(theme.selection()),
        list,
        &mut state,
    );
    boxed.map_or(popup, |(whole, ..)| whole)
}

/// A picker's keys, `keys` then Enter's and Esc's, in at most `width`
/// columns: the first of `keys` are left out while it is wider.
fn keys_hint(keys: &[&str], (enter, esc): (&str, &str), width: usize) -> String {
    let mut keys = keys;
    loop {
        let all = keys.iter().copied().chain([enter, esc]);
        let hint = all.collect::<Vec<_>>().join(", ");
        match keys.split_first() {
            Some((_, rest)) if hint.width() > width => keys = rest,
            _ => return hint,
        }
    }
}

/// `surface` with `keys` dim at the right of its last row, where its
/// padding was.
fn with_keys<'a>(surface: Block<'a>, keys: &str) -> Block<'a> {
    surface
        .padding(Padding::horizontal(1))
        .title_bottom(Line::from(format!("{keys} ")).dim().right_aligned())
}

/// The messages the agent accepted and has not sent yet, under the
/// transcript, in the order they came.
fn inbox_lines(
    from: &LayoutSources<'_, '_>,
    entity: Entity,
    theme: &Theme,
    lines: &mut Vec<LookLine>,
) {
    let mut inbox: Vec<_> = from
        .accepted
        .iter()
        .filter(|(.., to)| to.0 == entity)
        .map(|(effect, message, _)| (effect.id(), message))
        .collect();
    inbox.sort_by_key(|(id, _)| *id);
    if inbox.is_empty() {
        return;
    }
    lines.push(LookLine::default());
    for (_, message) in inbox {
        inbox_message(message, theme, lines);
    }
}

fn inbox_message(message: &Incoming, theme: &Theme, lines: &mut Vec<LookLine>) {
    let when = match message.mode {
        DeliveryMode::Steer => "steering",
        DeliveryMode::Queue => "after this turn",
        DeliveryMode::Inform => "noted",
    };
    let text = message.text();
    let mut rows = text.lines();
    let first = Line::from(vec![
        Span::from(format!("  ⏵ {when}: ")).dim(),
        Span::from(rows.next().unwrap_or_default().to_owned()).dim(),
    ]);
    let rest = rows.map(|row| Line::from(format!("    {row}")).dim());
    lines.extend(on_band(std::iter::once(first).chain(rest), theme.user));
}

#[cfg(test)]
mod tests;
