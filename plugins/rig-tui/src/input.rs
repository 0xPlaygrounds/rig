//! Terminal input, read on a thread that wakes the loop, as in Bevy's
//! `examples/async_tasks/external_source_external_thread.rs`.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use bevy_ecs::prelude::*;
use bevy_ecs::schedule::{ScheduleLabel, Schedules};
use bevy_ecs::system::SystemParam;
use bevy_log::error;
use crossbeam_channel::Receiver;
use crossterm::event::MouseEventKind::{self, ScrollDown, ScrollUp};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, MouseButton, MouseEvent};
use ratatui::layout::{Position, Rect};

use super::clipboard;
use super::complete::{self, Completion, CompletionKind, CompletionSource, FileIndex, Sources};
use super::editor::{Editor, MainEditor};
use super::history::{PromptHistory, Sent};
use super::keys::{self, Found, InputAction, KeyBinding, KeyFocus, KeyPress, KeyPressed, KeyScope};
use super::pane::{MainPane, PaneState};
use super::panel::{TerminalSize, TuiPanel};
use super::pick::{self, Choices, PickerInput};
use super::render::selectable;
use super::selection::{ClickClock, ClickStreak, Gesture, SelectUnit, Selection};
use super::status::{AppStatus, Side, StatusItem, Tone};
use super::terminal::TerminalFocus;
use super::view::{ItemRow, TranscriptView, TuiView};
use rig_ecs::agent::{ActiveTurn, Notice, StopTurn};
use rig_ecs::inbox::{Deliver, DeliveryMode, Incoming};
use rig_ecs::prelude::Author;
use rig_ecs::stage::{Decision, Effect, ForAgent, HoldOf, Holds, Outcome, Settled, SupersededBy};
use rig_ecs::tasks::Wake;
use rig_harness::ask::{Ask, MinProvenance, PhysicalFront, Surface, effective_provenance};
use rig_harness::main_agent::ShownAgent;
use rig_harness::pick::{Chosen, Pick, Ticked};
use rig_harness::prelude::{Exit, ExitReason, Processes, Scratch};

/// How long the input thread waits for an event before it checks whether
/// the view is gone.
const POLL: Duration = Duration::from_millis(100);

/// The items of [`PendingInput`] a frame does at most: the rest, such as
/// those of a macro that never ends, wait for the next frame, so the view
/// keeps drawing.
const KEYS_PER_FRAME: usize = 1024;

/// The frame's input, in order: what the terminal reported and the
/// actions plugins pushed. The view does one item at a time, running
/// [`TuiKeys`] for each: [`InputSystems::Filter`] systems may change, drop
/// or replace it (with the main [`Editor`](crate::Editor) and
/// [`InputContext`] as the keys before it left them). [`ForwardInput`] can
/// route unclaimed items elsewhere before [`InputSystems::Dispatch`] handles
/// the remainder. A replacement counts as one item for the frame budget.
/// Its events run one by one without reapplying filters, before any input
/// they enqueue. A guarded paste must remain a single event.
/// The picker or question shown takes
/// it first, then a [`KeyBinding`](crate::KeyBinding), then the input.
/// Items left by a run are done next; a push outside [`TuiKeys`] waits for
/// the next frame. A modal input is one filter, and `/` starts a slash
/// command unless a filter or a binding takes it.
///
/// The mouse comes in as [`Event::Mouse`]. The wheel scrolls the
/// transcript pane with the [`KeyFocus`](crate::KeyFocus), else the
/// [`MainPane`], three rows a notch, or moves through an open picker or
/// completion list as Up and Down. The view marks every drag of the left
/// button and copies its text with [`CopyToClipboard`](crate::CopyToClipboard)
/// on release. A plugin that takes a drag itself drops those items here in
/// its [`InputSystems::Filter`] system.
///
/// ```no_run
/// use rig_harness::prelude::*;
/// use rig_tui::crossterm::event::{Event, KeyCode};
/// use rig_tui::{Editor, InputSystems, KeyInput, MainEditor, PendingInput, InputContext, TuiKeys};
///
/// /// `/` on an empty input opens a search instead of a slash command.
/// fn slash_searches(
///     mut events: ResMut<PendingInput>,
///     input: Single<&Editor, With<MainEditor>>,
///     state: Res<InputContext>,
/// ) {
///     let slash = |item: &KeyInput| {
///         matches!(item, KeyInput::Event(Event::Key(key)) if key.code == KeyCode::Char('/'))
///     };
///     if input.is_empty() && state.picking().is_none() && events.0.first().is_some_and(slash) {
///         events.0.remove(0);
///         // open the search
///     }
/// }
///
/// fn build(app: &mut App) {
///     app.add_systems(TuiKeys, slash_searches.in_set(InputSystems::Filter));
/// }
/// ```
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct PendingInput(pub Vec<KeyInput>);

/// A local command menu owns this prefix in [`InputSystems::Filter`]. A
/// second press left in [`PendingInput`] is a literal key, not a new chord.
#[derive(Resource, Clone, Copy, Debug)]
pub struct CommandPrefix(pub Option<KeyPress>);

/// Set focus before the view captures [`InputContext`] for each key in
/// [`TuiKeys`] and for the frame in [`bevy_app::PostUpdate`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrepareInput;

/// Forward unclaimed input after local filters and before the view's dispatch.
/// A menu opened or closed by the last key need not have been drawn yet.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ForwardInput;

/// Ends any partial local binding when another input handler takes the chord.
pub fn cancel_key_sequence(world: &mut World) {
    if let Some(mut view) = world.get_resource_mut::<TuiView>()
        && !view.pending.is_empty()
    {
        view.pending.clear();
    }
}

/// An item of the [`PendingInput`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyInput {
    /// What the terminal reported: a key, a paste, a resize, a change of
    /// focus, the mouse.
    Event(Event),
    /// A built-in action of the input, done where it stands among the keys.
    Action(InputAction),
}

/// The schedule the view runs once for each item of the frame's
/// [`PendingInput`], in order, in `PreUpdate`, with that one item in
/// them: filters see one key (and what earlier filters made of it) with
/// the input and the [`InputContext`] as the keys before it left them.
/// [`ForwardInput`] runs between the two [`InputSystems`] sets. The commands
/// of a run apply before the next, so a panel a key opens takes the next.
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub struct TuiKeys;

/// Where the terminal view handles each item of the [`PendingInput`],
/// in [`TuiKeys`], in this order.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputSystems {
    /// Plugins read, change, drop or replace the item in the
    /// [`PendingInput`] before any binding or the input sees it, with the
    /// [`InputContext`] and the input as the keys before it left them.
    Filter,
    /// The view does what is left in the [`PendingInput`].
    Dispatch,
}

/// What the view does with the keys, as the keys before the one being done
/// left it, in [`TuiKeys`], and as the frame's keys left it, after them:
/// for a filter that acts only in some states, such as not while a
/// completion is open. The view writes it; it is read-only to plugins.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct InputContext {
    scope: KeyScope,
    editor: Option<Entity>,
    completion: Option<Arc<Completion>>,
    typed: Option<(CompletionKind, String)>,
    answering: Option<Entity>,
    picking: Option<Entity>,
    selection: Option<usize>,
}

impl InputContext {
    /// Where the keys go that no picker, question or global binding takes:
    /// the input, the transcript while the person reads it
    /// ([`KeyScope::Transcript`], whose keys the input's back), or the panel
    /// with the [`KeyFocus`].
    pub fn scope(&self) -> KeyScope {
        self.scope
    }

    /// The [`Editor`] the keys type into: the one of the panel with the
    /// [`KeyFocus`], else the [`MainEditor`]; `None` without either.
    pub fn editor(&self) -> Option<Entity> {
        self.editor
    }

    /// The open completion, which Up, Down, Tab, Enter and Esc act on.
    pub fn completion(&self) -> Option<&Completion> {
        self.completion.as_deref()
    }

    /// The token at the cursor that completion completes, and what is typed
    /// of it after its marker, also while nothing matches: for a
    /// [`CompletionSource`](crate::CompletionSource) that looks its
    /// candidates up, such as issues matching `#14`.
    pub fn typed(&self) -> Option<(CompletionKind, &str)> {
        let (kind, text) = self.typed.as_ref()?;
        Some((*kind, text))
    }

    /// The question answered in the input: Enter answers it, Esc refuses
    /// it.
    pub fn answering(&self) -> Option<Entity> {
        self.answering
    }

    /// The picker or question shown over the transcript, which takes every
    /// key.
    pub fn picking(&self) -> Option<Entity> {
        self.picking
    }

    /// The item highlighted in the picker or question shown over the
    /// transcript ([`picking`](Self::picking)), as an index into all of its
    /// items, whatever typing filtered out; `None` while none is, such as
    /// when the typed answer is.
    pub fn selection(&self) -> Option<usize> {
        self.selection
    }
}

/// Whose hands an item of the input came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum KeyOrigin {
    /// The person's, at the terminal or in the native window: as it was read,
    /// changed by nobody.
    Terminal,
    /// Anyone else's: a plugin's, or a voice model's typing.
    #[default]
    Synthetic,
}

/// What the terminal reported that still waits in the [`PendingInput`], each
/// with its place there. The `PendingInput` is every plugin's to write, so an
/// item counts as the terminal's only where it is still the very one the
/// terminal put there.
#[derive(Resource, Debug, Default)]
pub(crate) struct TerminalQueue(Vec<(usize, KeyInput)>);

impl TerminalQueue {
    /// Puts what the terminal reported at the end of `pending`.
    pub(crate) fn push(&mut self, pending: &mut PendingInput, event: Event) {
        let (item, at) = (KeyInput::Event(event), pending.0.len());
        // Those of items a plugin took out since.
        self.0.retain(|(place, _)| *place < at);
        self.0.push((at, item.clone()));
        pending.0.push(item);
    }

    /// Takes everything `pending`, each item with whose it is.
    fn take(&mut self, pending: &mut PendingInput) -> VecDeque<(KeyInput, KeyOrigin)> {
        let mut reported = std::mem::take(&mut self.0).into_iter().peekable();
        let items = std::mem::take(&mut pending.0).into_iter().enumerate();
        items
            .map(|(at, item)| {
                let here = reported.next_if(|(place, _)| *place <= at);
                let origin = match here {
                    Some((place, known)) if place == at && known == item => KeyOrigin::Terminal,
                    _ => KeyOrigin::Synthetic,
                };
                (item, origin)
            })
            .collect()
    }

    /// Puts back what a frame had no room for.
    fn put_back(&mut self, pending: &mut PendingInput, left: VecDeque<(KeyInput, KeyOrigin)>) {
        self.0.clear();
        pending.0.clear();
        for (at, (item, origin)) in left.into_iter().enumerate() {
            if origin == KeyOrigin::Terminal {
                self.0.push((at, item.clone()));
            }
            pending.0.push(item);
        }
    }
}

/// The right to answer for the person at the terminal's keyboard.
#[derive(Resource)]
pub(crate) struct TerminalFront(pub(crate) PhysicalFront);

/// Puts `events` in the [`PendingInput`] as if the terminal had reported them,
/// for a view driven without one, such as a test's. Only who may attest the
/// person's hands may say so: `front` stands for [`Surface::Terminal`].
///
/// # Errors
///
/// When `front` is another surface's, or the app has no terminal view.
pub fn report_events(
    world: &mut World,
    front: &PhysicalFront,
    events: impl IntoIterator<Item = Event>,
) -> Result<(), &'static str> {
    if front.surface() != Surface::Terminal {
        return Err("Only the terminal's front reports its events.");
    }
    if !world.contains_resource::<PendingInput>() || !world.contains_resource::<TerminalQueue>() {
        return Err("No terminal view available for input.");
    }
    world.resource_scope(|world, mut queue: Mut<TerminalQueue>| {
        let mut pending = world.resource_mut::<PendingInput>();
        for event in events {
            queue.push(&mut pending, event);
        }
    });
    Ok(())
}

/// Terminal events read by the input thread. Dropping it stops the thread.
#[derive(Resource)]
pub(crate) struct TerminalInput {
    events: Receiver<Event>,
    /// Tells the input thread to stop.
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl TerminalInput {
    /// Starts the input thread.
    pub(crate) fn start(wake: Wake) -> std::io::Result<Self> {
        let (sender, events) = crossbeam_channel::unbounded();
        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("rig-harness-input".to_owned())
            .spawn(move || {
                while !shared.load(Ordering::Relaxed) {
                    let event = match event::poll(POLL) {
                        Ok(false) => continue,
                        Ok(true) => event::read(),
                        Err(failure) => Err(failure),
                    };
                    match event {
                        Ok(event) => {
                            if sender.send(event).is_err() {
                                return;
                            }
                            wake.wake();
                        }
                        Err(failure) => {
                            error!("could not read the terminal: {failure}");
                            return;
                        }
                    }
                }
            })?;
        Ok(Self {
            events,
            stop,
            thread: Some(thread),
        })
    }

    /// Stops the input thread and waits until it no longer reads the
    /// terminal, for a program to have it.
    pub(crate) fn stop(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            thread.join().ok();
        }
    }
}

impl Drop for TerminalInput {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Passes on what the input thread read.
pub(crate) fn receive_events(
    input: Res<TerminalInput>,
    mut events: ResMut<PendingInput>,
    mut queue: ResMut<TerminalQueue>,
) {
    // Only what was read marks them changed.
    for event in input.events.try_iter() {
        queue.push(&mut events, event);
    }
}

/// Drops the [`PendingInput`] in a run without the view, which nothing
/// does.
pub(crate) fn clear_events(mut events: ResMut<PendingInput>) {
    if !events.0.is_empty() {
        events.0.clear();
    }
}

// One budget unit owns all events produced by its filter. Even the final
// event (Some(empty)) must bypass filters; None starts a new unit.
#[derive(Resource, Default)]
pub(crate) struct FrameKeys {
    used: usize,
    replacement: Option<std::vec::IntoIter<KeyInput>>,
    /// The item being done, when the terminal reported it. A filter that
    /// changes it makes it its own.
    reported: Option<KeyInput>,
    /// A key met a question that only the person's own keys answer.
    withheld: bool,
}

pub(crate) fn fresh_key(frame: Res<FrameKeys>) -> bool {
    frame.replacement.is_none()
}

pub(crate) fn route_first(mut input: ResMut<PendingInput>, mut frame: ResMut<FrameKeys>) {
    if input.0.len() > 1 && frame.replacement.is_none() {
        let mut events = std::mem::take(&mut input.0).into_iter();
        input.0.extend(events.next());
        frame.replacement = Some(events);
    }
}

pub(crate) fn reset_budget(mut keys: ResMut<FrameKeys>) {
    keys.used = 0;
}

/// One schedule owns the change ticks of the picker queue. A frontend may
/// reach it between two actions, not just at the end of the agent loop.
#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ReconcileInput;

/// Reconcile pending pickers, questions and input focus before a synchronous
/// screen read. This does not redraw the transcript or advance the agent loop.
pub fn refresh_input(world: &mut World) {
    if world.contains_resource::<TuiView>() {
        world.run_schedule(ReconcileInput);
    }
}

/// Frontend input to dispatch now, rather than queue for the next frame.
#[derive(Debug)]
pub enum InputBatch {
    /// Paste the text. Optionally press Enter on the same input.
    Paste { text: String, submit: bool },
    /// Press keys in order, following any changes of focus they make.
    Keys(Vec<KeyPress>),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Route {
    agent: Entity,
    focus: Option<Entity>,
    editor: Entity,
    answering: Option<Entity>,
    picker: Option<(Entity, bool)>,
}

impl Route {
    fn current(world: &mut World) -> Option<Self> {
        let agent = world.get_resource::<ShownAgent>()?.0?;
        world.get::<rig_ecs::agent::Agent>(agent)?;
        let mut showing = world.query::<(Entity, &PickerInput)>();
        let mut choices = showing.iter(world);
        let picker = choices
            .next()
            .map(|(entity, state)| (entity, state.in_input()));
        if choices.next().is_some() {
            return None;
        }
        let focus = world.get_resource::<KeyFocus>()?.0;
        let mut editors = world.query::<(Entity, &Editor, Has<MainEditor>)>();
        let (editor, input, _) = match focus {
            Some(panel) if editors.get(world, panel).is_ok() => editors.get(world, panel).ok()?,
            Some(_) if !matches!(picker, Some((_, false))) => return None,
            _ => editors.iter(world).find(|(.., main)| *main)?,
        };
        Some(Self {
            agent,
            focus,
            editor,
            answering: input.answering(),
            picker,
        })
    }
}

#[derive(Resource)]
pub(crate) struct PasteGuard {
    route: Route,
    enter: bool,
}

/// A filter may move focus or swallow a paste. Do not submit an unrelated draft.
pub(crate) fn protect_paste(world: &mut World) {
    let route = Route::current(world);
    let guard = world.resource::<PasteGuard>();
    let events = &world.resource::<PendingInput>().0;
    let intact = match events.as_slice() {
        [KeyInput::Event(Event::Paste(_))] => !guard.enter,
        [KeyInput::Event(Event::Key(key))] => guard.enter && *key == KeyEvent::from(KeyCode::Enter),
        _ => false,
    };
    if !intact || route != Some(guard.route) {
        world.resource_mut::<PendingInput>().0.clear();
        world.remove_resource::<PasteGuard>();
    }
}

/// Dispatches a batch through [`TuiKeys`] in `Update`, after terminal input.
/// Refuses a missing or busy view, a pending copy or insufficient frame budget.
/// It is nobody's own hand: it stops at a question only those answer
/// ([`MinProvenance::Physical`]), whose selection, ticks and text it leaves.
/// A filtered or redirected paste with submit can stop partway through. No
/// remaining keys are queued and earlier input is not rolled back.
pub fn dispatch_input(world: &mut World, batch: InputBatch) -> Result<(), &'static str> {
    if !world.contains_resource::<TuiView>()
        || !world
            .get_resource::<Schedules>()
            .is_some_and(|s| s.contains(TuiKeys))
    {
        return Err("No terminal view available for input.");
    }
    if !world.resource::<PendingInput>().0.is_empty() {
        return Err("Earlier terminal input is still pending.");
    }
    let count = match &batch {
        InputBatch::Keys(keys) => keys.len(),
        InputBatch::Paste { submit, .. } => 1 + usize::from(*submit),
    };
    if count > KEYS_PER_FRAME - world.resource::<FrameKeys>().used {
        return Err("Not enough input budget left this frame.");
    }
    refresh_input(world);
    let mut queue = VecDeque::with_capacity(count);
    let synthetic = |event| (KeyInput::Event(event), KeyOrigin::Synthetic);
    let dispatch = match batch {
        InputBatch::Paste { text, submit } => {
            queue.push_back(synthetic(Event::Paste(text)));
            if submit {
                queue.push_back(synthetic(Event::Key(KeyCode::Enter.into())));
            }
            Dispatch::Paste(Route::current(world).ok_or("No destination for paste.")?)
        }
        InputBatch::Keys(keys) => {
            queue
                .extend(keys.into_iter().map(|press| {
                    synthetic(Event::Key(KeyEvent::new(press.code, press.modifiers)))
                }));
            Dispatch::Keys
        }
    };
    let result = run_queue(world, queue, dispatch);
    refresh_input(world);
    result
}

/// Runs [`TuiKeys`] for each item of the frame's [`PendingInput`], in
/// order, with that item alone in them; what a run leaves goes next. A run
/// that changed the input's text ends the reading of the transcript: the
/// selection goes. Past [`KEYS_PER_FRAME`], or after a drag's release but a
/// frame's first item (so the frame copies the drag), the rest waits for the next
/// frame, which it wakes.
pub(crate) fn run_keys(world: &mut World) {
    if world
        .get_resource::<PendingInput>()
        .is_none_or(|events| events.0.is_empty())
    {
        return;
    }
    world.init_resource::<TerminalQueue>();
    let queue = world.resource_scope(|world, mut queue: Mut<TerminalQueue>| {
        queue.take(&mut world.resource_mut::<PendingInput>())
    });
    let _ = run_queue(world, queue, Dispatch::Queued);
}

enum Dispatch {
    Queued,
    Keys,
    Paste(Route),
}

fn run_queue(
    world: &mut World,
    mut queue: VecDeque<(KeyInput, KeyOrigin)>,
    dispatch: Dispatch,
) -> Result<(), &'static str> {
    let immediate = !matches!(dispatch, Dispatch::Queued);
    let mut main = world.query_filtered::<&Editor, With<MainEditor>>();
    let mut panes = world.query_filtered::<&mut TranscriptView, With<MainPane>>();
    // A burst routed to a panel can leave a large draft untouched. Keep one
    // snapshot until an event actually changes it, never across batches.
    let mut text = None;
    world.resource_mut::<FrameKeys>().withheld = false;
    while let Some((item, origin)) = queue.pop_front() {
        let done = world.resource::<FrameKeys>().used;
        let view = world.get_resource::<TuiView>();
        let copying = matches!(
            view.and_then(|view| view.selection.as_ref()),
            Some(Selection::CopyPending(_))
        );
        if done == KEYS_PER_FRAME || ((immediate || done > 0) && copying) {
            if immediate {
                return Err("Input interrupted by pending copy or frame limit.");
            }
            queue.push_front((item, origin));
            world.resource_scope(|world, mut waiting: Mut<TerminalQueue>| {
                waiting.put_back(&mut world.resource_mut::<PendingInput>(), queue);
            });
            if let Some(wake) = world.get_resource::<Wake>() {
                wake.wake();
            }
            return Ok(());
        }
        if let Dispatch::Paste(route) = dispatch {
            let enter = matches!(item, KeyInput::Event(Event::Key(_)));
            if enter && Route::current(world) != Some(route) {
                return Err("Input changed after paste. Not submitting.");
            }
            world.insert_resource(PasteGuard { route, enter });
        }
        let mut frame = world.resource_mut::<FrameKeys>();
        frame.used += 1;
        frame.reported = (origin == KeyOrigin::Terminal).then(|| item.clone());
        let mut next = Some(item);
        let waiting = queue.len();
        while let Some(event) = next {
            world.resource_mut::<PendingInput>().0.push(event);
            if text.is_none() {
                text = main.single(world).ok().map(|input| input.text().to_owned());
            }
            world.run_schedule(TuiKeys);
            if main.single(world).ok().map(Editor::text) != text.as_deref() {
                text = None;
                for mut transcript in panes.iter_mut(world) {
                    if transcript.selected.is_some() {
                        transcript.selected = None;
                    }
                }
            }
            let pushed = world.resource_mut::<PendingInput>().0.split_off(0);
            queue.extend(pushed.into_iter().map(|item| (item, KeyOrigin::Synthetic)));
            let mut frame = world.resource_mut::<FrameKeys>();
            // Only the first item of a replacement can be the one reported.
            frame.reported = None;
            next = frame.replacement.as_mut().and_then(Iterator::next);
        }
        world.resource_mut::<FrameKeys>().replacement = None;
        if immediate && world.resource::<FrameKeys>().withheld {
            world.remove_resource::<PasteGuard>();
            return Err(HANDS_ONLY);
        }
        if matches!(dispatch, Dispatch::Paste(_))
            && (world.remove_resource::<PasteGuard>().is_none() || queue.len() != waiting)
        {
            return Err("Paste or submission interrupted by an input filter.");
        }
        // Run synthetic input after the whole replacement, before the old queue.
        queue.rotate_left(waiting);
    }
    Ok(())
}

/// Notes the [`InputContext`] for the next key's filters, and after the
/// frame's keys.
pub(crate) fn note_input_context(
    (view, main): (Res<TuiView>, Query<&TranscriptView, With<MainPane>>),
    showing: Query<(Entity, &PickerInput)>,
    focus: Res<KeyFocus>,
    panels: Query<(), With<TuiPanel>>,
    choices: Choices,
    (editors, sources): (
        Query<(Entity, &Editor, Has<MainEditor>)>,
        Query<&CompletionSource>,
    ),
    mut state: ResMut<InputContext>,
) {
    let main_editor = editors.iter().find(|(.., main)| *main);
    let typed = main_editor.and_then(|(_, input, _)| complete::typed(input, &sources));
    let focused = focus.0.filter(|panel| editors.contains(*panel));
    let editor = focused.or(main_editor.map(|(entity, ..)| entity));
    let scope = match focus.0 {
        Some(panel) if panels.contains(panel) => KeyScope::Panel(panel),
        _ if main.iter().any(|view| view.selected.is_some()) => KeyScope::Transcript,
        _ => KeyScope::Input,
    };
    let choosing = showing.iter().next();
    // The list and the question are the keys' only in the editor that has
    // them: the list is the main editor's, the question its answer's.
    let keyed = editor.and_then(|keyed| editors.get(keyed).ok());
    let held = keyed.and_then(|(_, input, _)| input.answering());
    let answering = choosing
        .filter(|(ask, c)| c.in_input() && held == Some(*ask))
        .map(|(e, _)| e);
    let picker = choosing.filter(|(_, c)| !c.in_input());
    let picking = picker.map(|(e, _)| e);
    let selection =
        picker.and_then(|(entity, choosing)| choices.shown(entity)?.selection(choosing));
    let completion = keyed
        .filter(|(.., main)| *main)
        .and_then(|(_, input, _)| view.completion.open_for(input));
    state.set_if_neq(InputContext {
        scope,
        editor,
        completion: completion.cloned(),
        typed,
        answering,
        picking,
        selection,
    });
}

/// The frame's services and choice state, shared by key bindings and
/// built-in actions. Commands are applied after dispatch, before the next key.
#[derive(SystemParam)]
pub(crate) struct Context<'w, 's> {
    bindings: Query<'w, 's, (Entity, &'static KeyBinding, Option<&'static InputAction>)>,
    focus: ResMut<'w, KeyFocus>,
    panels: Query<'w, 's, &'static TuiPanel>,
    shown: Res<'w, ShownAgent>,
    active: Query<'w, 's, (), With<ActiveTurn>>,
    scratch: Option<Res<'w, Scratch>>,
    processes: Option<Res<'w, Processes>>,
    wake: Res<'w, Wake>,
    history: Res<'w, PromptHistory>,
    choices: Choices<'w, 's>,
    showing: Query<'w, 's, (Entity, &'static mut PickerInput)>,
    trust: Trust<'w, 's>,
    commands: Commands<'w, 's>,
}

/// What an input nobody's hand gave is told where only the person's own keys
/// count.
const HANDS_ONLY: &str = "The open question needs the person's own keys. Ask them to answer it.";

/// Which questions only the person's own keys answer, and the right to say
/// that they did.
#[derive(SystemParam)]
struct Trust<'w, 's> {
    front: Option<Res<'w, TerminalFront>>,
    asks: Query<'w, 's, (Option<&'static MinProvenance>, Has<HoldOf>), With<Ask>>,
    frame: ResMut<'w, FrameKeys>,
}

impl Trust<'_, '_> {
    /// Whether an input of `origin` is to leave `shown` alone: a question that
    /// needs the person's own keys. It is then reported to whoever sent it.
    fn withholds(&mut self, shown: Entity, origin: KeyOrigin) -> bool {
        let withheld = origin == KeyOrigin::Synthetic
            && self.asks.get(shown).is_ok_and(|(explicit, held)| {
                effective_provenance(explicit, held) == MinProvenance::Physical
            });
        self.frame.withheld |= withheld;
        withheld
    }

    /// Picks `chosen` on `shown`, attested when the person's own key did it.
    fn pick(
        &self,
        commands: &mut Commands,
        shown: Entity,
        chosen: Option<Chosen>,
        origin: KeyOrigin,
    ) {
        match self.front.as_deref() {
            Some(TerminalFront(front)) if origin == KeyOrigin::Terminal => {
                front.pick(commands, shown, chosen);
            }
            _ => commands.trigger(Pick::person(shown, chosen)),
        }
    }
}

impl Context<'_, '_> {
    /// Where the keys go besides the global bindings: the focused panel
    /// while it is one, else the transcript while the person is `reading`
    /// it, else the input.
    fn scope(&mut self, reading: bool) -> KeyScope {
        if let Some(panel) = self.focus.0.filter(|panel| self.panels.contains(*panel)) {
            return KeyScope::Panel(panel);
        }
        if self.focus.0.is_some() {
            self.focus.0 = None;
        }
        if reading {
            KeyScope::Transcript
        } else {
            KeyScope::Input
        }
    }
}

/// What a built-in key changes: the view, the input, and the transcript
/// pane the keys act on, the one with the [`KeyFocus`] or else the main
/// one. Its view is marked changed only when a key really changes it, as
/// plugins rerun on its changes.
pub(crate) struct Target<'a, 'w> {
    view: &'a mut TuiView,
    input: &'a mut Editor,
    /// The input's entity, if it is one.
    editor: Option<Entity>,
    /// Whether `input` is the main editor (not a panel's).
    main: bool,
    /// Whose hands the item being done came from.
    origin: KeyOrigin,
    /// Waiting user messages of the shown busy agent, oldest first, so Up on
    /// an empty main editor pops the newest back into the input.
    waiting: &'a mut Vec<(&'w Effect, Entity, &'w str)>,
    pane: Option<(Mut<'a, TranscriptView>, Mut<'a, PaneState>)>,
}

/// Does the [`PendingInput`] left of the key being done, in order.
pub(crate) fn read_input(
    mut events: ResMut<PendingInput>,
    mut view: ResMut<TuiView>,
    mut panes: Query<(Entity, &mut TranscriptView, &mut PaneState, Has<MainPane>)>,
    mut editors: Query<(Entity, &mut Editor, Has<MainEditor>)>,
    mut context: Context,
    waiting: Query<
        (Entity, &Effect, &Incoming, &ForAgent, &Decision),
        (
            Without<Outcome>,
            Without<Settled>,
            Without<SupersededBy>,
            Without<Holds>,
        ),
    >,
    (mut screen, mut focus, clock): (ResMut<TerminalSize>, ResMut<TerminalFocus>, Res<ClickClock>),
    (mut index, sources): (ResMut<FileIndex>, Sources),
) {
    // Taking the resources mutably marks them changed, and a frame with no
    // input must leave them as they are, or the view redraws every frame.
    if events.0.is_empty() {
        return;
    }
    let mut recallable = Vec::new();
    if let Some(agent) = context.shown.0.filter(|e| context.active.contains(*e)) {
        for (entity, effect, message, to, decision) in &waiting {
            if to.0 == agent
                && message.author == Author::user()
                && message.mode != DeliveryMode::Inform
                && !decision.is_decided()
            {
                let text = message.text().trim();
                if !text.is_empty() {
                    recallable.push((effect, entity, text));
                }
            }
        }
        recallable.sort_unstable_by_key(|(effect, ..)| effect.id());
    }
    // Keys typed with no editor to take them go nowhere.
    let mut none = Editor::default();
    for (done, item) in events.0.drain(..).enumerate() {
        // Forwarders can still add items after filter replacements were split.
        let main_editor = editors.iter().find(|(.., main)| *main);
        forget_changed_refusal(&mut view, main_editor.map(|(_, editor, _)| editor));
        if done > 0
            && let Some((_, input, _)) = main_editor
        {
            let renewed = (&sources, false);
            complete::update(
                &mut view,
                input,
                &mut index,
                renewed,
                &context.wake,
                &mut context.commands,
            );
        }
        let editor = context
            .focus
            .0
            .filter(|e| editors.contains(*e))
            .or(main_editor.map(|(e, ..)| e));
        let in_panel = editor.is_some() && editor == context.focus.0;
        let mut found = editor.and_then(|editor| editors.get_mut(editor).ok());
        let (input, main): (&mut Editor, bool) = match &mut found {
            Some((_, editor, main)) => (editor, *main),
            None => (&mut none, false),
        };
        let pane_entity = context
            .focus
            .0
            .filter(|e| panes.contains(*e))
            .or_else(|| panes.iter().find(|(.., m)| *m).map(|(e, ..)| e));
        let reading = panes
            .iter()
            .any(|(_, view, _, main)| main && view.selected.is_some());
        let pane = pane_entity
            .and_then(|p| panes.get_mut(p).ok())
            .map(|(_, v, s, _)| (v, s));
        // A forwarder's own item, or a filter's, is not what was reported.
        let origin = match &context.trust.frame.reported {
            Some(reported) if done == 0 && *reported == item => KeyOrigin::Terminal,
            _ => KeyOrigin::Synthetic,
        };
        let mut target = Target {
            view: &mut view,
            input,
            editor,
            main,
            origin,
            waiting: &mut recallable,
            pane,
        };
        let event = match item {
            KeyInput::Action(action) => {
                act(action, &mut target, &mut context);
                continue;
            }
            KeyInput::Event(Event::Key(key)) if key.kind == KeyEventKind::Release => {
                if let Some(release) = target.view.held.remove(&KeyPress::of(&key))
                    && context.bindings.contains(release.entity)
                {
                    context.commands.trigger(release);
                }
                continue;
            }
            KeyInput::Event(Event::Resize(width, height)) => {
                clear_mouse(target.view);
                screen.set_if_neq(TerminalSize(Rect::new(0, 0, width, height)));
                continue;
            }
            KeyInput::Event(event @ (Event::FocusGained | Event::FocusLost)) => {
                focus.set_if_neq(TerminalFocus(Some(event == Event::FocusGained)));
                continue;
            }
            KeyInput::Event(Event::Mouse(mouse)) => {
                let wheel = matches!(mouse.kind, ScrollUp | ScrollDown);
                let listed = context.focus.0.is_none()
                    && main
                    && target.view.completion.open_for(target.input).is_some();
                if wheel && (listed || context.showing.iter().any(|(_, c)| !c.in_input())) {
                    let code = if mouse.kind == ScrollUp {
                        KeyCode::Up
                    } else {
                        KeyCode::Down
                    };
                    Event::Key(code.into())
                } else {
                    // A focused cover without a transcript hides the fallback pane.
                    let cover = context
                        .focus
                        .0
                        .and_then(|e| context.panels.get(e).ok())
                        .is_some_and(|p| matches!(p.placement, crate::Placement::Cover));
                    let scroll = target
                        .pane
                        .filter(|_| !cover || pane_entity == context.focus.0);
                    moused(mouse, &clock, target.view, scroll.map(|(_, state)| state));
                    continue;
                }
            }
            KeyInput::Event(event) => event,
        };
        clear_mouse(target.view);
        // A picker takes both keys and pastes, ending any pending sequence.
        // Questions answered in the input leave both to the editor.
        let picker = context.showing.iter_mut().find(|(_, c)| !c.in_input());
        if let Some((entity, mut choosing)) = picker {
            target.view.pending.clear();
            if context.trust.withholds(entity, origin) {
                continue;
            }
            let shown = context.choices.shown(entity);
            if let Event::Paste(text) = event {
                choosing
                    .filter
                    .push_str(text.lines().next().unwrap_or_default());
                choosing.selected = shown.map_or(0, |s| s.found_row(&choosing));
            } else if let Event::Key(key) = event
                && let Some(shown) = shown
                && let Some(chosen) = pick::choice_key(key, &mut choosing, &shown)
            {
                // Include ticks from earlier keys in this frame.
                if shown.multiple {
                    context
                        .commands
                        .entity(entity)
                        .try_insert(Ticked(choosing.ticked.clone()));
                }
                close(entity, chosen, &mut target, &mut context);
            }
        } else if let Some(ask) = target.input.answering()
            && context.trust.withholds(ask, origin)
        {
            // What is typed there is the person's answer.
        } else if let Event::Paste(text) = event {
            // Paste whole, including newlines. A panel without an editor reads the event itself.
            if in_panel || !matches!(context.scope(reading), KeyScope::Panel(_)) {
                clipboard::paste_text(target.input, &text);
                target.view.pasted |= main && !text.is_empty();
            }
        } else if let Event::Key(key) = event {
            pressed(key, (reading, in_panel), &mut target, &mut context);
        }
    }
    let main = editors
        .iter()
        .find_map(|(_, editor, main)| main.then_some(editor));
    forget_changed_refusal(&mut view, main);
}

/// Forgets the refused command once the main input no longer holds it
/// unchanged, so a line cleared and typed again is a command again.
fn forget_changed_refusal(view: &mut TuiView, main: Option<&Editor>) {
    if view.refused.is_some() && view.refused.as_deref() != main.map(Editor::text) {
        view.refused = None;
    }
}

fn clear_mouse(view: &mut TuiView) {
    view.selection = None;
    view.click_streak = None;
}

/// Scrolls `pane` on the wheel, and follows a drag of the left button.
fn moused(mouse: MouseEvent, clock: &ClickClock, view: &mut TuiView, pane: Option<Mut<PaneState>>) {
    let at = Position::new(mouse.column, mouse.row);
    match mouse.kind {
        ScrollUp | ScrollDown => {
            clear_mouse(view);
            let Some(mut pane) = pane else { return };
            match mouse.kind {
                ScrollUp => pane.scroll.up(3), // Rows a notch of the wheel.
                _ => pane.scroll.down(3),
            }
        }
        MouseEventKind::ScrollLeft
        | MouseEventKind::ScrollRight
        | MouseEventKind::Down(MouseButton::Right | MouseButton::Middle) => clear_mouse(view),
        MouseEventKind::Down(MouseButton::Left) => {
            let streak = ClickStreak::press(
                view.click_streak,
                at,
                view.surfaces.surface_at(at),
                clock.now(),
            );
            view.click_streak = Some(streak);
            view.selection = Some(Selection::Dragging(Gesture {
                from: at,
                to: at,
                unit: streak.unit(),
            }));
        }
        MouseEventKind::Drag(MouseButton::Left) | MouseEventKind::Up(MouseButton::Left) => {
            let Some(Selection::Dragging(mut drag)) = view.selection else {
                return;
            };
            drag.to = at;
            if matches!(mouse.kind, MouseEventKind::Drag(_)) {
                view.selection = Some(Selection::Dragging(drag));
            } else {
                if drag.from != drag.to {
                    view.click_streak = None;
                }
                view.selection = (drag.from != drag.to || drag.unit != SelectUnit::Char)
                    .then_some(Selection::CopyPending(drag));
            }
        }
        _ => {}
    }
}

/// The status line item saying what the last drag copied.
pub(crate) const COPIED: StatusItem = StatusItem::new("copied", Side::Left, 95, 20);

/// Shows `Copied N lines`, N the lines of the text a drag copied, while
/// it stays selected, so it goes with the selection.
pub(crate) fn show_copied(view: Res<TuiView>, mut status: ResMut<AppStatus>) {
    let copied = match &view.selection {
        Some(Selection::Done(done)) => Some(done.text.lines().count()),
        _ => None,
    };
    let text = match copied {
        None => String::new(),
        Some(1) => "Copied 1 line".to_owned(),
        Some(lines) => format!("Copied {lines} lines"),
    };
    let shown = status.0.iter().find(|item| item.name == COPIED.name);
    if shown.map(|item| item.text.as_str()).unwrap_or_default() != text {
        status.0.show(COPIED.says(text, Tone::Green));
    }
}

/// Handles a key pressed with no picker or question shown: a binding's,
/// the next of a binding of several, else a character typed into the
/// input, or into the editor of the panel with the keys (`in_panel`). With
/// a panel focused, Esc that it does not bind gives the keys back to the
/// input.
fn pressed(
    key: KeyEvent,
    (reading, in_panel): (bool, bool),
    target: &mut Target,
    context: &mut Context,
) {
    let Target { view, input, .. } = target;
    let press = KeyPress::of(&key);
    let scope = context.scope(reading);
    let bindings = context
        .bindings
        .iter()
        .map(|(entity, binding, _)| (entity, binding));
    view.pending.push(press);
    let found = keys::lookup(bindings, &view.pending, scope);
    if found == Found::Partial {
        return;
    }
    let sequence = view.pending.len() > 1;
    view.pending.clear();
    let Found::Binding(entity) = found else {
        if sequence {
            return;
        }
        match scope {
            KeyScope::Panel(_) if press.code == KeyCode::Esc => context.focus.0 = None,
            KeyScope::Panel(_) if !in_panel => {}
            _ => {
                if let Some(character) = press.typed() {
                    input.insert_char(character);
                }
            }
        }
        return;
    };
    let Ok((_, binding, action)) = context.bindings.get(entity) else {
        return;
    };
    // A press that dismissed an overlay must not become a stop when held.
    // Bindings that track releases also handle only the initial press.
    if key.kind == KeyEventKind::Repeat
        && (binding.releases || matches!(action, Some(InputAction::Stop)))
    {
        return;
    }
    match action.copied() {
        Some(action) => act(action, target, context),
        None => {
            let event = KeyPressed {
                entity,
                agent: context.shown.0,
                released: false,
            };
            if binding.releases && !sequence {
                view.held.insert(
                    press,
                    KeyPressed {
                        released: true,
                        ..event
                    },
                );
            }
            context.commands.trigger(event);
        }
    }
}

/// Does what a built-in key does. With a turn running, Enter steers it and
/// Tab queues a follow-up. Esc interrupts the agent: it stops its turn,
/// or, idle, what a plugin stops on it, such as a rebuild.
fn act(action: InputAction, target: &mut Target, context: &mut Context) {
    use InputAction as Do;
    let Target {
        view,
        input,
        editor,
        main,
        waiting,
        pane,
        origin,
    } = target;
    let origin = *origin;
    if let Some(ask) = input.answering()
        && context.trust.withholds(ask, origin)
    {
        return;
    }
    if *main && view.completion.handle(action, input) {
        return;
    }
    // A question answered in the input: Enter answers it, Esc refuses it,
    // in the editor that holds its answer.
    let agent = context.shown.0;
    let editing = context
        .showing
        .iter()
        .find(|(_, choosing)| choosing.in_input())
        .map(|(entity, _)| entity);
    let answering = editing.filter(|ask| input.answering() == Some(*ask));
    if let Some(ask) = answering
        && matches!(action, Do::Send | Do::Stop)
    {
        let answer = (action == Do::Send).then(|| Chosen::text(input.take_answer()));
        return close(ask, answer, target, context);
    }
    // The agent's question is being answered in another editor, however it
    // was first shown: a panel's editor keeps its text and says where to
    // answer.
    let answered_elsewhere = !*main
        && editing
            .is_some_and(|ask| answering.is_none() && context.choices.takes_line_of(ask, agent));
    let commands = &mut context.commands;
    match action {
        Do::Clear => input.clear(),
        Do::Exit if input.is_empty() => commands.trigger(Exit(ExitReason::Quit)),
        Do::Exit => {}
        Do::NewLine => input.insert_char('\n'),
        Do::LineStart => input.home(),
        Do::LineEnd => input.end(),
        Do::Left => input.left(),
        Do::Right => input.right(),
        Do::WordLeft => input.word_left(),
        Do::WordRight => input.word_right(),
        Do::Backspace => input.backspace(),
        Do::Delete => input.delete(),
        Do::DeleteWordBefore => input.delete_word_before(),
        Do::DeleteWordAfter => input.delete_word_after(),
        Do::DeleteToLineStart => input.delete_to_line_start(),
        Do::DeleteToLineEnd => input.delete_to_line_end(),
        Do::Up | Do::LineUp => {
            // Cancel the original so editing and re-sending replaces it.
            if *main
                && answering.is_none()
                && input.is_empty()
                && let Some((_, entity, text)) = waiting.pop()
            {
                commands
                    .entity(entity)
                    .try_insert_if_new(Outcome::custom("recalled"));
                input.set(text);
            } else {
                input.up_from(&context.history.entries, action == Do::Up);
            }
        }
        Do::Down | Do::LineDown => input.down(&context.history.entries),
        Do::ScrollUp | Do::ScrollDown | Do::PageUp | Do::PageDown => {
            if let Some((_, state)) = pane {
                let page = state.page();
                match action {
                    Do::ScrollUp => state.scroll.up(1),
                    Do::ScrollDown => state.scroll.down(1),
                    Do::PageUp => state.scroll.up(page),
                    _ => state.scroll.down(page),
                }
            }
        }
        Do::Tab if !agent.is_some_and(|e| context.active.contains(e)) || answering.is_some() => {
            input.stop_browsing()
        }
        Do::Tab | Do::Send => {
            // Refuse before Enter can turn a trailing `\` into a newline.
            if answered_elsewhere {
                commands.write_message(Notice::info(agent, ANSWER_FIRST));
                return;
            }
            if action == Do::Send && input.continue_line() {
                return;
            }
            let state = pane.as_mut().map(|(_, state)| &mut **state);
            let queue = action == Do::Tab;
            send(view, input, state, agent, commands, queue);
        }
        Do::Stop => {
            if let Some(entity) = agent {
                commands.trigger(StopTurn::new(entity));
            }
        }
        Do::PasteImage => {
            let Some(images) = context.scratch.as_deref().and_then(Scratch::images) else {
                let why = "This session keeps no files to paste an image into.";
                commands.write_message(Notice::info(agent, why));
                return;
            };
            let launcher = context
                .processes
                .as_deref()
                .map(Processes::launcher)
                .unwrap_or_default();
            if let Some(editor) = *editor {
                clipboard::paste(images, launcher, (editor, &context.wake), commands);
            }
        }
        Do::SelectUp | Do::SelectDown => {
            if let Some((transcript, state)) = pane {
                select(action == Do::SelectUp, transcript, state);
            }
        }
        Do::Deselect => {
            if let Some((transcript, _)) = pane
                && transcript.selected.is_some()
            {
                transcript.selected = None;
            }
        }
        Do::AnswerInline(number) => {
            answer_inline(usize::from(number), target, context);
        }
        Do::DismissInline => {
            if let Some(&ask) = view.inline.first()
                && !context.trust.withholds(ask, origin)
            {
                view.inline.remove(0);
                context.trust.pick(commands, ask, None, origin);
            }
        }
    }
}

/// What a panel's editor says when its text would answer a question held
/// in the main input.
const ANSWER_FIRST: &str =
    "A question is waiting in the main input: answer it there before you send this.";

/// Answers a picker or question with `chosen`, `None` refusing it, and
/// shows the next one (putting back the draft when one was in the input).
/// The next one is the `main` input's to answer: closed from a panel's
/// editor, [`pick::queue_choices`] shows it there this frame.
fn close(ask: Entity, chosen: Option<Chosen>, target: &mut Target, context: &mut Context) {
    context
        .trust
        .pick(&mut context.commands, ask, chosen, target.origin);
    target.view.queue.retain(|&queued| queued != ask);
    if target.main {
        return pick::show_first(
            target.view,
            &context.choices,
            (&context.showing, target.input),
            &mut context.commands,
        );
    }
    if target.input.answering() == Some(ask) {
        target.input.drop_question();
    }
    pick::take_down(ask, &mut context.commands);
}

/// Moves the selection up or down the items of the pane laid out last:
/// up from none selects the newest, down past the newest selects none. The
/// item selected is brought on screen.
fn select(up: bool, transcript: &mut Mut<TranscriptView>, state: &mut Mut<PaneState>) {
    let selected = {
        let items = state.transcript.marks_in().map(|(item, _)| item);
        let mut items = items.filter(|item| selectable(item)).peekable();
        let mut previous = None;
        while let Some(item) = items.next_if(|item| Some(*item) != transcript.selected.as_ref()) {
            previous = Some(item);
        }
        if up {
            previous.or_else(|| items.next())
        } else {
            items.nth(1)
        }
        .cloned()
    };
    if let Some(item) = &selected {
        state.scroll.to(item.clone(), ItemRow::Reveal);
    }
    if transcript.selected != selected {
        transcript.selected = selected;
    }
}

/// Answers the question shown beside the work with its choice `number`,
/// counted from 1, or after its choices, when it takes text, takes the
/// input for its answer.
fn answer_inline(number: usize, target: &mut Target, context: &mut Context) {
    let Some(&ask) = target.view.inline.first() else {
        return;
    };
    if context.trust.withholds(ask, target.origin) {
        return;
    }
    let Some(shown) = context.choices.shown(ask) else {
        return;
    };
    let Some(index) = number.checked_sub(1) else {
        return;
    };
    if index < shown.items.len() {
        target.view.inline.remove(0);
        let chosen = Some(Chosen::item(index));
        context
            .trust
            .pick(&mut context.commands, ask, chosen, target.origin);
    } else if index == shown.items.len() && shown.free_text && context.showing.is_empty() {
        target.view.inline.remove(0);
        target.view.queue.insert(0, ask);
        // From a panel's editor, the main input takes it this frame.
        if target.main {
            pick::show_first(
                target.view,
                &context.choices,
                (&context.showing, target.input),
                &mut context.commands,
            );
        }
    }
}

/// Sends the input to `agent`, the one shown, as the user's [`Deliver`]: a
/// slash command, or a message that starts a turn, or steers the running
/// one, or is queued for after it with `queue`. A refused command sent
/// again unchanged is a message. The prompt history records it, and the
/// pane the keys act on follows the newest output.
pub(crate) fn send(
    view: &mut TuiView,
    input: &mut Editor,
    pane: Option<&mut PaneState>,
    agent: Option<Entity>,
    commands: &mut Commands,
    queue: bool,
) {
    let Some(entity) = agent else {
        return;
    };
    if input.text().trim().is_empty() {
        return;
    }
    let text = input.take();
    input.sent(text.clone());
    commands.write_message(Sent(text.clone()));
    if let Some(pane) = pane {
        pane.scroll.follow();
    }
    let mode = if queue {
        DeliveryMode::Queue
    } else {
        DeliveryMode::Steer
    };
    let refused = view.refused.take().as_ref() == Some(&text);
    let typed = Deliver::new(entity, text, mode);
    commands.trigger(if refused { typed.literal() } else { typed });
}

#[cfg(test)]
mod tests;
