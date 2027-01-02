//! The terminal view: the front ([`FRONT`]) of a run where someone sits at
//! the terminal ([`Invoked::interactive`](rig_harness::prelude::Invoked::interactive)).
//! It reads agent components, keeps its own state in resources and
//! components, and sends the same requests any other view would. It never
//! owns the app's loop: a thread reads the terminal and wakes the loop,
//! `PreUpdate` handles input one key at a time ([`TuiKeys`]), and
//! `PostUpdate` lays out and draws a frame only when something drawn
//! changed ([`TuiSystems`]). It shows every plugin's pickers and every
//! agent's questions, one at a time ([`PickerInput`]). All of this exists in
//! every run, also under another front such as `--print`, which never draws
//! a frame. [`ratatui`] and [`crossterm`] are re-exported so a plugin uses
//! the same versions.
//!
//! Drag to copy text, double-click for a word, path or URL, triple-click
//! for a logical line, or click four times for a nonblank transcript block.
//!
//! [`TuiPlugin`] is [`TuiViewPlugin`] plus [`DefaultScreenPlugin`];
//! [`TuiPlugins`] adds it with the parts a user may leave out, such as
//! the [`status`] line, the [`hints`], the terminal's title ([`title`])
//! and the [`sticky`] prompt bar.
//! Where a plugin hooks in:
//!
//! - **Panels:** [`TuiPanel`], drawn in [`TuiSystems::Draw`] ([`panel`]);
//!   [`RequestRedraw`] for a frame, [`TerminalSize`] for the screen.
//! - **Transcripts:** [`TranscriptPane`] over the [`ShownAgent`], another
//!   agent or a conversation, with its [`TranscriptView`], [`ScrollTo`],
//!   [`DrawnTranscript`] and [`TranscriptLayout`] ([`pane`]); [`ShowAgent`]
//!   shows another agent; [`Replaced`] keeps entries taken out of an
//!   agent's conversation on screen.
//! - **Looks:** [`TranscriptRender`] for tool calls, notes, content
//!   blocks, asides, message text and decorations; [`BuildFailedLooks`].
//! - **Status line:** [`StatusItems`], [`AppStatus`] ([`status`]); the
//!   [`StatusLinePlugin`](status::StatusLinePlugin) draws it under the input.
//! - **Keys:** [`KeyBinding`], [`KeyFocus`] ([`keys`]); [`KeyHint`] over
//!   the input ([`hints`]); [`PendingInput`] in [`InputSystems::Filter`]
//!   for keys before any binding, with the [`InputContext`].
//! - **Input:** [`Editor`], [`MainEditor`], [`PromptHistory`],
//!   [`CompletionSource`].
//! - **The terminal:** [`RunInTerminal`], [`TerminalWrite`],
//!   [`CopyToClipboard`], [`TuiFrame`], [`TerminalFocus`]; a test draws to a
//!   [`TuiTestScreen`].
//! - **Same-looking text:** [`markdown`], [`wrap`], [`diff`], [`highlight`],
//!   [`text_rows`], and
//!   the colors of what each thing is and the flat surfaces of panels,
//!   [`Theme`].

mod clipboard;
mod complete;
pub mod diff;
mod editor;
pub mod highlight;
pub mod hints;
mod history;
mod input;
mod jsonl;
pub mod keys;
pub mod markdown;
pub mod pane;
pub mod panel;
mod pick;
mod render;
mod renderers;
mod screen;
mod selection;
pub mod status;
pub mod sticky;
#[cfg(feature = "window")]
mod surface;
mod terminal;
mod theme;
pub mod title;
mod transcript;
mod view;
#[cfg(feature = "window")]
mod window;
pub use rig_markdown::wrap;

/// Presents the shared Rig TUI screen in a direct `bevy_terminal_ratatui`
/// graphical window.
///
/// Enable alongside [`crate::TuiPlugin`] and use [`rig_harness::run()`] so
/// `--window` installs the graphical runner only for the interactive front.
///
/// By default the terminal fills and centers inside the primary window's camera
/// viewport. Any plugin may host the same surface inside a constrained Bevy UI
/// container by adding [`WindowPlugin::surface_slot`] to a UI [`bevy::prelude::Node`].
#[cfg(feature = "window")]
#[derive(Default)]
pub struct WindowPlugin;

/// Whether the running session has a window or attached terminal, and since when.
#[derive(Event, Resource, Clone, Copy)]
pub enum WindowPresence {
    /// No view is attached.
    Closed,
    /// Ignore input from before the view reopened.
    Shown(std::time::Instant),
}

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_ecs::schedule::common_conditions::any_match_filter;
use rig_ecs::stage::AgentLoop;
use rig_harness::prelude::launcher::{BUILD_ORIGIN, Refused};
use rig_harness::prelude::{
    Answerer, AppCliExt, AppKeepsExt, AppPluginExt, Front, RigHome, ShownAgent,
};

#[cfg(feature = "window")]
pub use bevy_terminal_ratatui::prelude::{RatatuiTerminal, TerminalRenderConfig, TerminalSizing};
pub use complete::{Candidate, Completion, CompletionKind, CompletionSource, CompletionTrigger};
pub use crossterm;
pub use editor::{Editor, MainEditor};
pub use hints::{AppKeyHintsExt, HintWhen, KeyHint};
pub use history::{HistorySystems, PromptHistory, Sent};
pub use input::{
    CommandPrefix, ForwardInput, InputBatch, InputContext, InputSystems, KeyInput, PendingInput,
    PrepareInput, TuiKeys, cancel_key_sequence, dispatch_input, refresh_input,
};
pub use keys::{
    AppKeyBindingsExt, EditorKeys, InputAction, KeyBinding, KeyFocus, KeyPress, KeyPressed,
    KeyScope, Keys, bind_input_keys, run_command,
};
pub use pane::{MainPane, PaneKeys, TranscriptPane, TranscriptSource};
pub use panel::{
    PanelCanvas, Placement, RedrawArea, RequestRedraw, TerminalSize, TuiPanel, TuiSystems,
};
pub use pick::{ChoiceAction, ChoiceKeys, ChoiceSystems, InlineStrip, PickerInput};
pub use ratatui;
pub use render::{TranscriptLayout, TuiFrame};
pub use renderers::{
    AsideRender, CallState, ChildCall, ContentKind, ContentRender, EntryRender, LookLine,
    OUTPUT_INDENT, RenderBatch, RenderContent, RenderInput, RenderKey, RenderOutput, RenderRequest,
    RenderRevision, RenderSystems, ToolRender, TranscriptRender, text_rows,
};
pub use screen::DefaultScreenPlugin;
pub use status::{
    AppStatus, AppStatusPartsExt, Side, StatusItem, StatusItems, StatusLine, StatusSystems, Tone,
};
#[cfg(feature = "window")]
pub use surface::{SurfaceEvents, TuiSurface, TuiSurfacePlugin};
pub use terminal::{
    CopyToClipboard, RunInTerminal, TerminalExit, TerminalFocus, TerminalWrite, TuiTestScreen,
};
pub use theme::Theme;
pub use transcript::{PastEffects, Replaced};
pub use view::positions::AgentPositions;
pub use view::{
    CallItem, DrawnLine, DrawnRow, DrawnTranscript, Highlight, ItemRow, LineSpan, MarkIn, RowWrap,
    ScrollTo, ShowAgent, TextMark, TranscriptItem, TranscriptView,
};
#[cfg(feature = "window")]
pub use window::{RigWindow, WindowFront, follow_winit, render_config, window_plugins};

/// The terminal view's name as a front.
pub const FRONT: &str = "tui";

/// The terminal view with its default screen ([`TuiViewPlugin`] plus
/// [`DefaultScreenPlugin`]). It owns the terminal when it is the run's
/// front: on an interactive terminal, unless another front's option was given.
#[derive(Default)]
pub struct TuiPlugin;

impl Plugin for TuiPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((TuiViewPlugin, DefaultScreenPlugin));
    }
}

/// The terminal view ([`TuiPlugin`]) with the parts the agent adds as
/// plugins of their own, each unless the app has it: the
/// [`StatusLinePlugin`](status::StatusLinePlugin), the
/// [`KeyHintsPlugin`](hints::KeyHintsPlugin), the
/// [`TerminalTitlePlugin`](title::TerminalTitlePlugin) and the
/// [`StickyPromptPlugin`](sticky::StickyPromptPlugin). For an app or a test
/// that adds the view itself; the agent adds each from the settings.
#[derive(Default)]
pub struct TuiPlugins;

impl Plugin for TuiPlugins {
    fn build(&self, app: &mut App) {
        app.ensure_plugin(TuiPlugin)
            .ensure_plugin(status::StatusLinePlugin)
            .ensure_plugin(hints::KeyHintsPlugin)
            .ensure_plugin(title::TerminalTitlePlugin)
            .ensure_plugin(sticky::StickyPromptPlugin);
    }

    // Each part is added once, so it is no harm to add this again.
    fn is_unique(&self) -> bool {
        false
    }
}

/// The terminal view without a screen: the terminal, the keys, the frame
/// and the widgets' systems, which draw whatever widgets are spawned. The
/// [`TuiPlugin`] adds it with the [`DefaultScreenPlugin`]; an app that
/// builds its own screen adds it alone.
#[derive(Default)]
pub struct TuiViewPlugin;

impl Plugin for TuiViewPlugin {
    fn build(&self, app: &mut App) {
        // What other plugins use is there in any run; without the
        // terminal, no frame is ever due.
        status::add(app);
        app.add_status_part(&input::COPIED, "Copied lines");
        // Spawned in `build`, so a plugin's `finish` may disable one.
        keys::add_built_in(app);
        renderers::add(app);
        app.add_systems(
            TranscriptRender,
            render_build_failed
                .in_set(BuildFailedLooks)
                .in_set(RenderSystems::Render),
        );
        // The notices shown and the unsent draft, in the session's files.
        app.keeps_files("tui");
        app.init_resource::<render::FrameLayout>()
            .init_resource::<TuiFrame>()
            .init_resource::<view::Notices>()
            .init_resource::<transcript::CallFacts>()
            .init_resource::<TerminalSize>()
            .init_resource::<Theme>()
            .init_resource::<PromptHistory>()
            .init_resource::<TerminalFocus>()
            .init_resource::<PendingInput>()
            .init_resource::<input::FrameKeys>()
            .add_systems(First, input::reset_budget)
            .init_resource::<selection::ClickClock>()
            .init_resource::<InputContext>()
            .add_message::<RequestRedraw>()
            .add_message::<RedrawArea>()
            .add_message::<Sent>()
            .add_message::<TerminalWrite>()
            .add_message::<CopyToClipboard>()
            .add_message::<PastEffects>()
            .configure_sets(
                TuiKeys,
                (
                    HistorySystems::Seed,
                    PrepareInput,
                    InputSystems::Filter.run_if(input::fresh_key),
                    ForwardInput,
                    InputSystems::Dispatch,
                )
                    .chain(),
            )
            .add_systems(
                TuiKeys,
                input::route_first
                    .after(InputSystems::Filter)
                    .before(ForwardInput)
                    .run_if(not(resource_exists::<input::PasteGuard>)),
            )
            .add_systems(PreUpdate, input::run_keys)
            .add_systems(
                TuiKeys,
                input::clear_events
                    .in_set(InputSystems::Dispatch)
                    .run_if(not(resource_exists::<view::TuiView>))
                    .ambiguous_with(input::read_input),
            )
            .configure_sets(
                PostUpdate,
                (
                    TuiSystems::Prepare,
                    TuiSystems::Layout,
                    TuiSystems::Fit,
                    TuiSystems::Draw.run_if(render::frame_due),
                    TuiSystems::Render.run_if(render::frame_due),
                )
                    .chain()
                    .after(StatusSystems::Edit),
            )
            .configure_sets(
                Update,
                (HistorySystems::Record, HistorySystems::Save).chain(),
            );
        app.add_front(Front::new(FRONT).on_terminal().shows_pickers());
    }

    /// Owns the terminal when the run is the terminal view's: any other
    /// front, such as a print run, has stdout for its own output.
    fn finish(&self, app: &mut App) {
        if !app.runs_front(FRONT) {
            return;
        }
        #[cfg(feature = "window")]
        if app
            .world()
            .contains_resource::<rig_harness::describe::WindowRunner>()
        {
            app.refuse_run("--window requires rig_harness::run instead of app.run()".into());
            return;
        }
        add_view(app);
        app.add_systems(PreStartup, history::load);
        #[cfg(feature = "window")]
        if app.world().contains_resource::<WindowFront>() {
            return;
        }
        #[cfg(unix)]
        if let Some(path) = std::env::var_os(rig_harness::harness_protocol::env::VIEW_CONTROL) {
            terminal::track_view(app, path.into());
        }
        app
            // A refused run exits after its first frame, its refusal on
            // stderr, which the full screen would hide.
            .add_systems(
                Startup,
                terminal::open_terminal.run_if(not(resource_exists::<Refused>)),
            )
            .add_systems(
                Last,
                terminal::keep_screen_on_reload.in_set(bevy_app::OnAppExitSystems),
            );
    }
}

/// Adds the view without a terminal: its input, keys, pickers, questions
/// and the transcript it lays out, driven by the keys put in
/// [`PendingInput`] and drawn only to a [`TuiTestScreen`]. The
/// [`TuiViewPlugin`] adds it in `finish` when the run's front is the
/// terminal view, then opens the terminal; a test adds it once, after the
/// plugin, and inserts a [`TuiTestScreen`] instead of a terminal.
pub fn add_view(app: &mut App) {
    app.world_mut()
        .spawn((Name::new("answerer:tui"), Answerer::default()));
    app.add_message::<rig_harness::watch::FileChanges>()
        .init_resource::<RigHome>()
        .init_resource::<ShownAgent>()
        .init_resource::<view::TuiView>()
        .init_resource::<complete::FileIndex>()
        .add_observer(clipboard::type_pasted)
        .add_observer(clipboard::warn_copy_missed)
        .add_observer(render::redraw_on_remove)
        .add_observer(render::redraw_on_hint::<Add<bevy_ecs::entity_disabling::Disabled>>)
        .add_observer(render::redraw_on_hint::<Remove<bevy_ecs::entity_disabling::Disabled>>)
        .add_systems(
            Startup,
            (
                view::load_notices,
                view::load_draft.run_if(not(resource_exists::<AgentPositions>)),
                keys::tell_refused.after(view::load_notices),
            ),
        )
        .add_systems(
            PostStartup,
            view::positions::load_draft.run_if(resource_exists::<AgentPositions>),
        )
        .add_systems(
            PreUpdate,
            view::positions::sync_position
                .before(input::run_keys)
                .run_if(resource_exists::<AgentPositions>),
        )
        .add_systems(
            input::ReconcileInput,
            (
                pick::queue_choices,
                pick::mark_highlighted,
                input::note_input_context,
            )
                .chain(),
        )
        .add_systems(TuiKeys, history::seed_shown.in_set(HistorySystems::Seed))
        .add_systems(
            PreUpdate,
            (
                (
                    input::receive_events.run_if(resource_exists::<input::TerminalInput>),
                    complete::receive_paths,
                )
                    .chain()
                    .before(input::run_keys),
                (pick::mark_highlighted, input::note_input_context)
                    .chain()
                    .after(input::run_keys),
            ),
        )
        .add_systems(
            TuiKeys,
            (
                input::note_input_context
                    .after(PrepareInput)
                    .before(InputSystems::Filter),
                input::protect_paste
                    .after(ForwardInput)
                    .before(InputSystems::Dispatch)
                    .run_if(resource_exists::<input::PasteGuard>),
                input::read_input.in_set(InputSystems::Dispatch),
                // The next key of the frame acts on the list for what this
                // one typed.
                complete::follow_input.after(InputSystems::Dispatch),
                // A picker opened by a binding owns the rest of the input burst.
                input::refresh_input
                    .after(InputSystems::Dispatch)
                    .run_if(any_match_filter::<Added<rig_harness::pick::Picker>>),
            ),
        )
        .add_systems(
            Update,
            (
                // A command typed this frame runs in the agent loop, so
                // its picker, its notices and a refusal come back in this
                // frame, and so does a question asked there.
                (
                    input::refresh_input.in_set(ChoiceSystems),
                    pick::follow_previews,
                    keys::arm_inline_keys,
                    view::collect_notices,
                )
                    .chain()
                    .after(AgentLoop),
                view::recall_messages
                    .after(AgentLoop)
                    .after(view::collect_notices),
                history::record.in_set(HistorySystems::Record),
                history::save_system(),
            ),
        )
        .add_systems(
            render::LayOut,
            (
                render::layout.run_if(terminal::has_screen.and_then(render::needs_redraw)),
                pane::lay_out_panes.run_if(render::frame_due),
            )
                .chain(),
        )
        .add_systems(
            PostUpdate,
            (
                terminal::run_in_terminal
                    .run_if(any_match_filter::<(With<RunInTerminal>, Without<TerminalExit>)>)
                    .before(TuiSystems::Layout),
                transcript::note_effects.in_set(TuiSystems::Prepare),
                input::note_input_context
                    .in_set(TuiSystems::Prepare)
                    .after(PrepareInput),
                input::show_copied
                    .run_if(resource_exists_and_changed::<view::TuiView>)
                    .in_set(StatusSystems::Show),
                (
                    pane::draw_panes.in_set(pane::DrawPanes),
                    editor::draw_editors,
                    status::draw_status_lines,
                    pick::draw_inline_strips,
                )
                    .in_set(TuiSystems::Draw),
                (complete::follow_input, render::lay_out_frame)
                    .chain()
                    .in_set(TuiSystems::Layout),
                render::lay_out_fitted
                    .run_if(terminal::has_screen)
                    .after(TuiSystems::Fit)
                    .before(TuiSystems::Draw),
                (
                    terminal::report_releases.run_if(resource_exists::<terminal::Tui>),
                    render::render,
                )
                    .chain()
                    .in_set(TuiSystems::Render)
                    .run_if(terminal::has_screen),
            ),
        )
        .add_systems(
            Last,
            (
                view::keep_draft.run_if(not(resource_exists::<AgentPositions>)),
                view::positions::keep_draft.run_if(resource_exists::<AgentPositions>),
            )
                .in_set(bevy_app::OnAppExitSystems)
                .run_if(on_message::<AppExit>),
        )
        // One more try at the prompts a failed save left.
        .add_systems(
            Last,
            history::save
                .in_set(bevy_app::OnAppExitSystems)
                .run_if(on_message::<AppExit>),
        )
        // With the notices sent as the logs are written, such as a failed
        // last save.
        .add_systems(
            rig_ecs::Persist,
            (view::collect_notices, view::keep_notices)
                .chain()
                .after(rig_ecs::WriteLogs)
                .run_if(on_message::<AppExit>),
        )
        .add_systems(
            Last,
            (
                terminal::write_to_terminal.run_if(terminal::has_screen),
                clipboard::copy_to_system.run_if(resource_exists::<terminal::Tui>),
            )
                .after(bevy_app::OnAppExitSystems),
        )
        .add_observer(keys::release_focus)
        .add_observer(view::on_focus)
        .add_observer(view::on_scroll_to)
        .add_observer(transcript::note_agent_name);
}

/// The system that draws a failed build's note, in
/// [`RenderSystems::Render`]. A plugin that draws it its own way runs after
/// it.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BuildFailedLooks;

/// Draws the notes of failed builds.
fn render_build_failed(mut batch: ResMut<RenderBatch>) {
    use ratatui::style::Style;
    for (entry, output) in batch.entries_mut(BUILD_ORIGIN) {
        let header = ratatui::text::Line::styled(
            "✗ build failed (noted for the agent)",
            Style::new().red().bold(),
        );
        output.lines = std::iter::once(header)
            .chain(text_rows(&entry.text, Style::new().red().dim()))
            .map(LookLine::from)
            .collect();
    }
}

#[cfg(test)]
mod tests;
