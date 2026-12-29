//! The coding tools of [`rig_tools`] the agent ships, one plugin each,
//! each saying in its description when to pick it: `read`, `edit`, `write`
//! and `shell`, as pi has. `read`s run beside each other; `edit`, `write` and `shell`
//! run alone. The library's other tools (`search`, `list`, `delete`) are
//! the shell's job here; a plugin that wants one registers it
//! with [`AppPerCallExt::add_tool_per_call`].
//!
//! Each tool is made per call ([`AppPerCallExt`]), so every call works in
//! the app's [`ProjectWorkspace`] from its agent's [`WorkDir`], else the
//! [`ProjectRoot`]. With a `WorkDir`, a path outside it is refused. `shell` streams its output as it comes
//! ([`CallOutput`](rig_harness::prelude::CallOutput)). With the `tui`
//! feature (default), each plugin adds its tool's look. [`AttachPlugin`]
//! sends the files a message names as `@path` with it. [`remote::RemoteHostsPlugin`]
//! makes a path written `HOST:PATH` another machine's, for every tool, by
//! the transports `[remote.hosts]` names ([`remote::RemoteSettings`]).

use std::path::Path;

use bevy_tasks::{IoTaskPool, TaskPool};
use rig_harness::prelude::{
    Added, Admitted, AgentPass, App, AppPerCallExt, Attachment, Author, AuthorKind, Commands,
    Component, Decider, Decision, Effect, Entity, EntityEvent, ForAgent, HoldOf, Incoming, Insert,
    IntoScheduleConfigs, MessagePart, MessageWriter, Name, Notice, On, Outcome, PerCallShell,
    Plugin, PrepareSystems, ProjectRoot, ProjectWorkspace, Query, Recalled, Res, Running, Started,
    StopReached, SystemSet, ToolOptions, Wake, With, Without, WorkDir, blocking,
};
#[cfg(feature = "tui")]
use rig_harness::prelude::{ResMut, Tool};
use rig_harness::rig_core::tool::ToolExecutionError;
use rig_tools::attach::{Attached, Reference, attachments};
use rig_tools::{Edit, Read, Shell, Write};
#[cfg(feature = "tui")]
use rig_tui::{LookLine, RenderBatch, RenderSystems, ToolRender, TranscriptRender};

/// The systems that draw the coding tools' calls in the terminal view, in
/// `rig_tui::RenderSystems::Render`. A plugin that draws them its own way
/// runs after it.
#[cfg(feature = "tui")]
#[derive(bevy_ecs::schedule::SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CodingToolLooks;

#[cfg(feature = "tui")]
mod looks;
pub mod remote;

/// How far a shell call's command lines after the first are indented
/// under it, in the terminal view's look and in `-p`'s line for the call.
pub(crate) const COMMAND_INDENT: &str = "    ";

/// The `read` tool.
#[derive(Default)]
pub struct ReadTool;

impl Plugin for ReadTool {
    fn build(&self, app: &mut App) {
        app.add_tool_per_call(Read::default(), ToolOptions::default());
        #[cfg(feature = "tui")]
        add_look(app, Read::NAME, looks::read);
    }
}

/// The `edit` tool.
#[derive(Default)]
pub struct EditTool;

impl Plugin for EditTool {
    fn build(&self, app: &mut App) {
        app.add_tool_per_call(Edit::default(), ToolOptions::default());
        #[cfg(feature = "tui")]
        add_look(app, Edit::NAME, looks::edit);
    }
}

/// The `write` tool.
#[derive(Default)]
pub struct WriteTool;

impl Plugin for WriteTool {
    fn build(&self, app: &mut App) {
        app.add_tool_per_call(Write::default(), ToolOptions::default());
        #[cfg(feature = "tui")]
        add_look(app, Write::NAME, looks::write);
    }
}

/// The `shell` tool. Each call starts its process through the app's
/// [`Processes`](rig_harness::prelude::Processes), so a sandbox plugin's
/// policy applies ([`PerCallShell`]). It runs in its agent's [`WorkDir`],
/// else the directory the `Processes` name, else the [`ProjectRoot`].
/// Output is cut as [`ShellOutput`](rig_harness::prelude::ShellOutput)
/// says, with the whole of it kept in the
/// session's
/// [`spill`](rig_harness::prelude::Scratch::spill) directory. While the
/// call runs, its output streams as its
/// [`ToolProgress`](rig_harness::prelude::ToolProgress), and it is the
/// answer if the call is stopped
/// ([`CallOutput`](rig_harness::prelude::CallOutput)).
#[derive(Default)]
pub struct ShellTool;

impl Plugin for ShellTool {
    fn build(&self, app: &mut App) {
        let shell = PerCallShell::new(Shell::default(), app.world_mut());
        app.add_tool_per_call(shell, ToolOptions::default());
        #[cfg(feature = "tui")]
        add_look(app, Shell::NAME, looks::shell);
    }
}

/// Draws the calls of `tool` with `look`, in [`CodingToolLooks`].
#[cfg(feature = "tui")]
fn add_look(app: &mut App, tool: &'static str, look: fn(&ToolRender) -> Vec<LookLine>) {
    let draw = move |mut batch: ResMut<RenderBatch>| {
        for (call, output) in batch.tools_mut(tool) {
            output.lines = look(call);
        }
    };
    app.add_systems(
        TranscriptRender,
        draw.in_set(CodingToolLooks).in_set(RenderSystems::Render),
    );
}

/// Files the user names as `@path` go with the message, before its text,
/// and the `@path` stays in the text so the model knows which file it is
/// ([`rig_tools::attach`]): an image as an image, which the kernel sends
/// only to a model that reads images, telling the user otherwise; any
/// other file as its text, capped the way `read` shows it.
/// Paths resolve from the agent's [`WorkDir`], else the [`ProjectRoot`],
/// in the app's [`ProjectWorkspace`], as the file tools resolve them; a
/// path with no file there, or one that could not be looked at, is warned
/// about. Files on another machine are read off the main thread while the
/// message waits ([`HoldOf`]); stopping the agent's turn meanwhile puts the
/// message back in the input. It runs in [`AttachSystems`].
#[derive(Default)]
pub struct AttachPlugin;

/// Where [`AttachPlugin`] reads the files a user's message names into its
/// attachments, in [`PrepareSystems::Compose`]: a plugin that rewrites the
/// text goes before, in `Input`; one that reads or edits the attachments
/// goes `.after(AttachSystems)`. Files on another machine are read off the
/// main thread under a hold on the message, so they come later than this
/// set.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttachSystems;

impl Plugin for AttachPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ProjectRoot>()
            .init_resource::<ProjectWorkspace>()
            .configure_sets(AgentPass, AttachSystems.in_set(PrepareSystems::Compose))
            .add_systems(AgentPass, attach.in_set(AttachSystems))
            .add_observer(release)
            .add_observer(stop_reading);
    }
}

/// The hold ([`HoldOf`]) on a user's message while the files it names on
/// another machine are read, with the labels of all it names, in the order it
/// names them.
#[derive(Component)]
struct Reading(Vec<String>);

/// The files a message names, read off the main thread, on the hold that
/// keeps the message ([`HoldOf`]) until they are attached; taken then.
#[derive(Component)]
struct ReadFiles(Option<Result<Attached, ToolExecutionError>>);

impl From<Result<Attached, ToolExecutionError>> for ReadFiles {
    fn from(read: Result<Attached, ToolExecutionError>) -> Self {
        Self(Some(read))
    }
}

/// Reads the files each user's message names into its attachments as it
/// comes in: those on this machine inline, at once, those on another off
/// the main thread under a hold on the message ([`Workspace::host_for`]),
/// which keeps back those sent after it too. A
/// message a restart put back in the inbox ([`Started`]) has them already.
///
/// [`Workspace::host_for`]: rig_tools::workspace::Workspace::host_for
fn attach(
    mut typed: Query<(Entity, &mut Incoming, &ForAgent), (Added<Admitted>, Without<Started>)>,
    dirs: Query<&WorkDir>,
    (workspace, root): (Res<ProjectWorkspace>, Res<ProjectRoot>),
    wake: Res<Wake>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    for (message, mut typed, &ForAgent(agent)) in &mut typed {
        if typed.author.kind != AuthorKind::User || typed.command().is_some() {
            continue;
        }
        let base = dirs.get(agent).map_or(&root.0, |dir| &dir.0).clone();
        let workspace = workspace.0.clone();
        let text = typed.text();
        let (mut here, mut there) = (Vec::new(), Vec::new());
        for reference in Reference::parse(text) {
            let path = workspace.join(&base, Path::new(&*reference.path));
            let written = text.get(reference.span).unwrap_or_default();
            match workspace.host_for(&path) {
                Some(_) => there.push(written),
                None => here.push(written),
            }
        }
        let there = there.join(" ");
        // Attached now, for the plugins after this set, even when the
        // message waits.
        if !here.is_empty() {
            let attached = attachments(&here.join(" "), &base, &*workspace);
            add_attached(&mut typed, agent, attached, &mut notices);
        }
        if there.is_empty() {
            continue;
        }
        let order = (Reference::parse(typed.text()))
            .map(|reference| reference.label(&base, &*workspace))
            .collect();
        let read = blocking(move || Ok(attachments(&there, &base, &*workspace)));
        let pool = IoTaskPool::get_or_init(TaskPool::default);
        let running = Running::spawn_into::<ReadFiles, _>(pool, &wake, read);
        let name = Name::new("attachments");
        commands.spawn((name, Reading(order), HoldOf(message), running));
    }
}

/// Attaches what was read to its message, with a notice about each file
/// that could not be and a warning about each that is not there, and lets
/// the message go.
fn release(
    read: On<Insert<ReadFiles>>,
    mut holds: Query<(&Reading, &HoldOf, &mut ReadFiles)>,
    mut messages: Query<(&mut Incoming, &ForAgent)>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    if let Ok((Reading(order), &HoldOf(message), mut read)) = holds.get_mut(read.entity)
        && let Some(read) = read.0.take()
        && let Ok((mut typed, &ForAgent(agent))) = messages.get_mut(message)
    {
        match read {
            Ok(attached) => add_attached(&mut typed, agent, attached, &mut notices),
            Err(failure) => {
                notices.write(Notice::warn(agent, format!("No files attached: {failure}")));
            }
        }
        in_order(&mut typed.parts, order);
    }
    commands.entity(read.entity).try_despawn();
}

/// Hands the user's messages to an agent a stop reached back to the input
/// instead of to the model, in the order they were sent, as a stopped turn's
/// are: those whose files are read, which it stops, and those that wait
/// behind one.
fn stop_reading(
    stop: On<StopReached>,
    holds: Query<(Entity, &HoldOf), With<Reading>>,
    mut messages: Query<
        (Entity, &Effect, &Incoming, &ForAgent, &mut Decision),
        (Without<Started>, Without<Outcome>),
    >,
    mut recalled: MessageWriter<Recalled>,
    mut commands: Commands,
) {
    let stopped = stop.event_target();
    let reading = holds.iter().filter_map(|(_, of)| messages.get(of.0).ok());
    let reading = reading.filter(|(_, _, _, of, _)| of.0 == stopped);
    let Some(first) = reading.map(|(_, effect, ..)| effect.id()).min() else {
        return;
    };
    let mut waiting: Vec<_> = (messages.iter_mut())
        .filter(|(_, effect, typed, of, _)| {
            let users = typed.author == Author::user() && typed.command().is_none();
            of.0 == stopped && effect.id() >= first && users
        })
        .collect();
    waiting.sort_unstable_by_key(|(_, effect, ..)| effect.id());
    let mut back = Vec::new();
    for (message, _, typed, _, mut decision) in waiting {
        if decision.decide(Decider::plugin("attach"), Outcome::custom("recalled")) {
            back.push(typed.text().trim());
        }
        for (hold, _) in holds.iter().filter(|(_, of)| of.0 == message) {
            commands.entity(hold).try_despawn();
        }
    }
    if !back.is_empty() {
        recalled.write(Recalled {
            agent: stopped,
            text: back.join("\n\n"),
            why: None,
        });
    }
}

/// Puts the attachments of `parts` that `order` names in its order, in the
/// places they take, leaving the others where they are.
fn in_order(parts: &mut [MessagePart], order: &[String]) {
    let mut slots = Vec::new();
    let mut ranked = Vec::new();
    for part in parts {
        if let MessagePart::Attachment(file) = part
            && let Some(rank) = order.iter().position(|label| *label == file.label)
        {
            let file = std::mem::replace(part, MessagePart::Text(String::new()));
            ranked.push((rank, file));
            slots.push(part);
        }
    }
    ranked.sort_by_key(|(rank, _)| *rank);
    for (slot, (_, file)) in slots.into_iter().zip(ranked) {
        *slot = file;
    }
}

/// Puts `attached` before the message's text, with a notice about each
/// file that could not be attached and a warning for each other line, and
/// the same lines for the model after the text.
fn add_attached(
    typed: &mut Incoming,
    agent: Entity,
    attached: Attached,
    notices: &mut MessageWriter<Notice>,
) {
    for note in attached.notes {
        notices.write(Notice::info(agent, note));
    }
    for warning in attached.warnings {
        notices.write(Notice::warn(agent, warning));
    }
    // Before the text, which names them.
    let attachments = attached
        .files
        .into_iter()
        .map(|(label, content)| MessagePart::Attachment(Attachment { label, content }));
    typed.parts.splice(0..0, attachments);
    typed
        .parts
        .extend(attached.unattached.into_iter().map(MessagePart::Text));
}

#[cfg(test)]
mod tests;
