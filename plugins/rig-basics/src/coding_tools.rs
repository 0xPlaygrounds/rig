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

use bevy_ecs::entity::EntityCloner;
use bevy_tasks::{IoTaskPool, TaskPool};
use rig_harness::prelude::{
    Added, Admitted, AgentPass, App, AppExit, AppPerCallExt, Attachment, Author, AuthorKind,
    Commands, Component, Decider, Decision, Effect, Entity, EntityEvent, ForAgent, Has, In,
    Incoming, Insert, IntoScheduleConfigs, IntoSystem, Last, MessagePart, MessageWriter, Notice,
    On, Outcome, PerCallShell, Plugin, PrepareSystems, ProjectRoot, ProjectWorkspace, Query,
    QueryState, Recalled, Res, Running, Started, StopReached, SupersededBy, Supersedes, SystemSet,
    ToolOptions, Wake, With, Without, WorkDir, World, blocking, on_message,
};
#[cfg(feature = "tui")]
use rig_harness::prelude::{ResMut, Tool};
use rig_harness::rig_core::effect::EffectId;
use rig_harness::rig_core::tool::ToolExecutionError;
use rig_harness::rig_ecs::StopTurnsOnExit;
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
/// about. For files on another machine it takes the message over
/// ([`Decision`]), reads them off the main thread, and sends the message
/// again with them; stopping the agent's turn meanwhile puts the message
/// back in the input, and an exit leaves it in the agent's inbox without
/// them. Prepare systems see such a message twice: as it was sent, and as it
/// is sent again. It runs in [`AttachSystems`].
#[derive(Default)]
pub struct AttachPlugin;

/// Where [`AttachPlugin`] reads the files a user's message names into its
/// attachments, in [`PrepareSystems::Compose`]: a plugin that rewrites the
/// text goes before, in `Input`; one that reads or edits the attachments
/// goes `.after(AttachSystems)`. A message that names files on another
/// machine, or waits behind one that does, is decided here and comes again
/// as a new one, which every stage sees, with them.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttachSystems;

impl Plugin for AttachPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ProjectRoot>()
            .init_resource::<ProjectWorkspace>()
            .configure_sets(AgentPass, AttachSystems.in_set(PrepareSystems::Compose))
            .add_systems(AgentPass, attach.in_set(AttachSystems))
            .add_observer(|_: On<Insert<ReadFiles>>, mut commands: Commands| {
                commands.run_system_cached_with(send_again, false);
            })
            .add_observer(stop_reading)
            .add_systems(
                Last,
                (|| true)
                    .pipe(send_again)
                    .before(StopTurnsOnExit)
                    .run_if(on_message::<AppExit>),
            );
    }
}

/// A user's message this plugin took over, on an entity of its own for the
/// same agent with what else the sender put on the message, until the files
/// it names, and those of the messages sent before it, are read.
#[derive(Component)]
struct Kept {
    message: Incoming,
    /// What it is sent again as.
    effect: Effect,
    /// The effect it was sent as, for its place among the others.
    sent: EffectId,
    /// The labels of the files it names, in the order it names them.
    order: Vec<String>,
}

/// On a message this plugin sent again: its files are attached.
#[derive(Component)]
struct SentAgain;

/// The files a [`Kept`] message names on another machine, once read.
#[derive(Component)]
struct ReadFiles(Result<Attached, ToolExecutionError>);

impl From<Result<Attached, ToolExecutionError>> for ReadFiles {
    fn from(read: Result<Attached, ToolExecutionError>) -> Self {
        Self(read)
    }
}

/// Reads the files each user's message names into its attachments as it
/// comes in: those on this machine inline, at once. One that names files on
/// another ([`Workspace::host_for`]) is taken over while they are read off
/// the main thread, and so is one sent while an earlier one to its agent is
/// [`Kept`], so it does not pass it. A message a restart put back in the
/// inbox ([`Started`]) has them already.
///
/// [`Workspace::host_for`]: rig_tools::workspace::Workspace::host_for
fn attach(
    mut typed: Query<
        (
            Entity,
            &Effect,
            &mut Incoming,
            &ForAgent,
            &mut Decision,
            Has<SentAgain>,
        ),
        (
            Added<Admitted>,
            Without<Started>,
            Without<Outcome>,
            Without<SupersededBy>,
        ),
    >,
    kept: Query<&ForAgent, With<Kept>>,
    dirs: Query<&WorkDir>,
    (workspace, root): (Res<ProjectWorkspace>, Res<ProjectRoot>),
    wake: Res<Wake>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let mut waiting: Vec<Entity> = kept.iter().map(|&ForAgent(agent)| agent).collect();
    // One sent again this pass was sent before those that come in with it.
    let again = typed.iter().filter(|(.., again)| *again);
    waiting.extend(again.map(|(_, _, _, &ForAgent(agent), ..)| agent));
    let mut typed: Vec<_> = (typed.iter_mut())
        .filter(|(_, _, typed, _, decision, again)| {
            let user = typed.author.kind == AuthorKind::User;
            user && typed.command().is_none() && !decision.is_decided() && !again
        })
        .collect();
    typed.sort_unstable_by_key(|(_, effect, ..)| effect.id());
    for (message, effect, mut typed, &ForAgent(agent), mut decision, _) in typed {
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
            notices.write_batch(add_attached(&mut typed, agent, attached));
        }
        if there.is_empty() && !waiting.contains(&agent) {
            continue;
        }
        decision.decide(Decider::plugin("attach"), Outcome::custom("attaching"));
        let order = (Reference::parse(typed.text()))
            .map(|reference| reference.label(&base, &*workspace))
            .collect();
        let mut again = Effect::with_parent_id(effect.parent);
        again.purpose.clone_from(&effect.purpose);
        let kept = Kept {
            message: typed.clone(),
            effect: again,
            sent: effect.id(),
            order,
        };
        let kept = commands.spawn((kept, ForAgent(agent))).id();
        commands.queue(move |world: &mut World| take_along(world, message, kept));
        if there.is_empty() {
            let read = ReadFiles::from(Ok(Attached::default()));
            commands.entity(kept).insert(read);
        } else {
            let read = blocking(move || Ok(attachments(&there, &base, &*workspace)));
            let pool = IoTaskPool::get_or_init(TaskPool::default);
            let running = Running::spawn_into::<ReadFiles, _>(pool, &wake, read);
            commands.entity(kept).insert(running);
        }
        waiting.push(agent);
    }
}

/// Moves what the sender of `message` put beside it, such as a marker of its
/// own, to `kept`: all but what makes it a message on its way.
fn take_along(world: &mut World, message: Entity, kept: Entity) {
    if world.get_entity(message).is_ok() && world.get_entity(kept).is_ok() {
        EntityCloner::build_opt_out(world)
            .deny::<(Incoming, Effect, Decision, Admitted, ForAgent, Supersedes)>()
            .move_components(true)
            .clone_entity(message, kept);
    }
}

/// Sends each [`Kept`] message again with what was read attached, with a
/// notice about each file that could not be and a warning about each that is
/// not there, in the order the messages to an agent were sent: one waits
/// until those before it are read. When `leaving`, none waits.
fn send_again(
    In(leaving): In<bool>,
    world: &mut World,
    kept: &mut QueryState<(Entity, &ForAgent, &Kept, Has<ReadFiles>)>,
) {
    let mut kept: Vec<_> = (kept.iter(world))
        .map(|(entity, &ForAgent(agent), kept, read)| (agent, kept.sent, entity, read))
        .collect();
    kept.sort_unstable();
    let mut blocked = None;
    for (agent, _, entity, read) in kept {
        if !read && !leaving {
            blocked = Some(agent);
        }
        if blocked == Some(agent) {
            continue;
        }
        let Ok(mut entity) = world.get_entity_mut(entity) else {
            continue;
        };
        entity.remove::<Running>();
        let read = entity.take::<ReadFiles>();
        let Some(mut kept) = entity.take::<Kept>() else {
            continue;
        };
        let notices = match read {
            Some(ReadFiles(Ok(attached))) => add_attached(&mut kept.message, agent, attached),
            Some(ReadFiles(Err(failure))) => {
                vec![Notice::warn(agent, format!("No files attached: {failure}"))]
            }
            None => Vec::new(),
        };
        in_order(&mut kept.message.parts, &kept.order);
        entity.insert((kept.message, kept.effect, SentAgain));
        world.write_message_batch(notices);
    }
}

/// Stops reading the files of the user's messages to an agent a stop
/// reached, which go back to the input instead of to the model, in the
/// order they were sent, as a stopped turn's do; what waited behind them
/// goes on ([`send_again`]).
fn stop_reading(
    stop: On<StopReached>,
    kept: Query<(Entity, &ForAgent, &Kept)>,
    mut recalled: MessageWriter<Recalled>,
    mut commands: Commands,
) {
    let agent = stop.event_target();
    let mut back: Vec<_> = (kept.iter())
        .filter(|(_, of, kept)| of.0 == agent && kept.message.author == Author::user())
        .map(|(entity, _, kept)| (kept.sent, entity, kept.message.text().trim()))
        .collect();
    if back.is_empty() {
        return;
    }
    back.sort_unstable();
    let texts: Vec<&str> = back.iter().map(|(.., text)| *text).collect();
    recalled.write(Recalled {
        agent,
        text: texts.join("\n\n"),
        why: None,
    });
    for (_, entity, _) in back {
        commands.entity(entity).try_despawn();
    }
    commands.run_system_cached_with(send_again, false);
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

/// Puts `attached` before the message's text, and a line for the model
/// about each file that could not be attached after it. Returns the notice
/// about each, and the warning for each path with no file there.
fn add_attached(typed: &mut Incoming, agent: Entity, attached: Attached) -> Vec<Notice> {
    // Before the text, which names them.
    let attachments = attached
        .files
        .into_iter()
        .map(|(label, content)| MessagePart::Attachment(Attachment { label, content }));
    typed.parts.splice(0..0, attachments);
    typed
        .parts
        .extend(attached.unattached.into_iter().map(MessagePart::Text));
    let notes = attached.notes.into_iter();
    let warnings = attached.warnings.into_iter();
    notes
        .map(|note| Notice::info(agent, note))
        .chain(warnings.map(|warning| Notice::warn(agent, warning)))
        .collect()
}

#[cfg(test)]
mod tests;
