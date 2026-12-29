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

use rig_harness::prelude::{
    Added, Admitted, AgentPass, App, AppPerCallExt, Attachment, AuthorKind, Entity, ForAgent,
    Incoming, IntoScheduleConfigs, MessagePart, MessageWriter, Notice, PerCallShell, Plugin,
    PrepareSystems, ProjectRoot, ProjectWorkspace, Query, Res, Restored, SystemSet, ToolOptions,
    Without, WorkDir,
};
#[cfg(feature = "tui")]
use rig_harness::prelude::{ResMut, Tool};
use rig_tools::attach::{Attached, attachments};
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
/// about. What counts is where the file is for this process: rig started on
/// another machine, or in a container, attaches the files it sees there. Only
/// a path the [`ProjectWorkspace`] puts elsewhere, such as `HOST:PATH` with a
/// host of `[remote.hosts]`, is not attached: the user is warned, and the
/// model told to read it with a tool. It runs in [`AttachSystems`].
#[derive(Default)]
pub struct AttachPlugin;

/// Where [`AttachPlugin`] reads the files a user's message names into its
/// attachments, in [`PrepareSystems::Compose`]: a plugin that rewrites the
/// text goes before, in `Input`; one that reads or edits the attachments
/// goes `.after(AttachSystems)`.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttachSystems;

impl Plugin for AttachPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ProjectRoot>()
            .init_resource::<ProjectWorkspace>()
            .configure_sets(AgentPass, AttachSystems.in_set(PrepareSystems::Compose))
            .add_systems(AgentPass, attach.in_set(AttachSystems));
    }
}

/// Reads the files each user's message names into its attachments as it
/// comes in. A message a restart brought back ([`Restored`]) goes as it was
/// saved.
fn attach(
    mut typed: Query<(&mut Incoming, &ForAgent), (Added<Admitted>, Without<Restored>)>,
    dirs: Query<&WorkDir>,
    (workspace, root): (Res<ProjectWorkspace>, Res<ProjectRoot>),
    mut notices: MessageWriter<Notice>,
) {
    for (mut typed, &ForAgent(agent)) in &mut typed {
        if typed.author.kind == AuthorKind::User && typed.command().is_none() {
            let base = dirs.get(agent).map_or(&root.0, |dir| &dir.0);
            let attached = attachments(typed.text(), base, &*workspace.0);
            add_attached(&mut typed, agent, attached, &mut notices);
        }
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
