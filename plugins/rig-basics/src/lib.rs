//! The basic slash commands ([`BasicCommandsPlugin`]): `/help` and `/quit`.
//!
//! Every module holds one group of rig's plugins, each named in
//! `settings.toml` by the path of the module that defines it, its only
//! path: [`prompt`], [`agents_md`], [`skills`], [`models`], [`login`],
//! [`sessions`], [`agent_picker`], [`compaction`], [`telemetry`],
//! [`activity`], [`coding_tools`], [`redact`], [`approval`], [`preview`],
//! [`reload`], [`print`](mod@print), [`helpers`], [`budget`], [`subagents`], [`review_desk`],
//! [`workflow_writer`] (saved policies using [`workflow`])
//! and [`welcome`]. [`session_picker`] is a service only some plugins add,
//! and [`external_session`] holds the types a plugin shares with an external
//! session front.

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;

use rig_ecs::agent::Notice;
use rig_ecs::commands::{AppCommandsExt, NoArgs, SlashCommand};
use rig_harness::host::exit::{Exit, ExitReason};
use unicode_width::UnicodeWidthStr;

pub mod activity;
pub mod agent_picker;
pub mod agents_md;
pub mod approval;
pub mod budget;
pub mod coding_tools;
pub mod compaction;
pub mod external_session;
pub mod helpers;
pub mod login;
pub mod models;
pub mod preview;
pub mod print;
pub mod prompt;
pub mod redact;
pub mod reload;
pub mod review_desk;
pub mod session_picker;
pub mod sessions;
pub mod skills;
pub mod subagents;
pub mod telemetry;
pub mod welcome;
pub mod workflow;
pub mod workflow_writer;

/// Registers `/help` and `/quit`.
#[derive(Default)]
pub struct BasicCommandsPlugin;

impl Plugin for BasicCommandsPlugin {
    fn build(&self, app: &mut App) {
        app.add_command("help", "List the commands", help)
            .add_command("quit", "Quit; the session stays for /resume", quit);
    }
}

/// `/help`: every command with its help, the helps in one column two
/// spaces after the widest name, which a wrapped help keeps.
fn help(
    In(args): In<NoArgs>,
    commands: Query<(&Name, &SlashCommand)>,
    mut notices: MessageWriter<Notice>,
) {
    let column = commands
        .iter()
        .map(|(name, _)| name.as_str().width())
        .max()
        .unwrap_or_default();
    let mut lines: Vec<String> = commands
        .iter()
        .map(|(name, command)| {
            let pad = column.saturating_sub(name.as_str().width());
            format!("{}{:pad$}  {}", name.as_str(), "", command.help)
        })
        .collect();
    lines.sort();
    notices.write(Notice::info(args.agent, lines.join("\n")));
}

fn quit(In(_): In<NoArgs>, mut commands: Commands) {
    commands.trigger(Exit(ExitReason::Quit));
}

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
