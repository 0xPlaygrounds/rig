//! The basic slash commands ([`BasicCommandsPlugin`]): `/help` and `/quit`.
//!
//! Every module holds one group of rig's plugins, each named in
//! `settings.toml` by the path of the module that defines it, its only
//! path: [`prompt`], [`agents_md`], [`skills`], [`models`], [`login`],
//! [`sessions`], [`agent_picker`], [`compaction`], [`telemetry`],
//! [`activity`], [`coding_tools`], [`redact`], [`approval`], [`preview`],
//! [`reload`], [`print`](mod@print), [`budget`], [`subagents`]
//! and [`welcome`]. [`session_picker`] is a service only some plugins add,
//! and [`external_session`] holds the types a plugin shares with an external
//! session front.
//!
//! The feature `basics`, which the default `tui` turns on, builds all of
//! them. [`traffic`] and [`watch`] each have a feature, a settings name and
//! a branch of their own, so either also builds without the rest.

#[cfg(feature = "basics")]
use bevy_app::prelude::*;
#[cfg(feature = "basics")]
use bevy_ecs::prelude::*;

#[cfg(feature = "basics")]
use rig_ecs::agent::Notice;
#[cfg(feature = "basics")]
use rig_ecs::commands::{AppCommandsExt, NoArgs, SlashCommand};
#[cfg(feature = "basics")]
use rig_harness::host::exit::{Exit, ExitReason};
#[cfg(feature = "basics")]
use unicode_width::UnicodeWidthStr;

#[cfg(feature = "basics")]
pub mod activity;
#[cfg(feature = "basics")]
pub mod agent_picker;
#[cfg(feature = "basics")]
pub mod agents_md;
#[cfg(feature = "basics")]
pub mod approval;
#[cfg(feature = "basics")]
pub mod budget;
#[cfg(feature = "basics")]
pub mod coding_tools;
#[cfg(feature = "basics")]
pub mod compaction;
#[cfg(feature = "basics")]
pub mod external_session;
#[cfg(feature = "basics")]
pub mod login;
#[cfg(feature = "basics")]
pub mod models;
#[cfg(feature = "basics")]
pub mod preview;
#[cfg(feature = "basics")]
pub mod print;
#[cfg(feature = "basics")]
pub mod prompt;
#[cfg(feature = "basics")]
pub mod redact;
#[cfg(feature = "basics")]
pub mod reload;
#[cfg(feature = "basics")]
pub mod session_picker;
#[cfg(feature = "basics")]
pub mod sessions;
#[cfg(feature = "basics")]
pub mod skills;
#[cfg(feature = "basics")]
pub mod subagents;
#[cfg(feature = "basics")]
pub mod telemetry;
#[cfg(feature = "traffic")]
pub mod traffic;
#[cfg(feature = "watch")]
pub mod watch;
#[cfg(feature = "basics")]
pub mod welcome;

/// Registers `/help` and `/quit`.
#[cfg(feature = "basics")]
#[derive(Default)]
pub struct BasicCommandsPlugin;

#[cfg(feature = "basics")]
impl Plugin for BasicCommandsPlugin {
    fn build(&self, app: &mut App) {
        app.add_command("help", "List the commands", help)
            .add_command("quit", "Quit; the session stays for /resume", quit);
    }
}

/// `/help`: every command with its help, the helps in one column two
/// spaces after the widest name, which a wrapped help keeps.
#[cfg(feature = "basics")]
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

#[cfg(feature = "basics")]
fn quit(In(_): In<NoArgs>, mut commands: Commands) {
    commands.trigger(Exit(ExitReason::Quit));
}

#[cfg(all(test, feature = "basics"))]
mod test_support;
#[cfg(all(test, feature = "basics"))]
mod tests;
