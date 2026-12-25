//! `/help` and `/quit`.

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;

use rig_ecs::agent::Notice;
use rig_ecs::commands::{AppCommandsExt, NoArgs, SlashCommand};
use rig_harness::host::exit::{Exit, ExitReason};
use unicode_width::UnicodeWidthStr;

/// Registers `/help` and `/quit`.
#[derive(Default)]
pub struct BasicCommandsPlugin;

impl Plugin for BasicCommandsPlugin {
    /// Its name in `settings.toml`.
    fn name(&self) -> &str {
        "rig_basics::BasicCommandsPlugin"
    }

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
