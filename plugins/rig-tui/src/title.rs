//! [`TerminalTitlePlugin`]: what the terminal view tells the terminal of
//! the turns of the agents nothing spawned, so a terminal or a multiplexer
//! driving rig can tell a turn running from rig waiting for the user. Around each turn go the semantic prompt marks
//! (OSC 133) a shell writes around a command: `C` as it starts, `D;1` as it
//! fails or `D;0` as it answers or stops, then `A` and `B` once no such
//! turn runs, as a shell draws its prompt. Each is followed by a state
//! report (`133;S;activity=busy` or `reading`), and the terminal's title
//! says `rig · working`, `rig · needs you` while a picker or a question is
//! open, `rig · error` after a failed turn, or `rig · idle`. Only a failed
//! turn is an error: a stop, the user's or a compaction's, is not.
//!
//! A subagent's turns change none of it. The terminal's own title is
//! pushed on its title stack before the first and popped as the app exits.
//! The `[title]` setting `mark_nonce_env` names an environment variable
//! holding the nonce of the shell's marks (such as fux's `FUX_MARK_NONCE`),
//! so the marks count for the command that started rig.

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use rig_ecs::agent::{SpawnedBy, TurnOf, TurnOutcome};
use rig_ecs::stage::{ForAgent, Outcome, Settled};
use rig_harness::ask::Ask;
use rig_harness::pick::Picker;
use rig_harness::prelude::AppSettingsExt;
use serde::Deserialize;

use crate::terminal::TerminalWrite;
use crate::view::TuiView;

/// The terminal's title and the prompt marks around each turn, while the
/// terminal view runs. Without the [`TuiViewPlugin`](crate::TuiViewPlugin),
/// added before it or after, it adds nothing.
#[derive(Default)]
pub struct TerminalTitlePlugin;

impl Plugin for TerminalTitlePlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<TitleSettings>("title");
    }

    // In `finish`, after every plugin's `build`, so the order they were
    // added in does not matter.
    fn finish(&self, app: &mut App) {
        if !app.is_plugin_added::<crate::TuiViewPlugin>() {
            return;
        }
        let shown = resource_exists::<TuiView>;
        app.init_resource::<Told>()
            .add_systems(PostUpdate, tell_state.run_if(shown))
            // After what runs on the way out, which may write to the
            // terminal before the view lets it go.
            .add_systems(
                Last,
                restore_title
                    .run_if(shown)
                    .run_if(on_message::<AppExit>)
                    .in_set(bevy_app::OnAppExitSystems),
            )
            .add_observer(turn_started.run_if(shown))
            .add_observer(turn_ended.run_if(shown));
    }
}

/// Saves the terminal's title on its title stack (xterm's `CSI 22 ; 0 t`).
const PUSH_TITLE: &[u8] = b"\x1b[22;0t";

/// Restores the title saved last (`CSI 23 ; 0 t`).
const POP_TITLE: &[u8] = b"\x1b[23;0t";

/// `[title]` in `settings.toml`.
#[derive(rig_harness::rig_core::schemars::JsonSchema, Resource, Deserialize, Default)]
#[schemars(crate = "rig_harness::rig_core::schemars", extend("x-rig-public" = true))]
#[serde(default, deny_unknown_fields)]
struct TitleSettings {
    /// The environment variable holding the nonce each mark carries, if
    /// the terminal's shell integration sets one.
    mark_nonce_env: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Prompt {
    Unset,
    Running,
    Idle { failed: bool },
}

/// What the terminal was told last.
#[derive(Resource)]
struct Told {
    prompt: Prompt,
    /// The title's state, once one was written.
    title: Option<&'static str>,
    /// The options each mark ends with: `;nonce=…` when
    /// [`TitleSettings::mark_nonce_env`] names a set variable.
    options: String,
}

impl FromWorld for Told {
    fn from_world(world: &mut World) -> Self {
        let nonce = world
            .get_resource::<TitleSettings>()
            .and_then(|settings| settings.mark_nonce_env.as_deref())
            .and_then(|name| std::env::var(name).ok());
        Self {
            prompt: Prompt::Unset,
            title: None,
            options: nonce
                .map(|nonce| format!(";nonce={nonce}"))
                .unwrap_or_default(),
        }
    }
}

impl Told {
    /// The mark `133;mark`, with the options.
    fn mark(&self, mark: &str) -> String {
        format!("\x1b]133;{mark}{}\x1b\\", self.options)
    }

    /// A turn starts.
    fn start(&mut self) -> String {
        self.prompt = Prompt::Running;
        self.mark("C") + &self.mark("S;activity=busy")
    }

    /// The turn ended. A terminal moves a cursor not at a line's start to
    /// the next line for `A`, which may scroll the screen, so `A` goes at
    /// the start of the cursor's line and the cursor goes back after.
    fn idle(&mut self, failed: bool) -> String {
        let end = match self.prompt {
            Prompt::Running => self.mark(if failed { "D;1" } else { "D;0" }),
            Prompt::Unset | Prompt::Idle { .. } => String::new(),
        };
        self.prompt = Prompt::Idle { failed };
        let prompt = self.mark("A") + &self.mark("B");
        end + "\x1b7\r" + &prompt + "\x1b8" + &self.mark("S;activity=reading")
    }
}

/// A turn of an agent nothing spawned starts: `C`.
fn turn_started(
    turn: On<Add<TurnOf>>,
    turns: Query<&TurnOf>,
    subagents: Query<(), With<SpawnedBy>>,
    mut told: ResMut<Told>,
    mut out: MessageWriter<TerminalWrite>,
) {
    let Ok(&TurnOf(agent)) = turns.get(turn.entity) else {
        return;
    };
    if !subagents.contains(agent) && told.prompt != Prompt::Running {
        out.write(TerminalWrite(told.start().into_bytes()));
    }
}

/// Such a turn ended: `D`, then the prompt, once no other root turn runs.
fn turn_ended(
    settled: On<Add<Settled>>,
    turns: Query<(&ForAgent, &TurnOutcome)>,
    active: Query<(Entity, &TurnOf), Without<Settled>>,
    subagents: Query<(), With<SpawnedBy>>,
    mut told: ResMut<Told>,
    mut out: MessageWriter<TerminalWrite>,
) {
    let Ok((&ForAgent(agent), outcome)) = turns.get(settled.entity) else {
        return;
    };
    let more = active
        .iter()
        .any(|(entity, turn)| entity != settled.entity && !subagents.contains(turn.0));
    if !subagents.contains(agent) && told.prompt == Prompt::Running && !more {
        let failed = matches!(outcome, TurnOutcome::Failed(_));
        out.write(TerminalWrite(told.idle(failed).into_bytes()));
    }
}

/// Draws the first prompt, ends a turn gone without an outcome (with its
/// agent: stopped, so not failed), and keeps the title, once per frame.
fn tell_state(
    turns: Query<&TurnOf, Without<Settled>>,
    subagents: Query<(), With<SpawnedBy>>,
    pickers: Query<(), With<Picker>>,
    asks: Query<(), (With<Ask>, Without<Outcome>)>,
    mut told: ResMut<Told>,
    mut out: MessageWriter<TerminalWrite>,
) {
    let running = turns.iter().any(|turn| !subagents.contains(turn.0));
    if running && told.prompt != Prompt::Running {
        out.write(TerminalWrite(told.start().into_bytes()));
    } else if told.prompt == Prompt::Unset || (told.prompt == Prompt::Running && !running) {
        out.write(TerminalWrite(told.idle(false).into_bytes()));
    }
    let state = if !pickers.is_empty() || !asks.is_empty() {
        "needs you"
    } else if running {
        "working"
    } else if told.prompt == (Prompt::Idle { failed: true }) {
        "error"
    } else {
        "idle"
    };
    if told.title == Some(state) {
        return;
    }
    let mut bytes = match told.title {
        None => PUSH_TITLE.to_vec(),
        Some(_) => Vec::new(),
    };
    bytes.extend_from_slice(format!("\x1b]2;rig · {state}\x1b\\").as_bytes());
    out.write(TerminalWrite(bytes));
    told.title = Some(state);
}

/// Gives the terminal its title back as the app exits.
fn restore_title(mut told: ResMut<Told>, mut out: MessageWriter<TerminalWrite>) {
    if told.title.take().is_some() {
        out.write(TerminalWrite(POP_TITLE.to_vec()));
    }
}

#[cfg(test)]
mod tests;
