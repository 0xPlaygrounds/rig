//! Confirm destructive shell commands. A Gate system sees each `shell` call when it is about to
//! run. A command that matches no [`DestructivePatterns`], or a pattern the user allowed for the
//! session ([`SessionAllowances`]), runs as the `shell` tool's call. One that matches needs the
//! user's approval ([`NeedsApproval`]), asked once with any other plugin's reasons: allow it once,
//! allow its pattern for the session, or deny it (a line of text denies it with that reason). With
//! nobody to answer, it is refused at once. The user's own patterns are the `[confirm]` table of
//! `settings.toml`: `patterns = ['\bterraform\s+destroy\b']`.

use bevy_log::warn;
use regex::Regex;
use rig_basics::approval::{
    ApprovalPlugin, ApprovalReason, ApprovalSystems, Approved, NeedsApproval, Remembered,
};
use rig_harness::prelude::*;
use rig_tools::{Shell, ShellArgs};
use serde::Deserialize;

/// The commands asked about, besides the user's own patterns.
pub const BUILT_IN: &[&str] = &[
    r"\brm\s+(?:-\S*\s+)*-[a-zA-Z]*[rRf]",
    r"\brm\b[^;&|]*\s--(?:recursive|force)\b",
    r"\bgit\s+push\b[^;&|]*\s(?:--force\S*|-f\b)",
    r"\bgit\s+reset\b[^;&|]*\s--hard\b",
    r"\bgit\s+clean\b[^;&|]*\s-[a-zA-Z]*f",
    r"\bdd\s",
    r"\bmkfs\b",
    r"(?i)\bdrop\s+(?:table|database|schema)\b",
];

/// What the model reads for a matching call with nobody to answer.
pub const HEADLESS: &str = "needs approval; not available non-interactively";

/// Runs the call, and any later one matching its pattern this session.
pub const SESSION: &str = "session";

/// The `[confirm]` table of `settings.toml`.
#[derive(Resource, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct ConfirmSettings {
    /// Regexes added to the built-in ones.
    pub patterns: Vec<String>,
}

/// The patterns a `shell` command is checked against.
#[derive(Resource, Clone, Debug)]
pub struct DestructivePatterns(pub Vec<Regex>);

impl DestructivePatterns {
    /// The patterns of `sources`; one that is not a valid regex is left out
    /// with a warning.
    pub fn new(sources: impl IntoIterator<Item = String>) -> Self {
        let compile = |source: String| {
            Regex::new(&source)
                .inspect_err(|error| warn!("confirm: pattern `{source}` left out: {error}"))
                .ok()
        };
        Self(sources.into_iter().filter_map(compile).collect())
    }

    /// The first pattern `command` matches.
    pub fn matching(&self, command: &str) -> Option<&Regex> {
        self.0.iter().find(|pattern| pattern.is_match(command))
    }
}

/// The patterns the user allowed for the rest of the session, kept with
/// it across `/reload` and `/resume`.
#[derive(Resource, Reflect, Clone, Debug, Default)]
#[reflect(Resource, Saved, Default)]
pub struct SessionAllowances(pub Vec<String>);

/// This plugin's Gate system: it wants each destructive `shell` call about
/// to run approved, or refuses it with nobody to ask.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConfirmSystems;

/// Asks before a `shell` command matching a [`DestructivePatterns`] runs.
#[derive(Default)]
pub struct ConfirmDestructivePlugin;

impl Plugin for ConfirmDestructivePlugin {
    fn build(&self, app: &mut App) {
        rig_harness::load::<ApprovalPlugin>(app, "rig-basics", "");
        app.add_setting::<ConfirmSettings>("confirm");
        let own = app.world().resource::<ConfirmSettings>().patterns.clone();
        let built_in = BUILT_IN.iter().copied().map(str::to_owned);
        app.insert_resource(DestructivePatterns::new(built_in.chain(own)))
            .init_resource::<SessionAllowances>()
            .configure_sets(
                AgentPass,
                ConfirmSystems.in_set(Stage::Gate).before(ApprovalSystems),
            )
            .add_systems(AgentPass, gate.in_set(ConfirmSystems))
            .add_observer(remember);
    }
}

/// Wants each destructive `shell` call about to run approved, or refuses it
/// with nobody to ask; any other runs.
fn gate(
    mut calls: Query<
        (Entity, &ToolRequest, &ForAgent, &mut Decision),
        (ReadyToStart, ToolCalls, Without<Approved>),
    >,
    patterns: Res<DestructivePatterns>,
    allowed: Res<SessionAllowances>,
    answerers: Answerers,
    mut commands: Commands,
) {
    for (call, ToolRequest { call: request }, &ForAgent(agent), mut decision) in &mut calls {
        // A gate before this one decided it already: nothing to ask.
        if request.function.name.as_str() != Shell::NAME || decision.is_decided() {
            continue;
        }
        // Arguments the tool cannot read never run.
        let Ok(ShellArgs { command, .. }) = ShellArgs::deserialize(&request.function.arguments)
        else {
            continue;
        };
        let pattern = patterns
            .matching(&command)
            .map(|pattern| pattern.as_str().to_owned())
            .filter(|pattern| !allowed.0.contains(pattern));
        let Some(pattern) = pattern else {
            continue;
        };
        if !answerers.can_answer(Some(agent)) {
            decision.decide(
                Decider::plugin("confirm-destructive"),
                Outcome::refused(format!("`{command}` {HEADLESS}")),
            );
            continue;
        }
        let reason = ApprovalReason::new("confirm-destructive", format!("It matches `{pattern}`."))
            .remember(SESSION, "Allow for this session");
        commands
            .entity(call)
            .queue(NeedsApproval::add_reason(reason));
    }
}

/// Keeps the pattern of a call the user allowed for the session.
fn remember(
    remembered: On<Remembered>,
    calls: Query<&ToolRequest>,
    patterns: Res<DestructivePatterns>,
    mut allowed: ResMut<SessionAllowances>,
) {
    let Ok(ToolRequest { call }) = calls.get(remembered.entity) else {
        return;
    };
    let Ok(ShellArgs { command, .. }) = ShellArgs::deserialize(&call.function.arguments) else {
        return;
    };
    if let Some(pattern) = patterns.matching(&command).map(Regex::as_str)
        && remembered.key == SESSION
        && !allowed.0.iter().any(|it| it == pattern)
    {
        allowed.0.push(pattern.to_owned());
    }
}

#[cfg(test)]
mod tests;
