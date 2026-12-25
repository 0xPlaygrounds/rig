//! What the agents are doing, as the overlay shows it.

use bevy_ecs::prelude::*;
use rig_companion_proto::hud::{AgentPip, CompanionState, Mode, PipState, PluginToHud, Speaker};
use rig_harness::desktop::{DesktopOperator, LOUDEST, Spoken, Voice};
use rig_harness::prelude::*;
use rig_harness::roster::Seats;

use crate::host::Host;
use crate::mode::Companion;
use crate::policy::plain;

/// How an agent's last turn ended, until its next one starts.
#[derive(Component, Clone, Debug, PartialEq)]
pub(crate) enum LastTurn {
    Done(String),
    Failed(String),
}

/// What the overlay was last told.
#[derive(Resource, Default)]
pub(crate) struct Shown {
    state: Option<CompanionState>,
    roster: Option<Vec<AgentPip>>,
    mode: Option<Mode>,
}

impl Shown {
    /// A new overlay was told nothing yet.
    pub(crate) fn forget(&mut self) {
        *self = Self::default();
    }
}

fn brief(text: &str) -> String {
    let plain = plain(text.lines().find(|line| !line.trim().is_empty()).unwrap_or_default());
    let mut short: String = plain.trim().chars().take(140).collect();
    if plain.trim().chars().count() > 140 {
        short.push('…');
    }
    short
}

/// Keeps how each turn ended on its agent.
pub(crate) fn turn_ended(
    settled: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent)>,
    mut commands: Commands,
) {
    let Ok((outcome, &ForAgent(agent))) = turns.get(settled.entity) else {
        return;
    };
    let Ok(mut agent) = commands.get_entity(agent) else {
        return;
    };
    match outcome {
        TurnOutcome::Answered(message) => {
            let text = match message {
                message::Message::Assistant(reply) => reply
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        AssistantContent::Text(text) => Some(text.text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            agent.try_insert(LastTurn::Done(brief(&text)));
        }
        TurnOutcome::Failed(failure) => {
            agent.try_insert(LastTurn::Failed(brief(failure.why())));
        }
        TurnOutcome::Stopped(_) => {
            agent.try_remove::<LastTurn>();
        }
    }
}

/// Shows what was said aloud beside the companion.
pub(crate) fn speak(host: Res<Host>, mut spoken: MessageReader<Spoken>) {
    for Spoken { by_person, text } in spoken.read() {
        let speaker = if *by_person { Speaker::User } else { Speaker::Assistant };
        let text = plain(text).chars().take(400).collect();
        // Not beside an approval.
        host.hud().draw(PluginToHud::Transcript { speaker, text, is_final: true }).ok();
    }
}

/// Tells the overlay what changed: every agent, numbered as the user numbers them, and what the
/// one they look at is doing.
pub(crate) fn project(
    world: &mut World,
    agents: &mut QueryState<
        (
            Entity,
            &'static AgentId,
            &'static Name,
            Option<&'static rig_harness::agent_title::AgentTitle>,
            Option<&'static SpawnedBy>,
            Has<ActiveTurn>,
            Option<&'static LastTurn>,
        ),
        With<Agent>,
    >,
    calls: &mut QueryState<(&ForAgent, &ToolRequest, Has<Started>), (ToolCalls, Without<Settled>, Without<Outcome>)>,
    asks: &mut QueryState<Option<&ForAgent>, (With<Ask>, With<HoldOf>, Without<Outcome>)>,
) {
    let Some(host) = world.get_resource::<Host>().cloned() else {
        return;
    };
    if !host.hud().is_up() {
        return;
    }
    let operator = world.query_filtered::<Entity, With<DesktopOperator>>().iter(world).next();
    let voice = world.get_resource::<Voice>().copied().unwrap_or_default();
    let waiting: Vec<Option<Entity>> = asks.iter(world).map(|of| of.map(|of| of.0)).collect();
    let running: Vec<(Entity, String)> = calls
        .iter(world)
        .filter(|(.., started)| *started)
        .map(|(of, request, _)| (of.0, request.call.function.name.to_string()))
        .collect();
    let seats = world.get_resource::<Seats>();
    let shown = world.get_resource::<ShownAgent>().and_then(|shown| shown.0);
    let mut rows: Vec<_> = agents
        .iter(world)
        .map(|(entity, id, name, title, parent, busy, last)| {
            let number = seats.and_then(|seats| seats.number(id));
            let state = match last {
                _ if waiting.contains(&Some(entity)) => PipState::Waiting,
                _ if busy => PipState::Working,
                Some(LastTurn::Failed(_)) => PipState::Error,
                Some(LastTurn::Done(_)) => PipState::Done,
                None => PipState::Idle,
            };
            let title = title.map(|t| t.0.as_str()).filter(|t| !t.trim().is_empty()).unwrap_or(name);
            let title = brief(title);
            let name = number.map_or_else(|| title.clone(), |n| format!("{n} {title}"));
            // Numbered agents first, then other roots, then subagents.
            let order = (parent.is_some(), number.unwrap_or(usize::MAX), id.0.clone());
            (order, entity, AgentPip { id: id.0.clone(), name, state, active: false }, last.cloned())
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    // The desktop operator while it is at work, for the companion is its face; else the agent the
    // person looks at.
    let at = |agent: Option<Entity>| rows.iter().position(|(_, entity, ..)| Some(*entity) == agent);
    let active = at(operator)
        .filter(|at| rows.get(*at).is_some_and(|(.., pip, _)| matches!(pip.state, PipState::Working | PipState::Waiting)))
        .or_else(|| at(shown))
        .unwrap_or(0);
    if let Some((.., pip, _)) = rows.get_mut(active) {
        pip.active = true;
    }
    let companion = world.resource::<Companion>();
    let state = match rows.get(active) {
        _ if companion.paused => CompanionState::Paused,
        _ if !waiting.is_empty() => CompanionState::WaitingConfirm,
        Some((_, entity, pip, last)) => {
            let tool = running.iter().find(|(of, _)| of == entity);
            match (pip.state, tool, last) {
                (PipState::Working, Some((_, tool)), _) => CompanionState::Working {
                    label: tool.clone(),
                    agent_id: pip.id.clone(),
                },
                (PipState::Working, None, _) => CompanionState::Thinking,
                _ if voice.open => CompanionState::Listening {
                    mic_level: Some(f32::from(voice.level) / f32::from(LOUDEST)),
                },
                (_, _, Some(LastTurn::Failed(msg))) => CompanionState::Error { msg: msg.clone() },
                (_, _, Some(LastTurn::Done(summary))) => CompanionState::Done { summary: summary.clone() },
                _ => CompanionState::Idle,
            }
        }
        None => CompanionState::Idle,
    };
    let mode = companion.mode();
    let mut roster: Vec<AgentPip> = rows.into_iter().map(|(_, _, pip, _)| pip).collect();
    roster.truncate(64);

    let mut last = world.resource_mut::<Shown>();
    let mut told = Vec::new();
    if last.mode != Some(mode) {
        last.mode = Some(mode);
        told.push(PluginToHud::ModeChanged { mode });
    }
    if last.roster.as_ref() != Some(&roster) {
        last.roster = Some(roster.clone());
        told.push(PluginToHud::Roster { agents: roster });
    }
    if last.state.as_ref() != Some(&state) {
        last.state = Some(state.clone());
        told.push(PluginToHud::State { state });
    }
    for message in told {
        host.hud().send(message);
    }
}

/// Shows a mode above `guide` in the status line, where the person at the terminal looks.
#[cfg(feature = "tui")]
pub(crate) fn status_line(companion: Res<Companion>, mut status: ResMut<rig_tui::AppStatus>) {
    use rig_tui::{Side, StatusItem, Tone};
    if companion.is_changed() {
        let item = StatusItem::new("companion", Side::Left, 92, 10);
        status.0.show(match companion.mode() {
            Mode::Guide => item.says("", Tone::Plain),
            Mode::Background => item.says("◇ background", Tone::Yellow),
            Mode::Drive => item.says("◆ drive", Tone::Red),
        });
    }
}
