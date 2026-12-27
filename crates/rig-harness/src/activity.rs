//! What each agent is doing: its [`Activity`], the one place a view reads
//! it from. It comes from all of the agent's work ([`AgentWork`]), not only
//! its turn: a question waiting for the user's answer, and a plugin's named
//! effect for the agent, such as a review after the turn, count too.
//!
//! [`Activity`] is updated in `PostUpdate`, in [`ActivitySystems`], and
//! changes only when what it says changes, so `Changed<Activity>` tells a
//! view to redraw. It can be a frame old: code that must not act on a
//! working agent asks [`ActiveTurn`] and
//! [`BackgroundWork`](rig_ecs::turn::BackgroundWork).

use std::fmt;

use crate::prelude::*;

/// Keeps every agent's [`Activity`]; part of the harness.
#[derive(Default)]
pub struct ActivityPlugin;

impl Plugin for ActivityPlugin {
    fn build(&self, app: &mut App) {
        app.register_required_components::<Agent, Activity>()
            .add_systems(PostUpdate, update_activity.in_set(ActivitySystems));
    }
}

/// The system in `PostUpdate` that updates each agent's [`Activity`]. A
/// view that reads it in `PostUpdate` runs after it.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ActivitySystems;

/// What an agent is doing; on every agent.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component)]
pub struct Activity {
    /// Its status.
    pub status: ActivityStatus,
    /// Its turn's tool calls without an output yet, in order.
    pub tools: Vec<ToolActivity>,
}

impl Activity {
    /// Whether a turn or other work runs, or a question waits.
    pub fn is_busy(&self) -> bool {
        self.status != ActivityStatus::Idle
    }
}

/// What a line about the agent says: the tools that run, else the status.
impl fmt::Display for Activity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.status != ActivityStatus::RunningTools || self.tools.is_empty() {
            return self.status.fmt(f);
        }
        for (at, tool) in self.tools.iter().enumerate() {
            let comma = if at == 0 { "" } else { ", " };
            let state = match tool.held_by.is_empty() {
                false => "held · ",
                true if tool.waiting => "queued · ",
                true => "",
            };
            write!(f, "{comma}{state}{}", tool.name)?;
        }
        Ok(())
    }
}

impl ActivityStatus {
    /// Whether it is work the agent does itself, not a wait.
    pub fn works(&self) -> bool {
        matches!(
            self,
            Self::Thinking | Self::Writing | Self::RunningTools | Self::Busy(_)
        )
    }
}

/// An agent's status.
#[derive(Reflect, Clone, Debug, Default, PartialEq, Eq)]
pub enum ActivityStatus {
    /// No turn runs.
    #[default]
    Idle,
    /// Waiting for its model.
    Thinking,
    /// Its model's answer streams: text or a tool call.
    Writing,
    /// Its tools run.
    RunningTools,
    /// A plugin's effect for the agent runs, in its turn or after it, such
    /// as a summary of the older conversation; the effect's [`Name`], such
    /// as `compacting`.
    Busy(String),
    /// A question for the user about the agent waits for its answer; the
    /// [`Ask`]'s title. An inline one shows only while no turn runs.
    Asking(String),
    /// Waiting `seconds` before retry `attempt` of a failed model call.
    Retrying {
        /// The retry's number, from 1.
        attempt: u32,
        /// Whole seconds left, rounded up.
        seconds: u64,
    },
}

impl fmt::Display for ActivityStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Idle => f.write_str("idle"),
            Self::Thinking => f.write_str("thinking"),
            Self::Writing => f.write_str("writing"),
            Self::RunningTools => f.write_str("running tools"),
            Self::Busy(what) => f.write_str(what),
            Self::Asking(title) => write!(f, "asking: {title}"),
            Self::Retrying { attempt, seconds } => write!(f, "retry {attempt} in {seconds}s"),
        }
    }
}

/// A tool call of the turn without an outcome yet.
#[derive(Reflect, Clone, Debug, PartialEq, Eq)]
pub struct ToolActivity {
    /// The tool's name.
    pub name: String,
    /// Whether it waits for earlier calls of its reply.
    pub waiting: bool,
    /// The names of the holds on it, which say why, such as `approval`;
    /// empty when nothing holds it. A hold without a [`Name`] is
    /// [`UNNAMED_HOLD`].
    pub held_by: Vec<String>,
    /// Its [`ToolProgress`] line, which its owner keeps current while it
    /// runs, such as `12 of 40 files`.
    pub progress: Option<String>,
}

/// What [`ToolActivity::held_by`] calls a hold without a [`Name`].
pub const UNNAMED_HOLD: &str = "unnamed hold";

/// Each agent's activity, from its questions, its turn's calls and its
/// other work.
fn update_activity(
    mut agents: Query<(&mut Activity, Option<&ActiveTurn>, Option<&AgentWork>), With<Agent>>,
    turns: Query<&Calls>,
    detached: Query<(), (With<Detached>, Without<Settled>)>,
    tools: Query<
        (
            &ToolRequest,
            Has<Waiting>,
            Option<&Holds>,
            Option<&ToolProgress>,
            Has<Outcome>,
        ),
        Without<Settled>,
    >,
    (holds, names): (Query<&Holds>, Query<&Name>),
    waits: Query<&Backoff>,
    others: Query<
        &Name,
        (
            With<Effect>,
            Without<TurnCall>,
            Without<ToolRequest>,
            Without<Incoming>,
            Without<Ask>,
            Without<Settled>,
        ),
    >,
    asks: Query<&Ask, (Without<Outcome>, Without<Settled>)>,
    partials: Query<&Partial, (Without<Settled>, Without<SupersededBy>)>,
) {
    for (mut activity, turn, work) in &mut agents {
        let work = || work.into_iter().flat_map(AgentWork::iter);
        // An inline question leaves a running turn its status: the turn
        // does not wait for it.
        let asking = asks
            .iter_many(work())
            .flatten()
            .find(|ask| turn.is_none() || !ask.inline)
            .map(|ask| ActivityStatus::Asking(ask.title.clone()));
        // Detached tools belong to the agent, not to its current turn.
        let background = || work().filter(|&call| detached.contains(call));
        if turn.is_none() && background().next().is_none() {
            let named = work().find_map(|effect| others.get(effect).ok());
            let status = asking
                .or_else(|| named.map(|name| ActivityStatus::Busy(name.as_str().to_owned())))
                .unwrap_or_default();
            activity.set_if_neq(Activity {
                status,
                tools: Vec::new(),
            });
            continue;
        }
        let calls = turn.and_then(|turn| turns.get(turn.turn()).ok());
        let calls = || calls.into_iter().flat_map(Calls::iter).chain(background());
        // A failed model call waits for its retry, held by its backoff.
        let backoff = holds
            .iter_many(calls())
            .flatten()
            .find_map(|held| held.iter().find_map(|hold| waits.get(hold).ok()));
        let status = if let Some(asking) = asking {
            asking
        } else if let Some(wait) = backoff {
            ActivityStatus::Retrying {
                attempt: wait.attempt,
                seconds: wait.seconds_left(),
            }
        } else if let Some(name) = calls().find_map(|call| others.get(call).ok()) {
            ActivityStatus::Busy(name.as_str().to_owned())
        } else if calls().any(|call| tools.contains(call)) {
            ActivityStatus::RunningTools
        } else if partials
            .iter_many(calls())
            .flatten()
            .any(|partial| !partial.text.trim().is_empty() || !partial.calls.is_empty())
        {
            ActivityStatus::Writing
        } else {
            ActivityStatus::Thinking
        };
        let open_tools = tools
            .iter_many(calls())
            .flatten()
            .filter(|(.., done)| !done)
            .map(|(request, waiting, held, progress, _)| ToolActivity {
                name: request.call.function.name.as_str().to_owned(),
                waiting,
                held_by: held
                    .into_iter()
                    .flat_map(Holds::iter)
                    .map(|hold| {
                        names
                            .get(hold)
                            .map_or(UNNAMED_HOLD, Name::as_str)
                            .to_owned()
                    })
                    .collect(),
                progress: progress.map(|ToolProgress(line)| line.clone()),
            })
            .collect();
        activity.set_if_neq(Activity {
            status,
            tools: open_tools,
        });
    }
}

#[cfg(test)]
mod tests;
