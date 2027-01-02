//! Subagents: agents that start, message and wait on other agents, built
//! only on the kernel's public API: open tools, an effect of its own
//! ([`SpawnSubagent`]), spawned agents ([`SpawnedBy`]), messages
//! ([`Incoming`]) with an [`Author`], [`TurnOutcome`], [`Restored`] work and
//! saved components. Leave [`SubagentsPlugin`] out of the app, or replace
//! it, and there are no subagents.
//!
//! - `task` spawns a child with its own model, reasoning setting, tools,
//!   [`WorkDir`] (`cwd`) and [`Environment`]. It answers with the id; the
//!   final report arrives as a message. A `[subagent_fallback]`
//!   route may explicitly authorize another bridge model on spent quota;
//!   a call that names no model or tools gets the [`SubagentDefaults`] of
//!   the `[subagents]` settings table, as `task`'s description says;
//!   `message` sends a child or a peer a request, or any agent it can reach
//!   a message; `wait` keeps the caller's turn open until an agent messages
//!   it, another message that joins the turn arrives, which leaves its
//!   other calls alone unless it steers, or the awaited agent ends its turn
//!   without owing it a report. Ambiguous short ids are refused.
//! - Each request stays in the asker's [`Awaiting`] (saved) until the
//!   report on it arrives: the asked agent's final answer is its report on
//!   every request it owes, a message marked [`Report`] to each asker.
//!   Until then it can reach its askers. A restart reports open requests
//!   as stopped, and those a finished agent owes as it finished.
//! - Every message between agents, and every report, goes with its
//!   addressee's next model call, or starts a turn of an idle one.
//! - Stopping an agent's turn stops its subagents' turns too
//!   ([`StopTurn`] follows [`SpawnedBy`]). A subagent stopped so reports
//!   why as a note from this plugin ([`DeliveryMode::Inform`]) that starts
//!   no turn of the agent that asked: its model reads it with its next
//!   turn. One whose turn a plugin ends, such as for a budget, reports as
//!   any other.
//! - A subagent's [`Lifecycle`] says whether it works, waits on an agent
//!   that owes it a report, or finished.
//! - `/agents` ([`AgentPickerPlugin`]) lists the agents and shows one.
//!   With the default `tui` feature, each agent's status line says its
//!   name and the agents at work.
//! - Subagents are told their role in prompt sections of their own
//!   ([`SectionOf`]). A request or `wait` that would make agents wait on
//!   each other is refused.
//!
//! Every agent is spawned through a [`SpawnSubagent`] effect, so other
//! plugins shape spawning with ordinary stage systems, as below.
//! A plugin spawns its own [`Role::Helper`] the same way. Reports are
//! messages like any other, so a plugin edits or takes them over as it
//! would any message.
//!
//! ```
//! use rig_harness::prelude::*;
//! use rig_basics::subagents::{Role, SpawnSubagent, SpawnedAgent};
//!
//! /// Subagents (not helpers) get only the read-only tools.
//! fn read_only(
//!     mut requests: Query<&mut SpawnSubagent, Added<Admitted>>,
//!     tools: Query<(&ToolDef, &Footprint)>,
//! ) {
//!     let reading = tools.iter().filter(|(_, footprint)| footprint.0.reads_only());
//!     let reading: Vec<String> = reading.map(|(def, _)| def.0.name.to_string()).collect();
//!     for mut request in requests.iter_mut().filter(|request| request.role == Role::Task) {
//!         request.tools = Some(reading.clone());
//!     }
//! }
//!
//! /// An agent nothing spawned starts one subagent, no more.
//! fn one_at_a_time(
//!     mut requests: Query<
//!         (&ForAgent, &mut Decision),
//!         (ReadyToStart, PluginEffects, With<SpawnSubagent>, Without<Ask>),
//!     >,
//!     roots: Query<&Spawned, Without<SpawnedBy>>,
//! ) {
//!     for (ForAgent(parent), mut decision) in &mut requests {
//!         if roots.get(*parent).is_ok_and(|spawned| spawned.iter().next().is_some()) {
//!             decision.decide(Decider::plugin("one-at-a-time"), Resolution::refused("one at a time"));
//!         }
//!     }
//! }
//!
//! /// Tells each new agent where the project's notes are.
//! fn with_notes(spawned: Query<&SpawnedAgent, ReadyToSettle>, mut commands: Commands) {
//!     for agent in &spawned {
//!         let notes = PromptSection::new(PromptSection::ORDER_PROJECT, "notes", "See NOTES.md.");
//!         commands.spawn((notes, SectionOf(agent.0)));
//!     }
//! }
//!
//! let mut app = App::new();
//! app.add_systems(AgentPass, (
//!     read_only.in_set(Stage::Prepare),
//!     one_at_a_time.in_set(Stage::Gate),
//!     with_notes.in_set(Stage::Review),
//! ));
//! ```

use rig_ecs::session_log::Never;
use rig_harness::prelude::*;
use serde::{Deserialize, Serialize};

use crate::agent_picker::AgentPickerPlugin;
use crate::approval::ApprovalPlugin;

#[cfg(feature = "tui")]
mod agents;
mod fallback;
mod lifecycle;
#[cfg(feature = "tui")]
mod looks;
mod spawn;
mod tools;

#[cfg(feature = "tui")]
pub use looks::SubagentLooks;
pub use spawn::{Role, SUBAGENT, SpawnSubagent, SpawnedAgent};
pub use tools::{MESSAGE, TASK, WAIT};

/// The name the subagent tools decide effects and write notes as
/// ([`Decider::plugin`], [`Author::plugin`]), in effect logs and
/// conversations: the module's.
pub const ORIGIN: &str = "subagents";

/// Adds the `task`, `message` and `wait` tools, spawning the agents
/// [`SpawnSubagent`] asks for, the subagents' lifecycle and the reports
/// that answer their requests, and the kernel's
/// [`Subagents`](rig_ecs::spawn::Subagents) marker, with which code mode
/// offers agents; with the `tui` feature (on by default),
/// also how the terminal view draws the tools' calls.
#[derive(Default)]
pub struct SubagentsPlugin;

impl Plugin for SubagentsPlugin {
    fn build(&self, app: &mut App) {
        rig_harness::load::<ApprovalPlugin>(app, "rig-basics", "");
        rig_harness::load::<AgentPickerPlugin>(app, "rig-basics", "");
        app.init_resource::<rig_ecs::spawn::Subagents>()
            .init_resource::<ProjectWorkspace>()
            .add_setting::<SubagentDefaults>("subagents")
            .keeps_saved::<Subtask>()
            .keeps_saved::<Helper>()
            .keeps_saved::<Peers>()
            .keeps_saved::<Environment>()
            .keeps_saved::<Awaiting>();
        spawn::add(app);
        tools::add(app);
        lifecycle::add(app);
        fallback::add(app);
        #[cfg(feature = "tui")]
        looks::add(app);
        #[cfg(feature = "tui")]
        agents::add(app);
    }
}

/// The `[subagents]` settings table: what a `task` call that names no
/// `model` or `tools` gives its subagent.
#[derive(
    rig_harness::rig_core::schemars::JsonSchema,
    Resource,
    Deserialize,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
)]
#[schemars(crate = "rig_harness::rig_core::schemars", extend("x-rig-public" = true))]
#[serde(default, deny_unknown_fields)]
pub struct SubagentDefaults {
    /// A catalog model as `vendor/model`; the parent's when `None`.
    pub model: Option<String>,
    /// Tools of the parent's; all of the parent's when `None`.
    pub tools: Option<Vec<String>>,
}

/// On a subagent: it runs a task, whose short title is its
/// [`AgentTitle`], which names it. A fork of it is no subagent.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Saved(Never), Default, Clone, Debug)]
pub struct Subtask;

/// On a helper a plugin spawned ([`Role::Helper`]); its title is its
/// [`AgentTitle`], which names it.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Saved, Default, Clone, Debug)]
pub struct Helper;

/// On a message: it is an agent's report on requests it was sent; its
/// author names the agent and the last request.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Report;

/// On a subagent: it may `message` and `wait` for its siblings that have
/// [`Peers`] too, and they for it. A `task` with `peers` set inserts it.
#[derive(Component, Reflect, Clone, Debug, Default)]
#[reflect(Component, Saved, Default, Clone, Debug)]
pub struct Peers;

/// On an agent: the requests it sent other agents, oldest first, until the
/// report on each arrives in its conversation or inbox. The report and the
/// clearing go into the asker's log with one append, so a restore sends
/// again a report that log lost, and never one it kept. A restore that
/// finds a report there takes its requests off. Saved; a fork waits for none.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[reflect(
    opaque,
    Component,
    Saved(Never),
    Default,
    Clone,
    Debug,
    Serialize,
    Deserialize
)]
#[serde(transparent)]
pub struct Awaiting(pub Vec<Request>);

impl Awaiting {
    fn ask(commands: &mut Commands, from: Entity, to: &AgentId, id: RequestId) -> RequestId {
        let request = Request {
            id: id.clone(),
            to: to.clone(),
        };
        commands
            .entity(from)
            .entry::<Self>()
            .or_default()
            .and_modify(|mut open| open.0.push(request));
        id
    }

    /// The prefix a report names. Only requests to its author are covered.
    fn through(&self, author: &Author) -> Option<std::ops::RangeToInclusive<usize>> {
        let from = author.from.as_ref()?;
        let named = author.request.as_ref()?;
        self.0
            .iter()
            .rposition(|r| &r.to.0 == from && &r.id == named)
            .map(|last| ..=last)
    }

    fn settle(&mut self, author: &Author) -> bool {
        let Some(prefix) = self.through(author) else {
            return false;
        };
        self.0
            .extract_if(prefix, |r| Some(&r.to.0) == author.from.as_ref())
            .for_each(drop);
        true
    }
}

/// A request an agent waits for a report on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    /// The call that asked, by its asker and its place, which the report
    /// names.
    pub id: RequestId,
    /// The agent asked, which owes the report.
    pub to: AgentId,
}

/// On a subagent: what it must know of its environment that it cannot see,
/// such as how to reach another machine, as the agent that started it
/// said in `task`, or that agent's own. A section of its system prompt,
/// and its own subagents get it too. Saved.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Saved, Default, Clone, Debug)]
pub struct Environment(pub String);

/// On a subagent: where it stands with the requests it owes. It never
/// changes in place; each insert is a step. A restored agent has none
/// until its next turn.
#[derive(Component, Reflect, Clone, Debug, PartialEq, Eq)]
#[component(immutable)]
#[reflect(Component, Clone, Debug)]
pub enum Lifecycle {
    /// A turn runs, its task is about to start one, or a background
    /// call still owes it a result.
    Working,
    /// One agent whose report can carry it on. [`Awaiting`] holds the
    /// full set of outstanding requests. It reports nothing meanwhile.
    WaitingOn(Entity),
    /// Its turn ended and nothing it asked is open: this is its report on
    /// every request it owes. A rewrite of the session that changes it
    /// inserts it again, mapped.
    Finished(ReportBody),
}

/// What a finished subagent reports, which says how the report is delivered.
#[derive(Reflect, Clone, Debug, PartialEq, Eq)]
#[reflect(Clone, Debug)]
pub enum ReportBody {
    /// Its answer, or why there is none: goes with the asker's next model
    /// call, or starts a turn of an idle one.
    Reply(String),
    /// Why a stop that reached it, not one a plugin ended it alone with, left
    /// no answer: a note that starts no turn.
    StopNote(String),
}

/// On an open `wait` call: the agent it waits for.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship(relationship_target = AwaitedBy)]
pub struct Awaits(pub Entity);

/// On an agent: the calls waiting for a message or final report from it.
#[derive(Component, Reflect, Debug)]
#[reflect(Component)]
#[relationship_target(relationship = Awaits)]
pub struct AwaitedBy(Vec<Entity>);

/// A call's answer.
fn answered(text: String) -> Resolution {
    ToolResult::success(text.into()).into()
}

/// A call's refusal.
fn refused(why: String) -> Resolution {
    ToolResult::failed(ToolExecutionError::other(why)).into()
}

#[cfg(test)]
mod tests;
