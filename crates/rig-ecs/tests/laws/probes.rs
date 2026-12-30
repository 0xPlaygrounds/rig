//! The probes: observers and readers that write the timeline.

use bevy_ecs::query::QueryData;
use bevy_ecs::system::SystemParam;
use bevy_time::TimeSystems;
use rig_core::completion::CompletionResponse;
use rig_core::effect::Answered;
use rig_core::error::ErrorKind;
use rig_ecs::StopTurnsOnExit;
use rig_ecs::prelude::*;

use crate::sim::Sim;
use crate::timeline::{End, Fact, Id, Kind, Slot, TurnKey, words};

/// An effect as a probe or a plugin finds it.
#[derive(QueryData)]
pub(crate) struct Seen {
    pub(crate) entity: Entity,
    pub(crate) effect: &'static Effect,
    pub(crate) decision: &'static Decision,
    pub(crate) outcome: Option<&'static Outcome>,
    pub(crate) message: Option<&'static Incoming>,
    pub(crate) tool: Option<&'static ToolRequest>,
    pub(crate) turn_call: Has<TurnCall>,
    pub(crate) agent: Option<&'static ForAgent>,
    pub(crate) of: Option<&'static CallOf>,
    pub(crate) admitted: Option<Ref<'static, Admitted>>,
    pub(crate) started: Has<Started>,
    pub(crate) superseded: Option<&'static SupersededBy>,
    pub(crate) settled: Has<Settled>,
    built: Has<ModelRequest>,
    asked: Has<EffectRequest>,
    slot: Option<&'static InReply>,
    holds: Has<Holds>,
    restored: Has<Restored>,
}

impl SeenItem<'_, '_> {
    /// Whether the kernel owes a record for it: one for an effect of its
    /// kind, unless it came back settled with its result, which an earlier
    /// run recorded. One a stop cancels before it is admitted has none.
    fn known(&self) -> bool {
        let answered = self.outcome.is_some_and(|outcome| outcome.0.is_ok());
        let back = self.restored && self.settled && self.admitted.is_none() && answered;
        let kind = self.message.is_some() || self.tool.is_some() || self.built || self.asked;
        kind && !back
    }

    /// Whether something holds it, which does nothing to a message.
    fn held(&self) -> bool {
        self.holds && self.message.is_none()
    }

    pub(crate) fn kind(&self) -> Kind {
        if self.message.is_some() {
            Kind::Message
        } else if self.tool.is_some() {
            Kind::Tool
        } else if self.built || self.turn_call {
            Kind::Model
        } else {
            Kind::Other
        }
    }

    /// The answer it has in words. A message's says what became of it, and
    /// is none when it was taken over or refused.
    fn says(&self) -> Option<String> {
        let outcome = self.outcome?;
        match self.kind() {
            Kind::Tool => {
                let result = outcome.tool_result();
                let parts = result.output().as_content().iter();
                Some(parts.map(|part| part.to_text("")).collect())
            }
            Kind::Model => outcome.completion().map(CompletionResponse::text),
            Kind::Message => match &outcome.0 {
                Ok(Answered::Custom { payload }) => {
                    let how = payload.as_str()?;
                    let kernels = ["delivered", "recalled"].contains(&how);
                    kernels.then(|| how.to_owned())
                }
                _ => None,
            },
            Kind::Other => None,
        }
    }
}

/// What the probes call agents, turns and effects by.
#[derive(SystemParam)]
struct Names<'w, 's> {
    ids: Query<'w, 's, &'static AgentId>,
    turns: Query<
        'w,
        's,
        (
            &'static Turn,
            Option<&'static TurnOutcome>,
            Option<&'static ForAgent>,
        ),
    >,
    sim: Res<'w, Sim>,
}

impl Names<'_, '_> {
    fn agent(&self, agent: Entity) -> String {
        let id = self.ids.get(agent);
        id.map_or_else(|_| "nobody".to_owned(), |id| id.0.clone())
    }

    /// The turn `effect` is a call of, and how that turn ends, if it does.
    fn turn(&self, effect: &SeenItem) -> Option<(TurnKey, Option<&TurnOutcome>)> {
        let (turn, outcome, _) = self.turns.get(effect.of?.0).ok()?;
        let agent = self.agent(effect.agent?.0);
        Some((TurnKey(agent, turn.index), outcome))
    }

    fn id(&self, effect: &SeenItem) -> Id {
        let epoch = self.sim.with(|sim| sim.epoch);
        Id(epoch, effect.effect.id().as_u64())
    }
}

fn on_spawned(added: On<Add<Effect>>, effects: Query<Seen>, names: Names) {
    let Ok(effect) = effects.get(added.entity) else {
        return;
    };
    let id = names.id(&effect);
    let text = match (effect.message, effect.tool) {
        (Some(message), _) => message.joined_text(),
        (_, Some(ToolRequest { call })) => call.function.name.as_str().to_owned(),
        _ => String::new(),
    };
    let call = effect.tool.and_then(|ToolRequest { call }| {
        let arguments = call.function.raw_arguments();
        words(&arguments, 'c').into_iter().next()
    });
    names.sim.with(|sim| sim.ids.insert(added.entity, id));
    names.sim.note(Fact::Spawned {
        id,
        kind: effect.kind(),
        agent: effect
            .agent
            .map_or_else(String::new, |agent| names.agent(agent.0)),
        text,
        call,
        restored: effect.restored,
    });
}

fn on_asked(added: On<Add<InReply>>, effects: Query<Seen>, names: Names) {
    if let Ok(effect) = effects.get(added.entity)
        && let (Some(slot), Some(agent)) = (effect.slot, effect.agent)
    {
        let slot = Slot(names.agent(agent.0), slot.at());
        let id = names.id(&effect);
        names.sim.note(Fact::Asked { id, slot });
    }
}

fn on_admitted(added: On<Add<Admitted>>, effects: Query<Seen>, names: Names) {
    if let Ok(effect) = effects.get(added.entity) {
        let id = names.id(&effect);
        let turn = names.turn(&effect).map(|(turn, _)| turn);
        names.sim.note(Fact::Admitted { id, turn });
    }
}

fn on_held(added: On<Add<Holds>>, effects: Query<Seen>, names: Names) {
    // A hold on a turn is on no effect.
    if let Ok(effect) = effects.get(added.entity)
        && effect.held()
    {
        let id = names.id(&effect);
        names.sim.note(Fact::Held { id });
    }
}

fn on_superseded(added: On<Add<SupersededBy>>, effects: Query<Seen>, names: Names) {
    if let Ok(effect) = effects.get(added.entity) {
        let id = names.id(&effect);
        let by = effect.superseded.map(SupersededBy::successor);
        let by = by.and_then(|by| effects.get(by).ok());
        let by = by.map(|by| names.id(&by));
        names.sim.note(Fact::Superseded { id, by });
    }
}

fn on_started(added: On<Add<Started>>, effects: Query<Seen>, names: Names) {
    let Ok(effect) = effects.get(added.entity) else {
        return;
    };
    let turn = names.turn(&effect);
    let over = turn.as_ref().and_then(|(_, outcome)| *outcome);
    let over = matches!(over, Some(TurnOutcome::Failed(_) | TurnOutcome::Stopped(_)));
    // A message its agent had before a restart is marked, not started.
    let marked = effect.message.is_some() && effect.restored && effect.admitted.is_none();
    let against = [
        (effect.held(), "held"),
        (effect.decision.is_decided(), "decided"),
        (effect.outcome.is_some(), "answered"),
        (effect.superseded.is_some(), "superseded"),
        (effect.admitted.is_none(), "not admitted"),
        (over, "a call of a turn that is over"),
    ];
    let against = against.into_iter().filter(|(is, _)| *is && !marked);
    names.sim.note(Fact::Started {
        id: names.id(&effect),
        turn: turn.map(|(turn, _)| turn),
        restored: effect.restored,
        against: against.map(|(_, why)| why).collect(),
    });
}

fn on_settled(
    added: On<Add<Settled>>,
    effects: Query<Seen>,
    holds: Query<(), With<Holds>>,
    names: Names,
) {
    if let Ok(effect) = effects.get(added.entity) {
        let turn = names.turn(&effect);
        let stopped = matches!(turn, Some((_, Some(TurnOutcome::Stopped(_)))));
        let cancelled = effect
            .outcome
            .and_then(|outcome| outcome.0.as_ref().err())
            .is_some_and(|report| report.kind == ErrorKind::Cancelled);
        let says = effect.says();
        names.sim.note(Fact::Settled {
            id: names.id(&effect),
            held: effect.held(),
            superseded: effect.superseded.is_some(),
            cut: stopped || cancelled,
            known: effect.known(),
            says,
        });
    }
    if let Ok((turn, Some(outcome), Some(agent))) = names.turns.get(added.entity) {
        let how = match outcome {
            TurnOutcome::Answered(_) => End::Answered,
            TurnOutcome::Failed(why) => End::Failed(why.why().to_owned()),
            TurnOutcome::Stopped(stop) => End::Stopped(stop.cause().to_string()),
        };
        names.sim.note(Fact::Ended {
            turn: TurnKey(names.agent(agent.0), turn.index),
            how,
            held: holds.contains(added.entity),
        });
    }
}

fn on_gone(removed: On<Remove<Effect>>, effects: Query<Seen>, names: Names) {
    if let Ok(effect) = effects.get(removed.entity) {
        names.sim.note(Fact::Despawned {
            id: names.id(&effect),
            known: effect.known(),
        });
    }
}

fn on_began(added: On<Add<TurnOf>>, turns: Query<(&TurnOf, &Turn)>, names: Names) {
    if let Ok((of, turn)) = turns.get(added.entity) {
        let agent = names.agent(of.0);
        names.sim.note(Fact::Began(TurnKey(agent, turn.index)));
    }
}

fn on_reached(reached: On<StopReached>, names: Names) {
    names.sim.note(Fact::Reached {
        agent: names.agent(reached.event_target()),
        cause: reached.cause().to_string(),
    });
}

fn on_frame_start(time: Res<Time>, sim: Res<Sim>) {
    sim.with(|sim| sim.now = time.elapsed());
}

fn on_pass(sim: Res<Sim>) {
    sim.note(Fact::Pass);
}

fn on_leaving(sim: Res<Sim>) {
    if sim.with(|sim| sim.leaving) {
        sim.note(Fact::Leaving);
    }
}

/// Reads what the frame wrote, last of all.
fn on_frame(
    mut records: MessageReader<EffectRecorded>,
    mut deltas: MessageReader<StreamDelta>,
    mut recalled: MessageReader<Recalled>,
    ids: Query<&AgentId>,
    sim: Res<Sim>,
) {
    for StreamDelta { effect, event, .. } in deltas.read() {
        if let (StreamEvent::Text { text, .. }, Some(id)) = (event, sim.id(*effect)) {
            let text = text.clone();
            sim.note(Fact::Told { id, text });
        }
    }
    for Recalled { agent, text, .. } in recalled.read() {
        if let Ok(agent) = ids.get(*agent) {
            let (agent, text) = (agent.0.clone(), text.clone());
            sim.note(Fact::Recalled { agent, text });
        }
    }
    let epoch = sim.with(|sim| sim.epoch);
    for EffectRecorded(record) in records.read() {
        let by = record.decided_by.as_ref().map(|by| match by {
            Decider::Plugin(name) => name.to_string(),
            other => format!("{other:?}"),
        });
        sim.note(Fact::Recorded {
            id: Id(epoch, record.id.as_u64()),
            by,
        });
    }
    sim.note(Fact::Frame { epoch });
}

pub(crate) fn add(app: &mut App) {
    app.add_systems(First, on_frame_start.after(TimeSystems))
        .add_systems(AgentPass, on_pass.in_set(Stage::Arrive))
        .add_systems(
            Last,
            (
                on_leaving.before(StopTurnsOnExit),
                on_frame.after(StopTurnsOnExit),
            ),
        )
        .add_observer(on_spawned)
        .add_observer(on_asked)
        .add_observer(on_admitted)
        .add_observer(on_held)
        .add_observer(on_superseded)
        .add_observer(on_started)
        .add_observer(on_settled)
        .add_observer(on_gone)
        .add_observer(on_began)
        .add_observer(on_reached);
}
