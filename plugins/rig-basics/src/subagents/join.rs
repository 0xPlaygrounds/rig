//! A task can keep its call open for the native report. The worker still
//! belongs to the parent agent, even if the calling program exits.

use crate::agent_picker::{Evidence, TeamFact};
use rig_core::effect::Answered;
use rig_harness::prelude::*;

use super::lifecycle::{StoppedEarly, final_answer};
use super::spawn::Brief;
use super::{Awaiting, Awaits, Lifecycle, ORIGIN, Report, Request, answered, refused};

#[derive(Component)]
pub(super) struct Inputs {
    pub(super) run: Entity,
    pub(super) workers: std::collections::BTreeSet<Entity>,
}

#[derive(Component)]
pub(super) struct Published {
    pub(super) run: Entity,
    pub(super) request: RequestId,
}

// Publish only a successful settled result, never an answer held in Review.
fn publish(
    settled: On<Add<Settled>>,
    calls: Query<(&Inputs, &Join, &Awaits, &Outcome), ToolCalls>,
    mut commands: Commands,
) {
    if let Ok((inputs, join, worker, outcome)) = calls.get(settled.entity)
        && let Ok(Answered::ToolResult { result }) = &outcome.0
        && result.is_success()
    {
        commands.entity(worker.0).try_insert(Published {
            run: inputs.run,
            request: join.request.id.clone(),
        });
    }
}

#[derive(Component)]
struct Declaration;

fn declare(
    added: On<Add<Join>>,
    declarations: Query<(&Inputs, &Awaits), Without<Outcome>>,
    sources: Query<&Published>,
    mut commands: Commands,
) {
    if let Ok((inputs, &Awaits(worker))) = declarations.get(added.entity) {
        for &source in &inputs.workers {
            if sources
                .get(source)
                .is_ok_and(|receipt| receipt.run == inputs.run)
            {
                commands.spawn((
                    Declaration,
                    ChildOf(worker),
                    TeamFact {
                        from: worker,
                        relation: TeamFact::DECLARED_INPUT.into(),
                        to: source,
                        source: format!("task · program {}", inputs.run),
                        evidence: Evidence::Declared,
                    },
                ));
            }
        }
    }
}

fn forget(
    removed: On<Remove<Published>>,
    facts: Query<(Entity, &TeamFact), With<Declaration>>,
    mut commands: Commands,
) {
    for (entity, fact) in &facts {
        if fact.to == removed.entity {
            commands.entity(entity).try_despawn();
        }
    }
}

pub(super) fn add(app: &mut App) {
    app.add_observer(declare)
        .add_observer(publish)
        .add_observer(forget)
        .add_observer(track)
        .add_observer(delivery)
        .add_observer(follow_successor::<Tracked>)
        .add_observer(worker_removed);
}

/// On the original tool call. Review can hold spawn settlement until
/// after the report arrives. Neither event alone completes the call.
#[derive(Component)]
pub(super) struct Join {
    pub(super) request: Request,
    pub(super) spawned: bool,
    pub(super) result: Option<Outcome>,
}

/// Bind delivery to its original audience before plugins edit the text.
#[derive(Component)]
pub(super) struct Tracked {
    call: Entity,
    to: Entity,
    author: Author,
    kind: Kind,
}

enum Kind {
    Brief { parent: Entity, worker: AgentId },
    Report { success: bool },
}

fn track(
    added: On<Add<Incoming>>,
    messages: Query<(&Incoming, &ForAgent, Has<Report>)>,
    briefs: Query<(&Brief, &SpawnedBy, &AgentId)>,
    joins: Query<(Entity, &ForAgent, &Awaits, &Join), Without<Outcome>>,
    agents: Query<(&AgentId, &Conversation, Has<StoppedEarly>)>,
    ledgers: Query<&Awaiting>,
    mut commands: Commands,
) {
    let Ok((message, &ForAgent(to), report)) = messages.get(added.entity) else {
        return;
    };
    let author = &message.author;
    let (Some(from), Some(_)) = (&author.from, &author.request) else {
        return;
    };
    let mut bind = |call, kind| {
        commands.entity(added.entity).insert(Tracked {
            call,
            to,
            author: author.clone(),
            kind,
        });
    };
    if !report {
        if let Ok((Brief(brief, Some(call)), parent, worker)) = briefs.get(to)
            && brief.message.author == *author
        {
            bind(
                *call,
                Kind::Brief {
                    parent: parent.parent(),
                    worker: worker.clone(),
                },
            );
        }
        return;
    }
    // A later correction can answer the joined request too.
    let Ok(ledger) = ledgers.get(to) else { return };
    let Some(prefix) = ledger.through(author).and_then(|range| ledger.0.get(range)) else {
        return;
    };
    for (call, parent, worker, join) in &joins {
        if parent.0 == to
            && join.request.to.0 == *from
            && let Ok((id, log, stopped)) = agents.get(worker.0)
            && *id == join.request.to
            && prefix.contains(&join.request)
        {
            let success = !stopped && final_answer(log).is_some();
            bind(call, Kind::Report { success });
            break;
        }
    }
}

fn delivery(
    event: On<Add<(Started, Outcome)>>,
    messages: Query<(
        &Tracked,
        &Incoming,
        &ForAgent,
        Has<Started>,
        Has<Report>,
        Has<Outcome>,
    )>,
    mut calls: Query<(&mut Join, &mut Decision, Has<Inputs>), Without<Outcome>>,
    idle: Query<(), (With<Agent>, Without<ActiveTurn>)>,
    mut commands: Commands,
) {
    let Ok((mail, message, to, started, report, done)) = messages.get(event.entity) else {
        return;
    };
    if started && done {
        return;
    }
    let unavailable = mail.unavailable(message, to.0, report, started);
    if matches!(mail.kind, Kind::Brief { .. }) {
        if !unavailable {
            return;
        }
        if idle.contains(mail.to) {
            commands.entity(mail.to).insert((
                StoppedEarly,
                Lifecycle::Finished("Stopped: the initial task message was unavailable.".into()),
            ));
        }
    }
    let Ok((mut join, mut decision, public)) = calls.get_mut(mail.call) else {
        return;
    };
    if join.result.is_some() || decision.is_decided() {
        return;
    }
    let result = if unavailable {
        refused("The worker's report was unavailable.".into())
    } else if matches!(mail.kind, Kind::Report { success: true }) {
        if public {
            answered(
                serde_json::json!({"handle":join.request.id.0,"text":text(message)}).to_string(),
            )
        } else {
            answered(text(message))
        }
    } else {
        refused(text(message))
    };
    if join.spawned {
        decision.decide(Decider::plugin(ORIGIN), result);
    } else {
        join.result = Some(result);
    }
}

fn worker_removed(
    removed: On<Remove<Awaits>>,
    mut calls: Query<(&mut Decision, &Awaits, &Join, &ForAgent), Without<Outcome>>,
    agents: Query<(), With<Agent>>,
    mut open: Query<&mut Awaiting>,
) {
    if let Ok((mut decision, worker, join, of)) = calls.get_mut(removed.entity)
        && !agents.contains(worker.0)
    {
        // Removing the guest call alone leaves the parent responsible.
        if let Ok(mut ledger) = open.get_mut(of.0) {
            ledger.0.retain(|request| request.to != join.request.to);
        }
        decision.decide(
            Decider::plugin(ORIGIN),
            refused("The joined worker is gone.".into()),
        );
    }
}

fn text(message: &Incoming) -> String {
    message
        .parts
        .iter()
        .filter_map(|p| match p {
            MessagePart::Text(s) => Some(s.as_str()),
            MessagePart::Attachment(_) => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

impl Tracked {
    pub(super) fn brief_for(&self, worker: Entity, asker: Entity) -> bool {
        self.to == worker && matches!(self.kind, Kind::Brief { parent, .. } if parent == asker)
    }

    fn unavailable(&self, message: &Incoming, to: Entity, report: bool, started: bool) -> bool {
        !started
            || self.to != to
            || self.author != message.author
            || match self.kind {
                Kind::Brief { .. } => report || message.mode == DeliveryMode::Inform,
                Kind::Report { .. } => !report,
            }
    }

    /// A lost brief, like an intercepted report, settles the original
    /// parent’s debt without waking it. Its author points the other way.
    pub(super) fn lost(
        &self,
        message: &Incoming,
        to: Entity,
        report: bool,
        started: bool,
    ) -> Option<(Entity, Author)> {
        if !self.unavailable(message, to, report, started) {
            return None;
        }
        Some(match &self.kind {
            Kind::Brief { parent, worker } => (
                *parent,
                Author::agent(worker.clone(), self.author.request.clone()),
            ),
            Kind::Report { .. } => (self.to, self.author.clone()),
        })
    }
}
