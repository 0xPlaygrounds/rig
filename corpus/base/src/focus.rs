//! Selects complete tool exchanges to omit from an agent's turn requests.
//! A Cargo program reads a versioned snapshot and proposes a selection through
//! `focus_memory`. The selection takes effect on a successful model reply.
//! Compaction still reads canonical history and can remove the original records.
//!
//! ```no_run
//! use corpus_base::focus::FocusPlugin;
//! use rig_harness::prelude::*;
//! App::new().add_plugins(FocusPlugin);
//! ```
use rig_harness::{
    prelude::*,
    rig_core::{
        conversation::{Conversation as History, pairing},
        message::Message as Msg,
    },
    rig_ecs::tools::CallerOnly,
    rig_memory::estimate_tokens,
};
use serde_json::{Value, json};
use std::ops::Range;

const SERVICE: &str = "focus_memory";

mod meter;
#[cfg(test)]
mod tests;

/// Registers the caller-only service and saves the active selection per agent.
/// Requires an unused `focus_memory` tool name.
#[derive(Default)]
pub struct FocusPlugin;

#[derive(Default, Clone, Component, Reflect)]
#[reflect(Component, Saved)]
struct Focus {
    hidden: Vec<u64>,
    epoch: u64,
}

#[derive(Component)]
struct Pending {
    turn: Entity,
    owner: MessageId,
    lineage: rig_harness::rig_core::conversation::Lineage,
    base: Vec<MessageId>,
    hidden: Vec<u64>,
    epoch: u64,
}

#[derive(Component)]
struct Trial {
    tip: Option<MessageId>,
    epoch: u64,
    hidden: Vec<u64>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Action {
    op: String,
    base: Option<String>,
    hide: Option<Vec<u64>>,
}

struct Group {
    key: u64,
    range: Range<usize>,
    tokens: u64,
}

fn groups(c: &History) -> Vec<Group> {
    let mut groups = Vec::new();
    // Rig commits all local results of a reply in one entry. Skip split, mixed and annotated exchanges.
    for (i, pair) in c.messages().windows(2).enumerate() {
        let [a, b] = pair else { continue };
        let (Msg::Assistant(reply), Msg::User { content }) = (a.as_ref(), b.as_ref()) else {
            continue;
        };
        if content.is_empty()
            || !content
                .iter()
                .all(|b| matches!(b, UserContent::ToolResult(_)))
            || reply.tool_calls().count() != content.len()
            || !reply
                .content
                .iter()
                .all(|b| matches!(b, AssistantContent::ToolCall(_)))
            || pairing::validate(pair).is_err()
        {
            continue;
        }
        if let Some(id) = c.id(i) {
            groups.push(Group {
                key: id.get(),
                range: i..i + 2,
                tokens: estimate_tokens(pair),
            })
        }
    }
    groups
}

fn apply(h: &mut History, hidden: &[u64], settled: bool) -> bool {
    if hidden.is_empty() {
        return true;
    }
    let cuts: Vec<_> = groups(h)
        .into_iter()
        .filter(|g| hidden.contains(&g.key))
        .collect();
    if cuts.len() != hidden.len() {
        return false;
    }
    // A service call is inside an unfinished exchange. Validate the full sequence only on admission.
    if settled {
        let mut projected = h.messages().to_vec();
        for g in cuts.iter().rev() {
            projected.drain(g.range.clone());
        }
        if pairing::validate(&projected).is_err() {
            return false;
        }
    }
    for g in cuts.into_iter().rev() {
        h.splice(g.range, [], Author::plugin(SERVICE));
    }
    true
}

fn service(
    called: On<ToolCalled<Action>>,
    mut commands: Commands,
    agents: Query<(
        &Conversation,
        &Focus,
        &ActiveTurn,
        &meter::Meter,
        Has<ContextStale>,
        Option<&Connection>,
        Option<&Pending>,
    )>,
    parents: Query<(&Effect, &ForAgent, &InReply, &ToolRequest, &CallOf), Without<Settled>>,
) {
    let answer = (|| -> Result<Value, &'static str> {
        let agent = called.agent;
        let (c, focus, turn, meter, stale, connection, prior) =
            agents.get(agent).map_err(|_| "no active turn")?;
        let (_, _, at, _, _) = parents
            .iter()
            .find(|(e, a, _, tool, parent_turn)| {
                Some(e.id()) == called.parent
                    && a.0 == agent
                    && parent_turn.0 == turn.turn()
                    && tool.call.function.name.as_str() == "cargo"
            })
            .ok_or("requires an active Cargo parent")?;
        let owner = at.at().reply;
        let base = json!([
            called.agent_id.0,
            c.lineage(),
            c.revision(),
            focus.epoch,
            owner
        ])
        .to_string();
        let mut projected = c.request_view();
        let valid = apply(&mut projected, &focus.hidden, false);
        let args = &called.args;
        if args.op == "read" {
            let spec = connection.map(|v| &v.spec);
            let active: Vec<_> = groups(c)
                .into_iter()
                .map(|g| {
                    json!({
                        "id": g.key, "estimate": g.tokens, "hidden": focus.hidden.contains(&g.key)
                    })
                })
                .collect();
            // A later Cargo call has its own owner and revision. Only the selection version travels.
            let version = json!([called.agent_id.0, c.lineage(), focus.epoch]).to_string();
            return Ok(json!({
                "base": base, "selection_version": version, "branch": called.agent_id.0,
                "groups": active, "available": valid, "hidden": focus.hidden,
                "model": spec.map(|s| s.reference()), "limit": spec.and_then(|s| s.context_window),
                "history_estimate": estimate_tokens(c.messages()),
                "visible_estimate": estimate_tokens(projected.messages()),
                "stale": stale, "last_request": meter.report,
                "pending": prior.is_some_and(|p| p.turn == turn.turn())
            }));
        }
        if args.base.as_deref() != Some(base.as_str()) {
            return Err("stale snapshot");
        }
        let hidden = args.hide.clone().ok_or("missing selection")?;
        let mut preview = c.request_view();
        if !apply(&mut preview, &hidden, false) {
            return Err("not a unique complete group");
        }
        if args.op == "preview" {
            return Ok(json!({"preview":hidden,"estimate":estimate_tokens(preview.messages())}));
        }
        if !valid && args.op == "set" {
            return Err("hidden group no longer available; use reset, not restore");
        }
        if args.op != "set" && !(args.op == "reset" && hidden.is_empty()) {
            return Err("unknown action");
        }
        if prior.is_some_and(|p| p.turn == turn.turn()) {
            return Err("proposal already pending");
        }
        commands.entity(agent).insert(Pending {
            turn: turn.turn(),
            lineage: c.lineage(),
            base: c.entries().map(|e| e.id).collect(),
            owner,
            hidden: hidden.clone(),
            epoch: focus.epoch,
        });
        Ok(json!({"proposed":hidden}))
    })();
    let outcome = match answer {
        Ok(value) => ToolResult::success(value.to_string().into()),
        Err(why) => ToolResult::failed(ToolExecutionError::refused(why)),
    };
    commands.entity(called.call).insert(Outcome::from(outcome));
}

fn prepare(
    mut calls: Query<
        (Entity, &ForAgent, &CallOf, &mut ModelRequest),
        (Added<Admitted>, With<TurnCall>),
    >,
    agents: Query<(&Focus, &Conversation, Option<&Pending>)>,
    mut commands: Commands,
) {
    for (call, agent, turn, mut req) in &mut calls {
        let Ok((focus, canonical, pending)) = agents.get(agent.0) else {
            continue;
        };
        let Some(h) = req.history.as_mut() else {
            continue;
        };
        let had_pending = pending.is_some();

        let pending = pending.filter(|p| {
            p.turn == turn.0 && p.lineage == canonical.lineage() && p.epoch == focus.epoch
            && canonical.entries().map(|e| e.id).take(p.base.len()).eq(p.base.iter().copied())
            && canonical.index_of(p.owner).and_then(|i|canonical.messages().get(i+1))
                .is_some_and(|m|matches!(&**m, Msg::User {content} if !content.is_empty() && content.iter().all(|b| matches!(b, UserContent::ToolResult(t) if !t.is_error))))
        });
        let selection = pending.map_or(&focus.hidden, |p| &p.hidden);

        let projected = apply(h, selection, true);
        if projected && pending.is_some() {
            commands.entity(call).insert(Trial {
                epoch: focus.epoch,
                tip: canonical.entries().next_back().map(|e| e.id),
                hidden: selection.clone(),
            });
        }
        if had_pending && (pending.is_none() || !projected) {
            commands.entity(agent.0).remove::<Pending>();
        }
        if !projected {
            commands.write_message(Notice::warn(
                Some(agent.0),
                "Focus unavailable: source changed; using canonical history",
            ));
        }
        // A changed view can retain the previous last message ID without its measured prefix.
        if !focus.hidden.is_empty() || pending.is_some() {
            commands.entity(agent.0).insert(ContextStale::default());
        }
    }
}

fn commit(
    calls: Query<(&ForAgent, &Trial, &Outcome), (Added<Settled>, Without<SupersededBy>)>,
    mut agents: Query<(&mut Focus, &Conversation)>,
    mut commands: Commands,
) {
    for (agent, trial, out) in &calls {
        let Ok((mut f, c)) = agents.get_mut(agent.0) else {
            continue;
        };
        // A queued follow-up can already be after the committed assistant message.
        let accepted = out.0.is_ok()
            && f.epoch == trial.epoch
            && trial
                .tip
                .and_then(|id| c.index_of(id))
                .and_then(|i| c.messages().get(i + 1))
                .is_some_and(|m| matches!(&**m, Msg::Assistant(_)));
        if accepted {
            f.epoch += 1;
            f.hidden.clone_from(&trial.hidden);
        }
        commands.entity(agent.0).remove::<Pending>();
    }
}

fn forked(event: On<AgentForked>, histories: Query<&Conversation>, mut commands: Commands) {
    commands.entity(event.fork).insert(ContextStale::default());
    // Checkpoint forks also report `through: None`. A shorter copy can reuse IDs from the skipped tail.
    let whole = match (histories.get(event.from), histories.get(event.fork)) {
        (Ok(parent), Ok(child)) => {
            parent.entries().len() == child.entries().len()
                && parent
                    .entries()
                    .zip(child.entries())
                    .all(|(a, b)| a.id == b.id && a.made == b.made && a.message == b.message)
        }
        _ => false,
    };
    if event.through.is_some() || !whole {
        commands.entity(event.fork).insert(Focus::default());
    }
}

impl Plugin for FocusPlugin {
    fn build(&self, app: &mut App) {
        app.register_required_components::<Agent, Focus>();
        app.register_required_components::<Agent, meter::Meter>();
        {
            let w = app.world_mut();
            assert!(
                !w.query::<&ToolDef>()
                    .iter(w)
                    .any(|d| d.0.name.as_str() == SERVICE),
                "focus_memory already registered"
            );
        }
        app.add_open_tool(
            SERVICE,
            "Inspect or change working memory.",
            ToolOptions::default(),
            service,
        );
        let world = app.world_mut();
        let tool = world
            .query::<(Entity, &ToolDef)>()
            .iter(world)
            .find(|(_, d)| d.0.name.as_str() == SERVICE)
            .map(|(e, _)| e);
        assert!(tool.is_some(), "focus_memory not registered");
        if let Some(e) = tool {
            world.entity_mut(e).insert(CallerOnly);
        }

        app.add_systems(AgentPass, prepare.in_set(PrepareSystems::Edit))
            .add_systems(BetweenStages, (commit, meter::measure))
            .add_observer(forked);
    }
}
