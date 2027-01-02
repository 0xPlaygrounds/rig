//! A subtask whose model ran out of quota can finish its turn on an explicitly
//! approved bridge model. The next turn starts on the agent's own model again.

use std::collections::{HashMap, HashSet};

use rig_core::error::{ErrorKind, ErrorReport, FailureClass};
use rig_harness::prelude::*;
use serde::{Deserialize, Deserializer, de};

use super::Subtask;

#[cfg(test)]
mod tests;

/// `[subagent_fallback]` maps each primary to its entire ordered list. A
/// fallback's own list is never followed, even if it too runs out of quota.
#[derive(rig_harness::rig_core::schemars::JsonSchema, Resource, Default)]
#[schemars(crate = "rig_harness::rig_core::schemars")]
struct Routes(HashMap<String, Vec<String>>);

impl<'de> Deserialize<'de> for Routes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let routes = HashMap::<String, Vec<String>>::deserialize(deserializer)?;
        for (primary, alternatives) in &routes {
            let mut seen = HashSet::new();
            for model in std::iter::once(primary).chain(alternatives) {
                let bridge = matches!(
                    model.split_once('/'),
                    Some(("claude-code" | "grok-build" | "antigravity" | "codex" | "muse" | "copilot-cli", id))
                        if !id.trim().is_empty()
                );
                if !bridge {
                    return Err(de::Error::custom(format!(
                        "expected a bridge vendor/model, got {model:?}"
                    )));
                }
                if !seen.insert(model) {
                    return Err(de::Error::custom(format!(
                        "duplicate model {model:?} in the route for {primary:?}"
                    )));
                }
            }
        }
        Ok(Self(routes))
    }
}

/// On the turn, not its agent: the connection for every remaining call and
/// where to resume the original list if this model also runs out.
#[derive(Component)]
struct Route {
    primary: String,
    connection: Connection,
    next: usize,
}

pub(super) fn add(app: &mut App) {
    app.add_setting::<Routes>("subagent_fallback");
    if !app.world().resource::<Routes>().0.is_empty() {
        app.add_systems(
            AgentPass,
            (
                route
                    .in_set(Stage::Prepare)
                    .after(PrepareSystems::Compose)
                    .before(PrepareSystems::Edit),
                fall_back.in_set(ReviewSystems::Act),
            ),
        );
    }
}

fn route(
    mut calls: Query<
        (&mut ModelRequest, &CallOf, &ForAgent),
        (Added<Admitted>, ModelCalls, With<TurnCall>),
    >,
    routes: Query<&Route>,
    choices: Query<&ModelChoice>,
) {
    for (mut call, &CallOf(turn), of) in &mut calls {
        let Ok(route) = routes.get(turn) else {
            continue;
        };
        if !choices
            .get(of.0)
            .is_ok_and(|choice| choice.0 == route.primary)
        {
            continue;
        }
        // Fit supplies the new model's cache default and drops unsupported options.
        call.request_mut().options.cache = None;
        call.connection = Some(route.connection.clone());
    }
}

fn exhausted(report: &ErrorReport) -> bool {
    matches!(
        report.kind,
        ErrorKind::Provider | ErrorKind::ProviderResponse
    ) && !matches!(report.http_status, Some(401 | 403))
        && matches!(
            report.code.as_deref(),
            Some("quota_exceeded" | "insufficient_quota" | "billing_hard_limit_reached")
        )
        && report.failure_class() == FailureClass::Final
        && report
            .provider_response
            .as_ref()
            .is_none_or(|reply| reply.failure_class() == FailureClass::Final)
}

/// Require the exact catalog entry and a registered provider. Without a
/// provider the connector could use an API key from the environment.
fn connect(models: &Models, reference: &str) -> Option<Connection> {
    let spec = models.0.catalog().resolve(reference).ok()?.spec;
    if !spec.tools || spec.reference() != reference || !models.0.is_provided(spec.provider) {
        return None;
    }
    models.connect(reference).ok()
}

fn fall_back(
    failed: Query<
        (
            Entity,
            &RetryVerdict,
            &Outcome,
            &SentTo,
            &Effect,
            &CallOf,
            &ForAgent,
        ),
        (
            ReadyToSettle,
            ModelCalls,
            With<TurnCall>,
            Without<SupersededBy>,
        ),
    >,
    tasks: Query<(&AgentId, &SpawnedBy, &ModelChoice), With<Subtask>>,
    turns: Query<Option<&Route>, (With<TurnOf>, Without<TurnOutcome>)>,
    routes: Res<Routes>,
    models: Res<Models>,
    mut commands: Commands,
    mut notices: MessageWriter<Notice>,
) {
    for (call, verdict, outcome, sent, effect, &CallOf(turn), &ForAgent(agent)) in &failed {
        let Err(report) = &outcome.0 else {
            continue;
        };
        if !matches!(verdict.0, Verdict::Final) || !exhausted(report) {
            continue;
        }
        let (Ok((id, parent, choice)), Ok(route)) = (tasks.get(agent), turns.get(turn)) else {
            continue;
        };
        let Some(chain) = routes.0.get(&choice.0) else {
            continue;
        };
        let failed = sent.0.spec.reference();
        let start = match route {
            Some(route)
                if route.primary == choice.0 && failed == route.connection.spec.reference() =>
            {
                route.next
            }
            None if failed == choice.0 => 0,
            _ => continue,
        };
        let Some((index, connection)) = chain
            .iter()
            .enumerate()
            .skip(start)
            .find_map(|(i, model)| connect(&models, model).map(|connection| (i, connection)))
        else {
            continue;
        };
        let text = format!(
            "Subagent {}: {failed} ran out of quota. Continuing this turn on {}.",
            id.short(),
            connection.spec.reference()
        );
        notices.write(Notice::info(agent, &text));
        notices.write(Notice::warn(parent.parent(), text));
        commands.entity(turn).insert(Route {
            primary: choice.0.clone(),
            connection,
            next: index + 1,
        });
        // Rebuild from the agent's current conversation, including results of
        // tools already run, before adapting the request to the new provider.
        commands
            .spawn((
                TurnCall,
                CallOf(turn),
                ForAgent(agent),
                Effect::with_parent_id(effect.parent),
            ))
            .add_related::<SupersededBy>(&[call]);
    }
}
