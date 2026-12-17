//! Last settled turn request at the handler boundary, not a provider cache oracle.
use rig_harness::{prelude::*, rig_core::effect::Answered};
use serde_json::{Value, json};
use std::hash::{DefaultHasher, Hash, Hasher};

#[derive(Default, Component)]
pub(super) struct Meter {
    prefix: Vec<u64>,
    setup: Option<u64>,
    pub(super) report: Value,
}

fn tag(v: &impl serde::Serialize) -> Option<u64> {
    let mut h = DefaultHasher::new();
    serde_json::to_vec(v).ok()?.hash(&mut h);
    Some(h.finish())
}

pub(super) fn measure(
    calls: Query<
        (&ForAgent, &ModelRequest, &SentTo, &Started, &Outcome),
        (Added<Settled>, With<TurnCall>),
    >,
    mut agents: Query<&mut Meter>,
) {
    for (agent, model, sent, start, outcome) in &calls {
        let Ok(mut meter) = agents.get_mut(agent.0) else {
            continue;
        };
        let req = &model.request;
        let usage = match &outcome.0 {
            Ok(Answered::Completion(response)) => Some(response.usage),
            _ => None,
        };
        let route = sent.0.spec.reference();
        let setup = tag(&(&route, &req.model, &req.documents, &req.tools));
        let prefix = req.chat_history.iter().map(tag).collect::<Option<Vec<_>>>();
        let shared = prefix
            .as_ref()
            .filter(|_| setup.is_some() && meter.setup == setup)
            .map(|p| {
                p.iter()
                    .zip(&meter.prefix)
                    .take_while(|(a, b)| a == b)
                    .count()
            });
        meter.report = json!({
            "route": route,
            "input_limit": sent.0.spec.input_limit(),
            "shared_leading_messages": shared,
            "usage": usage,
            "elapsed_ms": start.at.elapsed().ok().map(|v|v.as_millis()),
            "messages": req.chat_history.len(),
            "messages_estimate": rig_harness::rig_memory::estimate_tokens(&req.chat_history)
        });
        meter.setup = setup;
        meter.prefix = prefix.unwrap_or_default();
    }
}
