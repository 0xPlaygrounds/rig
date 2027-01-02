//! A bounded sample of one agent's work for a reader in sight.
use super::*;
use rig_harness::rig_core::tool::{ExitStatus, FilesRead};
use serde_json::{Value, json};

pub(super) fn tail(text: &str, bytes: usize) -> String {
    let start = text.ceil_char_boundary(text.len().saturating_sub(bytes));
    if start == 0 {
        return text.to_owned();
    }
    format!(
        "[earlier output cut]\n{}",
        text.get(start..).unwrap_or_default()
    )
}

fn finished(log: &Conversation) -> Vec<Value> {
    let mut rows = Vec::new();
    for (reply, next) in log.entries().zip(log.entries().skip(1)).rev() {
        let facts = crate::rows::published(reply.id, reply.message, next.facts);
        for (index, facts) in facts.into_iter().enumerate() {
            let Some(facts) = facts else { continue };
            let exit = facts.get::<ExitStatus>().ok().flatten();
            let lines = facts
                .get::<FilesRead>()
                .ok()
                .flatten()
                .and_then(|files| files.0.first()?.lines);
            if exit.is_some() || lines.is_some() {
                rows.push(json!({"id":format!("{}/{index}",reply.id),"exit":exit,"lines":lines}));
                if rows.len() == 32 {
                    return rows;
                }
            }
        }
    }
    rows
}

pub(super) fn read(world: &mut World, agent: Entity) -> Value {
    let mut calls = Vec::new();
    let mut left = 8192;
    let mut omitted = 0;
    for (of, place, started, progress, output, holds) in world
        .query_filtered::<(
            &ForAgent,
            &InReply,
            Option<&Started>,
            Option<&ToolProgress>,
            Option<&CallOutput>,
            Option<&Holds>,
        ), (
            With<ToolRequest>,
            Without<Outcome>,
            Without<Detached>,
            Without<SupersededBy>,
        )>()
        .iter(world)
    {
        if of.0 != agent {
            continue;
        }
        if calls.len() == 32 {
            omitted += 1;
            continue;
        }
        let at = place.at();
        let reasons = holds
            .into_iter()
            .flat_map(|holds| holds.iter())
            .take(4)
            .map(|hold| tail(world.get::<Name>(hold).map_or("held", Name::as_str), 96))
            .collect::<Vec<_>>();
        let output = output.map(CallOutput::text).unwrap_or_default();
        let kept = left.min(output.len());
        left -= kept;
        calls.push(json!({"id":format!("{}/{}",at.reply,at.index),
            "elapsed":started.map(|s|s.at.elapsed().unwrap_or_default().as_secs()),
            "progress":progress.map(|p|tail(&p.0,256)), "holds":reasons,
            "output":tail(&output,kept)}));
    }
    let finished = world.get::<Conversation>(agent).map(finished);
    json!({"calls":calls,"omitted":omitted,"finished":finished,"background":background::read(world,agent)})
}
