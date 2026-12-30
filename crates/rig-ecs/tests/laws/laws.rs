//! The laws. Each says what holds after every run whatever plugins did, and
//! where the kernel promises it; none is read off what the code does. A law
//! judges a [`Timeline`] alone, so a broken one can be written by hand:
//! [`planted`] has some, for laws no fault planted in the kernel proved yet.

use std::collections::{BTreeMap, BTreeSet};

use rig_core::completion::Message;
use rig_core::conversation::{StopCause, TurnEnd};
use rig_core::message::{StopReason, ToolCall, ToolResult};

use crate::timeline::{Closed, End, Fact, Id, Kind, Slot, Timeline, TurnKey, text, words};

mod planted;
mod wire;

pub(crate) struct Law {
    pub(crate) name: &'static str,
    /// The doc that promises it.
    pub(crate) promised: &'static str,
    /// How often it had something to say in a run and held, or what broke it.
    pub(crate) judge: fn(&Timeline) -> Result<usize, String>,
}

const fn law(
    name: &'static str,
    promised: &'static str,
    judge: fn(&Timeline) -> Result<usize, String>,
) -> Law {
    Law {
        name,
        promised,
        judge,
    }
}

pub(crate) const LAWS: &[Law] = &[
    law(
        "every call has one result, in call order",
        "turn.rs, module: \"their results go back in call order\"; pairing.rs, validate",
        one_result_per_call,
    ),
    law(
        "a held effect waits, and nothing starts against a stop, a successor or a closed stage",
        "stage.rs, HoldOf: \"not started, or not settled\"; module, on failed stages",
        held_effects_wait,
    ),
    law(
        "an effect runs once, and not once it settled",
        "stage.rs, SupersededBy: \"its task is cancelled if it runs\"",
        effects_run_once,
    ),
    law(
        "an effect settles once and has one record",
        "stage.rs, EffectRecorded: \"every effect that settled or was cancelled\"",
        one_record_per_effect,
    ),
    law(
        "conflicting calls of a reply never overlap",
        "stage.rs, Waiting: \"waits for an earlier call of that reply\"",
        conflicting_calls_wait,
    ),
    law(
        "a turn ends once, for the first cause that stopped it",
        "agent.rs, TurnOutcome: \"see each turn's last outcome once\"; StopTurn",
        turns_end_once,
    ),
    law(
        "each agent a stop reaches is told once",
        "agent.rs, StopReached: \"On each agent a StopTurn reached, once\"",
        stops_are_told_once,
    ),
    law(
        "no message is lost or doubled",
        "inbox.rs, module: \"hands what the user\", \"keeps\" the rest",
        messages_are_kept,
    ),
    law(
        "a restart lets no message past a gate",
        "restore.rs, Restored: \"is new work to Gate\"",
        restarts_ask_again,
    ),
    law(
        "messages go in the order they were sent",
        "inbox.rs, module: \"the kernel accepts what is left, in the order it was sent\"",
        messages_keep_their_order,
    ),
    law(
        "a reply that settled is in the conversation once",
        "turn.rs, TurnCall: \"its reply goes into the agent's conversation\"",
        replies_are_kept,
    ),
    law(
        "the views are told a reply's text once",
        "turn.rs, StreamDelta: \"written in order\", \"never written again\"",
        text_is_told_once,
    ),
    law(
        "a receipt is answered once",
        "turn.rs, Detached: \"Once it settles its result is delivered to its agent as a message\"",
        receipts_are_answered,
    ),
    law(
        "a request is the agent's prompt, then its conversation, with its tools",
        "turn.rs, ModelRequest; agent.rs, ToolAccess and CacheKey",
        wire::requests_are_the_agents,
    ),
    law(
        "a call goes to the model chosen for it, and no other does",
        "turn.rs, ModelRequest::connection and Rebuilt",
        wire::calls_go_where_they_are_sent,
    ),
    law(
        "a request goes on from the last one",
        "agent.rs, Conversation: \"Requests send it as it is\"",
        wire::requests_go_on,
    ),
    law(
        "what is written to an agent reaches its model as it was left",
        "inbox.rs, DeliveryMode; module: \"which plugins edit in Prepare\"",
        wire::messages_reach_the_model,
    ),
    law(
        "a result reaches the model as the last reviewer left it",
        "stage.rs, Outcome: \"A reviewer edits it in place\"; SupersededBy",
        wire::results_reach_the_model,
    ),
    law(
        "the first decision wins, and what was decided does not run",
        "stage.rs, Decision: \"the first decision wins\"",
        wire::first_decision_wins,
    ),
    law(
        "a tool runs only as the model asked for it",
        "tools.rs, ToolRequest: \"the kernel refuses a call ... no record decided\"",
        wire::tools_run_as_asked,
    ),
    law(
        "a failed call is sent again after its wait, and only if that can help",
        "retry.rs, module: \"honouring the wait the provider asked for\"",
        wire::failures_are_retried,
    ),
    law(
        "a call that changes things runs once in a session",
        "restore.rs, Interrupted: \"may have changed something\"",
        changes_happen_once,
    ),
    law(
        "what a crash cut short does not run unless a plugin carries it on",
        "restore.rs, module: \"nothing of it runs\", \"An exit stops every running turn\"",
        restarts_run_nothing,
    ),
    law(
        "the app comes to rest, and owes no answer",
        "stage.rs, module: \"runs it again until nothing moved\"; awaits_model",
        comes_to_rest,
    ),
];

/// The calls of each reply in `messages` that owes results, and the results
/// that follow it. A reply that failed or was cut off owes none.
fn debts<'a>(messages: &[&'a Message]) -> Vec<(Vec<&'a ToolCall>, Vec<&'a ToolResult>)> {
    let replies = messages.iter().enumerate().filter_map(|(at, message)| {
        let Message::Assistant(reply) = *message else {
            return None;
        };
        let after = messages.iter().skip(at + 1).copied();
        let results = after
            .take_while(|message| !matches!(message, Message::Assistant(_)))
            .flat_map(Message::results);
        let failed = reply.stop.as_ref().is_some_and(StopReason::is_failure);
        (!failed).then(|| (reply.tool_calls().collect(), results.collect()))
    });
    replies.collect()
}

fn one_result_per_call(run: &Timeline) -> Result<usize, String> {
    let mut calls = 0;
    for (agent, log) in &run.agents {
        log.validate().map_err(|why| format!("{agent}: {why}"))?;
        let messages: Vec<_> = log.messages().iter().map(|message| &**message).collect();
        for (asked, given) in debts(&messages) {
            let asked: Vec<_> = asked.iter().map(|call| &call.id).collect();
            let given: Vec<_> = given.iter().map(|result| &result.call).collect();
            if asked != given {
                return Err(format!("{agent}: asked {asked:?}, answered {given:?}"));
            }
            calls += asked.len();
        }
    }
    Ok(calls)
}

/// What the kernel answers a call with that its reply left behind.
const RECEIPT: &str = "Not finished yet.";

fn said(result: &ToolResult) -> String {
    result.content.iter().map(|part| part.to_text("")).collect()
}

fn held_effects_wait(run: &Timeline) -> Result<usize, String> {
    let mut holds = 0;
    // The stages a failing plugin closed for the rest of the pass.
    let mut closed = Vec::new();
    for fact in &run.facts {
        match fact {
            // An exit settles what is left, as a stop does.
            Fact::Pass | Fact::Opened { .. } | Fact::Leaving => closed.clear(),
            Fact::Broke(stage) => closed.push(*stage),
            // It settles what it reaches at once.
            Fact::StopAsked { .. } => closed.retain(|it| *it != Closed::Review),
            Fact::Started { id, .. }
                if closed.contains(&Closed::Gate) && !run.is(*id, Kind::Message) =>
            {
                return Err(format!("{id:?} started though Gate failed"));
            }
            Fact::Settled { id, cut: false, .. } if closed.contains(&Closed::Review) => {
                return Err(format!("{id:?} settled though Review failed"));
            }
            Fact::Started { id, against, .. } if !against.is_empty() => {
                return Err(format!("{id:?} started, and was {against:?}"));
            }
            Fact::Settled {
                id,
                held: true,
                superseded: false,
                ..
            } => return Err(format!("{id:?} settled while held")),
            Fact::Ended {
                turn, held: true, ..
            } => return Err(format!("{turn:?} ended while held")),
            Fact::Held { .. } => holds += 1,
            _ => {}
        }
    }
    Ok(holds)
}

fn effects_run_once(run: &Timeline) -> Result<usize, String> {
    let (mut started, mut ran, mut over) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for fact in &run.facts {
        match fact {
            Fact::Started { id, .. } if !started.insert(*id) => {
                return Err(format!("{id:?} started twice"));
            }
            Fact::Ran { id, .. } | Fact::Sent { id, .. } if over.contains(id) => {
                return Err(format!("{id:?} ran after it settled"));
            }
            Fact::Ran { id, .. } | Fact::Sent { id, .. } if !started.contains(id) => {
                return Err(format!("{id:?} ran without a start"));
            }
            Fact::Ran { id, .. } | Fact::Sent { id, .. } if !ran.insert(*id) => {
                return Err(format!("{id:?} ran twice"));
            }
            Fact::Settled { id, .. } | Fact::Despawned { id, .. } => {
                over.insert(*id);
            }
            _ => {}
        }
    }
    Ok(ran.len())
}

fn one_record_per_effect(run: &Timeline) -> Result<usize, String> {
    let (mut settled, mut recorded) = (BTreeSet::new(), BTreeSet::new());
    let mut owed = BTreeSet::new();
    // What is settled or gone is due by the end of its frame.
    for fact in &run.facts {
        match fact {
            Fact::Settled { id, .. } if !settled.insert(*id) => {
                return Err(format!("{id:?} settled twice"));
            }
            Fact::Recorded { id, .. } if !recorded.insert(*id) => {
                return Err(format!("{id:?} has two records"));
            }
            Fact::Settled {
                id, known: true, ..
            }
            | Fact::Despawned { id, known: true } => {
                owed.insert(*id);
            }
            Fact::Frame { epoch } => {
                let missing = |id: &&Id| id.0 == *epoch && !recorded.contains(id);
                if let Some(id) = owed.iter().find(missing) {
                    return Err(format!("{id:?} is over without a record"));
                }
                owed.clear();
            }
            _ => {}
        }
    }
    Ok(recorded.len())
}

fn conflicting_calls_wait(run: &Timeline) -> Result<usize, String> {
    // The calls of replies that are not over, and whether they started.
    let mut open: BTreeMap<Id, (&Slot, &str, bool)> = BTreeMap::new();
    let mut judged = 0;
    for fact in &run.facts {
        match fact {
            Fact::Settled { id, .. } | Fact::Despawned { id, .. } | Fact::Superseded { id, .. } => {
                open.remove(id);
            }
            Fact::Gone { .. } => open.clear(),
            Fact::Asked { id, slot } => {
                let name = run.spawned(*id).map_or("", |(_, name)| name);
                open.insert(*id, (slot, name, false));
            }
            Fact::Started { id, .. } => {
                let Some(&(slot, name, _)) = open.get(id) else {
                    continue;
                };
                for (other, &(at, beside, started)) in &open {
                    let same = other != id && at.0 == slot.0 && at.1.reply == slot.1.reply;
                    if !same || !(started || at.1.index < slot.1.index) {
                        continue;
                    }
                    // Two reads, and writes of two files, may run side by side.
                    let pair = (name, beside);
                    if !matches!(
                        pair,
                        ("look", "look") | ("edit", "paint") | ("paint", "edit")
                    ) {
                        return Err(format!("{name} {id:?} started beside {beside} {other:?}"));
                    }
                    judged += 1;
                }
                open.insert(*id, (slot, name, true));
            }
            _ => {}
        }
    }
    Ok(judged)
}

fn turns_end_once(run: &Timeline) -> Result<usize, String> {
    let mut turns: BTreeMap<&TurnKey, (usize, Vec<&End>)> = BTreeMap::new();
    let mut first: BTreeMap<&TurnKey, &str> = BTreeMap::new();
    let mut asked: BTreeSet<&str> = BTreeSet::new();
    let mut failing: BTreeMap<&TurnKey, &str> = BTreeMap::new();
    let mut crashed = 0;
    for (at, fact) in run.facts.iter().enumerate() {
        match fact {
            Fact::Began(turn) => turns.entry(turn).or_default().0 = at,
            Fact::Ended { turn, how, .. } => {
                turns.entry(turn).or_default().1.push(how);
                if let Some(why) = failing.get(turn)
                    && !matches!(how, End::Stopped(_))
                    && !matches!(how, End::Failed(said) if said == why)
                {
                    return Err(format!("{turn:?} was failed for {why}, and {how:?}"));
                }
            }
            Fact::Failing { turn, why } => {
                failing.insert(turn, why);
            }
            // A new call, once admitted, carries a turn on.
            Fact::Admitted {
                id,
                turn: Some(turn),
            } if run.is(*id, Kind::Model) => {
                failing.remove(turn);
            }
            Fact::Gone { exit: false } => crashed = at,
            Fact::StopAsked {
                cause,
                running,
                done,
                ..
            } => {
                asked.insert(cause);
                for turn in running.iter().filter(|_| !done) {
                    first.entry(turn).or_insert(cause);
                }
            }
            _ => {}
        }
    }
    for (turn, (began, ends)) in &turns {
        let TurnKey(agent, index) = turn;
        if run.retired(agent) {
            continue;
        }
        if ends.len() > 1 {
            return Err(format!("{turn:?} ended {} times: {ends:?}", ends.len()));
        }
        let Some(&end) = ends.first() else {
            // A crash cut it short.
            if crashed > *began {
                continue;
            }
            return Err(format!("{turn:?} never ended"));
        };
        if let Some(cause) = first.get(turn)
            && !matches!(end, End::Stopped(by) if by == cause)
        {
            return Err(format!("{turn:?} was stopped for {cause:?}, and {end:?}"));
        }
        if let End::Stopped(by) = end
            && !asked.contains(by.as_str())
            && *by != StopCause::Restarted.to_string()
            && by != "the run ended"
        {
            return Err(format!(
                "{turn:?} was stopped for {by:?}, which no one asked"
            ));
        }
        let log = run.agents.iter().find(|(name, _)| name == agent);
        let record = log.and_then(|(_, log)| {
            let mut records = log.turns().map(|(_, record)| record);
            records.find(|record| record.index == *index)
        });
        let Some(record) = record else {
            return Err(format!("{turn:?} has no record in its conversation"));
        };
        let kept = record.end.as_ref().map(|end| match end {
            TurnEnd::Answered { .. } => End::Answered,
            TurnEnd::Failed { why, .. } => End::Failed(why.clone()),
            TurnEnd::Stopped { by, .. } => {
                End::Stopped(by.as_ref().map_or_else(String::new, StopCause::to_string))
            }
        });
        if kept.as_ref() != Some(end) {
            return Err(format!("{turn:?} {end:?}, and its record says {kept:?}"));
        }
    }
    Ok(turns.len())
}

fn stops_are_told_once(run: &Timeline) -> Result<usize, String> {
    let mut told: BTreeMap<(&str, &str), (u32, u32)> = BTreeMap::new();
    for fact in &run.facts {
        match fact {
            Fact::StopAsked { cause, tells, .. } => {
                for agent in tells {
                    told.entry((agent, cause)).or_default().0 += 1;
                }
            }
            Fact::Reached { agent, cause } => told.entry((agent, cause)).or_default().1 += 1,
            _ => {}
        }
    }
    for ((agent, cause), (stops, told)) in &told {
        if stops != told {
            return Err(format!(
                "{agent} was reached by {stops} stops for {cause:?}, and told {told} times"
            ));
        }
    }
    Ok(told.len())
}

/// How often each word of this kind is in the conversations left.
fn kept(run: &Timeline, kind: char) -> BTreeMap<String, u32> {
    let mut kept = BTreeMap::new();
    let logs = run.agents.iter().flat_map(|(_, log)| log.messages());
    for word in logs.flat_map(|message| words(&text(message), kind)) {
        *kept.entry(word).or_default() += 1;
    }
    kept
}

/// The effects that carried the message `word`, after a restart anew.
fn carriers<'a>(run: &'a Timeline, word: &'a str) -> impl Iterator<Item = Id> + 'a {
    run.facts.iter().filter_map(move |fact| match fact {
        Fact::Spawned {
            id,
            kind: Kind::Message,
            text,
            ..
        } if text.contains(word) => Some(*id),
        _ => None,
    })
}

/// What a pass admitted whose Prepare failed, which is answered with an error;
/// not a message that had started before, as a restart brings one back.
fn refused(run: &Timeline) -> BTreeSet<Id> {
    let (mut admitted, mut refused) = (Vec::new(), BTreeSet::new());
    let mut started = BTreeSet::new();
    for fact in &run.facts {
        match fact {
            Fact::Pass => admitted.clear(),
            Fact::Started { id, .. } => {
                started.insert(*id);
            }
            Fact::Admitted { id, .. } if !started.contains(id) => admitted.push(*id),
            Fact::Broke(Closed::Prepare) => refused.extend(admitted.drain(..)),
            _ => {}
        }
    }
    refused
}

fn messages_are_kept(run: &Timeline) -> Result<usize, String> {
    // How often its agent has it, and gave it back.
    let times = |to: &str, word: &str| {
        let logs = run.agents.iter().filter(|(name, _)| name == to);
        let kept = logs.flat_map(|(_, log)| log.messages()).map(|it| text(it));
        let back = run.facts.iter().filter_map(|fact| match fact {
            Fact::Recalled { agent, text } if agent == to => Some(text.clone()),
            _ => None,
        });
        let all = kept.chain(back).flat_map(|text| words(&text, 'm'));
        all.filter(|it| it == word).count()
    };
    let refused = refused(run);
    let mut judged = 0;
    for (at, fact) in run.facts.iter().enumerate() {
        let Fact::Said { word, to, .. } = fact else {
            continue;
        };
        if run.retired(to) {
            continue;
        }
        let ids: Vec<Id> = carriers(run, word).collect();
        // Who took it over, or refused it, answers for it from then on.
        let taken = run
            .facts
            .iter()
            .any(|fact| matches!(fact, Fact::Decided { id, won: true, .. } if ids.contains(id)));
        let taken = taken || ids.iter().any(|id| refused.contains(id));
        // An agent has it once it started; before, a crash may lose it.
        let accepted = run
            .facts
            .iter()
            .any(|fact| matches!(fact, Fact::Started { id, .. } if ids.contains(id)));
        let crashes = run.facts.iter().skip(at);
        let crashed = crashes
            .filter(|fact| matches!(fact, Fact::Gone { exit: false }))
            .count();
        let times = times(to, word);
        let right = match (taken, !accepted && crashed > 0) {
            (true, _) => times == 0,
            (false, true) => times <= 1,
            (false, false) => times == 1,
        };
        if !right {
            return Err(format!(
                "{word} to {to} is {times} times in the conversations and what was given back \
                 (taken over: {taken}, accepted: {accepted})"
            ));
        }
        judged += 1;
    }
    Ok(judged)
}

fn restarts_ask_again(run: &Timeline) -> Result<usize, String> {
    let kept = kept(run, 'm');
    let mut judged = 0;
    for fact in &run.facts {
        let Fact::Said { word, .. } = fact else {
            continue;
        };
        let ids: Vec<Id> = carriers(run, word).collect();
        let (mut admitted, mut accepted) = (BTreeSet::new(), false);
        for fact in &run.facts {
            match fact {
                Fact::Admitted { id, .. } if ids.contains(id) => {
                    admitted.insert(*id);
                }
                // A restart started it, not a pass: its agent had it before,
                // or it goes back to who sent it.
                Fact::Started { id, .. } if ids.contains(id) && !admitted.contains(id) => {
                    if !accepted && kept.contains_key(word) {
                        return Err(format!("{word} came back as {id:?}, and no gate saw it"));
                    }
                    judged += 1;
                }
                Fact::Started { id, .. } if ids.contains(id) => accepted = true,
                _ => {}
            }
        }
    }
    Ok(judged)
}

fn messages_keep_their_order(run: &Timeline) -> Result<usize, String> {
    let mut judged = 0;
    for (agent, log) in &run.agents {
        let texts = log.messages().iter().flat_map(|it| words(&text(it), 'm'));
        let order: Vec<String> = texts.collect();
        let place = |word: &str| order.iter().position(|it| it == word);
        let mut before: Vec<(crate::case::Mode, &str, usize)> = Vec::new();
        for fact in &run.facts {
            let Fact::Said { word, to, mode, .. } = fact else {
                continue;
            };
            let Some(at) = place(word).filter(|_| to == agent) else {
                continue;
            };
            let last = before.iter_mut().find(|(of, ..)| of == mode);
            match last {
                Some((_, earlier, last)) if *last > at => {
                    return Err(format!("{agent}: {word} is before {earlier}: {order:?}"));
                }
                Some((_, earlier, last)) => {
                    (*earlier, *last) = (word, at);
                    judged += 1;
                }
                None => before.push((*mode, word, at)),
            }
        }
    }
    Ok(judged)
}

fn replies_are_kept(run: &Timeline) -> Result<usize, String> {
    let kept = kept(run, 'a');
    if let Some((word, times)) = kept.iter().find(|(_, times)| **times > 1) {
        return Err(format!("{word} is {times} times in the conversations"));
    }
    let mut judged = 0;
    for fact in &run.facts {
        let Fact::Settled {
            id,
            superseded: false,
            cut: false,
            says: Some(says),
            ..
        } = fact
        else {
            continue;
        };
        // A retired agent's conversation went with it.
        if !run.is(*id, Kind::Model) || run.retired(run.agent(*id)) {
            continue;
        }
        for word in words(says, 'a') {
            if !kept.contains_key(&word) {
                return Err(format!("{id:?} settled with {word}, which is nowhere"));
            }
            judged += 1;
        }
    }
    Ok(judged)
}

fn text_is_told_once(run: &Timeline) -> Result<usize, String> {
    let mut told: BTreeMap<Id, String> = BTreeMap::new();
    let mut plans: BTreeMap<Id, &str> = BTreeMap::new();
    let mut answers: BTreeMap<Id, &str> = BTreeMap::new();
    for fact in &run.facts {
        match fact {
            Fact::Told { id, text } => told.entry(*id).or_default().push_str(text),
            Fact::Sent { id, reply, .. } => {
                plans.insert(*id, &reply.streams);
            }
            Fact::Settled {
                id,
                says: Some(says),
                superseded: false,
                cut: false,
                ..
            } => {
                answers.insert(*id, says);
            }
            _ => {}
        }
    }
    for (id, told) in &told {
        // A part of it is enough only for a reply cut short or answered in
        // its place.
        let other = |fact: &Fact| matches!(fact, Fact::Decided { id: of, .. } | Fact::Edited { id: of, .. } if of == id);
        let part = !answers.contains_key(id) || run.has(other);
        let streamed = plans
            .get(id)
            .is_some_and(|plan| plan == told || part && plan.starts_with(told));
        let whole = answers.get(id).is_some_and(|answer| answer == told);
        if !streamed && !whole {
            return Err(format!(
                "{id:?} told {told:?}; it streamed {:?} and answered {:?}",
                plans.get(id),
                answers.get(id)
            ));
        }
    }
    for (id, answer) in &answers {
        if run.is(*id, Kind::Model) && !answer.is_empty() && !told.contains_key(id) {
            return Err(format!("{id:?} answered {answer:?}, and told nothing"));
        }
    }
    Ok(told.len())
}

fn receipts_are_answered(run: &Timeline) -> Result<usize, String> {
    let crashed = run.has(|fact| matches!(fact, Fact::Gone { exit: false }));
    let refused = refused(run);
    // The messages answered in the agent's place, by a plugin or by a failed
    // Prepare, that the app exited on before they settled.
    let left = run.facts.iter().enumerate().filter_map(|(at, fact)| {
        let message = match fact {
            Fact::Decided { id, won: true, .. } => *id,
            Fact::Admitted { id, .. } if refused.contains(id) => *id,
            _ => return None,
        };
        let mut later = run.facts.iter().skip(at);
        let end = later.find(|fact| match fact {
            Fact::Gone { .. } => true,
            Fact::Settled { id, .. } => *id == message,
            _ => false,
        });
        matches!(end, Some(Fact::Gone { exit: true })).then_some(message)
    });
    let left: BTreeSet<Id> = left.collect();
    let mut judged = 0;
    for (agent, log) in &run.agents {
        // A summary may have taken either of the two.
        if run.has(|fact| matches!(fact, Fact::Compacted(name) if name == agent)) {
            continue;
        }
        let results = log.messages().iter().flat_map(|message| message.results());
        let mut receipts: BTreeMap<String, u32> = BTreeMap::new();
        for receipt in results.map(said).filter(|it| it.starts_with(RECEIPT)) {
            let id = receipt.split('`').nth(1).unwrap_or_default();
            *receipts.entry(format!("`{id}`")).or_default() += 1;
        }
        let about = |text: &str, id: &str| text.contains("Background call ") && text.contains(id);
        for (id, promised) in &receipts {
            let texts = log.messages().iter().map(|message| text(message));
            let came = texts.filter(|text| about(text, id)).count();
            let brings = |message: Id| {
                let spawned = run.spawned(message);
                spawned.is_some_and(|(kind, text)| kind == Kind::Message && about(text, id))
            };
            // A plugin that takes the message over answers for it.
            let taken = left.iter().any(|message| brings(*message))
                || run.facts.iter().any(|fact| {
                    matches!(fact, Fact::Settled { id: message, says: None, .. }
                        if brings(*message))
                });
            let promised = usize::try_from(*promised).unwrap_or(usize::MAX);
            if came > promised || (came < promised && !taken && !crashed) {
                return Err(format!(
                    "{agent}: {promised} receipts for {id}, and {came} messages about it"
                ));
            }
            judged += 1;
        }
    }
    Ok(judged)
}

fn changes_happen_once(run: &Timeline) -> Result<usize, String> {
    let (mut started, mut resent) = (BTreeSet::new(), BTreeSet::new());
    for fact in &run.facts {
        match fact {
            // A plugin that sends a call again wants that one to run too.
            Fact::Superseded { by: Some(by), .. } => {
                resent.insert(by);
            }
            Fact::Started { id, .. } => {
                let (Some((_, name)), Some(call)) = (run.spawned(*id), run.call(*id)) else {
                    continue;
                };
                if name != "look" && !started.insert(call) && !resent.contains(id) {
                    return Err(format!("the call {call} started again, as {id:?}"));
                }
            }
            _ => {}
        }
    }
    Ok(started.len())
}

fn restarts_run_nothing(run: &Timeline) -> Result<usize, String> {
    let (mut carried, mut exited, mut restored) = (false, false, 0);
    // Every turn so far, those a crash cut short, and those a plugin fails.
    let (mut begun, mut cut, mut failed) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for fact in &run.facts {
        match fact {
            Fact::Opened { carries } => carried = *carries,
            Fact::Gone { exit } => {
                exited = *exit;
                cut.clear();
            }
            Fact::Began(turn) if !begun.insert(turn) => {
                cut.insert(turn);
            }
            Fact::Failing { turn, .. } => {
                failed.insert(turn);
            }
            Fact::Ended { turn, how, .. }
                if !carried
                    && cut.contains(turn)
                    && !failed.contains(turn)
                    && !matches!(how, End::Stopped(_)) =>
            {
                return Err(format!("{turn:?}, cut short by a crash, {how:?}"));
            }
            Fact::Spawned {
                id,
                kind: Kind::Model | Kind::Tool,
                restored: true,
                ..
            } => {
                if exited {
                    return Err(format!("{id:?} was left by an exit"));
                }
                restored += 1;
            }
            Fact::Started {
                id, restored: true, ..
            } if !carried && !run.is(*id, Kind::Message) => {
                return Err(format!("{id:?} started after a restart"));
            }
            _ => {}
        }
    }
    Ok(restored)
}

fn comes_to_rest(run: &Timeline) -> Result<usize, String> {
    for fact in &run.facts {
        if let Fact::Unrest(what) = fact {
            return Err(what.clone());
        }
    }
    let owes = run.agents.iter().find(|(_, log)| log.awaits_model());
    if let Some((agent, _)) = owes {
        return Err(format!("{agent} is idle, and its user waits for an answer"));
    }
    Ok(run.agents.len())
}
