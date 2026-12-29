//! The laws of what goes in and out: every request as a model got it and
//! every call as a tool got it, against what the case and the plugins' own
//! notes say they should have got. None reads what the kernel says of
//! itself, so a kernel that is wrong and agrees with itself breaks them.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use rig_core::completion::{CompletionRequest, Message};
use rig_core::conversation::pairing;

use super::{RECEIPT, said};
use crate::case::Mode;
use crate::plugins::prompt_of;
use crate::timeline::{End, Ends, Fact, Id, Kind, Planned, Timeline, TurnKey, prompt, text, words};

/// The tools every agent has, sorted.
const TOOLS: [&str; 5] = ["ask", "edit", "look", "paint", "run"];

/// A request, with the agent whose call it is.
struct Sent<'a> {
    /// Its place among the facts.
    at: usize,
    /// Where it was admitted, which is when it got the conversation of then,
    /// and its turn.
    built: usize,
    turn: Option<&'a TurnKey>,
    id: Id,
    agent: &'a str,
    mind: &'a str,
    now: Duration,
    reply: &'a Planned,
    request: &'a CompletionRequest,
}

impl<'a> Sent<'a> {
    /// The messages after the prompt.
    fn messages(&self) -> impl Iterator<Item = &'a Message> + use<'a> {
        let messages = self.request.chat_history.iter();
        messages.skip(1).map(|message| &**message)
    }

    /// The words of this kind in what the model reads, in order.
    fn words(&self, kind: char) -> Vec<String> {
        self.messages()
            .flat_map(|message| words(&text(message), kind))
            .collect()
    }
}

fn sent(run: &Timeline) -> Vec<Sent<'_>> {
    let sent = run.facts.iter().enumerate().filter_map(|(at, fact)| {
        let Fact::Sent {
            id,
            nth,
            mind,
            at: now,
            reply,
        } = fact
        else {
            return None;
        };
        let request = run.requests.get(*nth)?;
        let admitted = run
            .facts
            .iter()
            .enumerate()
            .find_map(|(at, fact)| match fact {
                Fact::Admitted { id: of, turn } if of == id => Some((at, turn.as_ref())),
                _ => None,
            });
        let (built, turn) = admitted.unwrap_or((at, None));
        Some(Sent {
            at,
            built,
            turn,
            id: *id,
            agent: run.agent(*id),
            mind,
            now: *now,
            reply,
            request,
        })
    });
    sent.collect()
}

pub(super) fn requests_are_the_agents(run: &Timeline) -> Result<usize, String> {
    let mut to: BTreeMap<&str, &str> = BTreeMap::new();
    for fact in &run.facts {
        if let Fact::Said {
            word, to: agent, ..
        } = fact
        {
            to.insert(word, agent);
        }
    }
    let sent = sent(run);
    for sent in &sent {
        let (id, agent) = (sent.id, sent.agent);
        let messages = &sent.request.chat_history;
        let prompts: Vec<_> = messages.iter().map(|it| prompt(it)).collect();
        let first = prompts.first().map(String::as_str);
        if first.is_none_or(|first| first != prompt_of(agent)) {
            return Err(format!("{id:?} of {agent} begins with {first:?}"));
        }
        if prompts.iter().skip(1).any(|prompt| !prompt.is_empty()) {
            return Err(format!("{id:?} has a second prompt: {prompts:?}"));
        }
        pairing::validate(messages).map_err(|why| format!("{id:?} was sent: {why}"))?;
        let tools = sent.request.tools.iter().map(|tool| tool.name.as_str());
        let tools: Vec<_> = tools.collect();
        let offers: &[&str] = if sent.mind == "other" { &[] } else { &TOOLS };
        if tools != offers {
            return Err(format!("{id:?} to {} offers {tools:?}", sent.mind));
        }
        let key = sent.request.options.cache_key.as_deref();
        if key != Some(agent) {
            return Err(format!("{id:?} of {agent} has the cache key {key:?}"));
        }
        for word in sent.words('m') {
            if to.get(word.as_str()) != Some(&agent) {
                return Err(format!("{agent} reads {word}, which was not written to it"));
            }
        }
    }
    Ok(sent.len())
}

pub(super) fn calls_go_where_they_are_sent(run: &Timeline) -> Result<usize, String> {
    let (mut other, mut judged) = (BTreeSet::new(), 0);
    let mut firsts: BTreeMap<Id, Id> = BTreeMap::new();
    for fact in &run.facts {
        match fact {
            Fact::Rerouted { id } => {
                other.insert(*id);
            }
            // What is sent again goes where the first was to go when the new
            // request is built.
            Fact::Superseded { id, by: Some(by) } => {
                firsts.insert(*by, *id);
            }
            Fact::Admitted { id, .. } if firsts.get(id).is_some_and(|it| other.contains(it)) => {
                other.insert(*id);
            }
            Fact::Sent { id, mind, .. } => {
                let right = if other.contains(id) { "other" } else { "mind" };
                if *mind != right {
                    return Err(format!("{id:?} went to `{mind}`, not to `{right}`"));
                }
                judged += usize::from(right == "other");
            }
            _ => {}
        }
    }
    Ok(judged)
}

pub(super) fn requests_go_on(run: &Timeline) -> Result<usize, String> {
    let sent = sent(run);
    let mut judged = 0;
    for (nth, later) in sent.iter().enumerate() {
        let before = sent.iter().take(nth).rev();
        let Some(earlier) = before.into_iter().find(|it| it.agent == later.agent) else {
            continue;
        };
        let between = run.facts.iter().take(later.at).skip(earlier.built);
        let cut = between.into_iter().any(|fact| match fact {
            Fact::Compacted(agent) => agent == later.agent,
            // A failed turn takes the user's words back.
            Fact::Ended { turn, how, .. } => turn.0 == later.agent && matches!(how, End::Failed(_)),
            _ => false,
        });
        if cut {
            continue;
        }
        let mut later_said = later.messages();
        if earlier
            .messages()
            .any(|message| later_said.next() != Some(message))
        {
            return Err(format!(
                "{:?} does not go on from {:?} of {}",
                later.id, earlier.id, later.agent
            ));
        }
        judged += 1;
    }
    Ok(judged)
}

pub(super) fn messages_reach_the_model(run: &Timeline) -> Result<usize, String> {
    let sent = sent(run);
    let mut judged = 0;
    for fact in &run.facts {
        if let Fact::Reworded { word, with } = fact {
            for sent in &sent {
                let mut texts = sent.messages().map(text);
                // A summary holds the words alone.
                let told = |text: &String| text.contains(word) && !text.contains("Before: ");
                if texts.any(|text| told(&text) && !text.contains(with)) {
                    return Err(format!("{:?} reads {word} without {with}", sent.id));
                }
            }
            judged += 1;
        }
    }
    let refused = super::refused(run);
    for (nth, later) in sent.iter().enumerate() {
        // A restored call takes no message in.
        if run
            .has(|fact| matches!(fact, Fact::Spawned { id, restored: true, .. } if *id == later.id))
        {
            continue;
        }
        let has = later.words('m');
        // What stands before its reply in the conversation, it had read.
        let logs = run.agents.iter().filter(|(name, _)| name == later.agent);
        let log = logs.flat_map(|(_, log)| log.messages()).map(|it| text(it));
        let log: Vec<_> = log.filter(|it| !it.is_empty()).collect();
        let end = log.iter().position(|it| *it == later.reply.streams);
        let read = log.iter().take(end.unwrap_or(0));
        let mut read = read.flat_map(|it| words(it, 'm'));
        if let Some(word) = read.find(|word| !has.contains(word)) {
            return Err(format!("{:?} answered {word} unread", later.id));
        }
        let earlier = sent.iter().take(nth).rev().find(|it| it.turn == later.turn);
        // Only a steer leaves the calls of a reply behind, and goes with
        // the request that says so.
        let receipts = |it: &Sent<'_>| {
            let results = it.messages().flat_map(Message::results).map(said);
            results.filter(|text| text.contains(RECEIPT)).count()
        };
        if let Some(earlier) = earlier
            && receipts(later) > receipts(earlier)
        {
            let read = earlier.words('m');
            let steered = run.has(|fact| match fact {
                Fact::Said { word, mode, .. } => {
                    *mode == Mode::Steer && has.contains(word) && !read.contains(word)
                }
                _ => false,
            });
            if !steered {
                return Err(format!("{:?} left calls behind, unsteered", later.id));
            }
            judged += 1;
        }
        // Whether a call since then was answered by a plugin, in words.
        let answered = |earlier: &Sent<'_>| {
            let mut since = run.facts.iter().take(later.built).skip(earlier.built);
            since.any(|fact| match fact {
                Fact::Decided { id, .. } | Fact::Edited { id, .. } | Fact::Replaced { id } => {
                    run.is(*id, Kind::Model) && run.agent(*id) == later.agent
                }
                _ => false,
            })
        };
        for fact in &run.facts {
            let Fact::Said { word, to, mode, .. } = fact else {
                continue;
            };
            if to != later.agent {
                continue;
            }
            let ids: Vec<Id> = super::carriers(run, word).collect();
            let of = |id: &Id| ids.contains(id);
            let before = || run.facts.iter().take(later.built);
            let accepted = before().any(|fact| matches!(fact, Fact::Started { id, .. } if of(id)));
            let queued = *mode == Mode::Queue;
            if accepted && !queued && !has.contains(word) {
                // Someone took it over or holds it, or its turn gave it back.
                let elsewhere = run.has(|fact| match fact {
                    Fact::Decided { id, .. } | Fact::Held { id } => of(id),
                    Fact::Recalled { text, .. } => text.contains(word),
                    _ => false,
                });
                if !elsewhere && !ids.iter().any(|id| refused.contains(id)) {
                    return Err(format!("{:?} lacks {word}, accepted before", later.id));
                }
            }
            // What is queued waits for a reply that would end the turn.
            if let Some(earlier) = earlier
                && queued
                && has.contains(word)
                && !earlier.words('m').contains(word)
                && !earlier.reply.asks.is_empty()
                && !answered(earlier)
            {
                return Err(format!("{:?} reads {word}, still queued", later.id));
            }
            judged += usize::from(accepted);
        }
    }
    Ok(judged)
}

pub(super) fn results_reach_the_model(run: &Timeline) -> Result<usize, String> {
    let broke = run.has(|fact| matches!(fact, Fact::Broke(_)));
    // The words each call may be answered with, and the last one a reviewer
    // left, with when it was settled.
    let mut mine: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut edits: Vec<(usize, &str, Id, &str)> = Vec::new();
    let mut settled: BTreeMap<Id, usize> = BTreeMap::new();
    let mut owner: BTreeMap<&str, &str> = BTreeMap::new();
    // With the effect, of an edit: what others said is said.
    let mut spoken: Vec<(usize, &str, Option<Id>)> = Vec::new();
    for (at, fact) in run.facts.iter().enumerate() {
        let (call, says) = match fact {
            // The answer of a call that was replaced is never applied: no one
            // may read it, and what answers its successor stands.
            Fact::Returned { id, .. } | Fact::Decided { id, .. } | Fact::Edited { id, .. }
                if run.superseded(*id) =>
            {
                continue;
            }
            Fact::Returned { id, says } => (run.call(*id), says),
            Fact::Decided {
                id,
                says,
                won: true,
                ..
            } => (run.call(*id), says),
            Fact::Edited { id, says } => {
                if let Some(call) = run.call(*id) {
                    edits.push((at, call, *id, says));
                }
                (run.call(*id), says)
            }
            Fact::Settled { id, .. } => {
                settled.insert(*id, at);
                continue;
            }
            _ => continue,
        };
        if let Some(call) = call {
            mine.entry(call).or_default().insert(says);
            owner.insert(says, call);
            let edit = match fact {
                Fact::Edited { id, .. } => Some(*id),
                _ => None,
            };
            spoken.push((at, call, edit));
        }
    }
    let mut judged = 0;
    for sent in sent(run) {
        let messages: Vec<_> = sent.messages().collect();
        let debts = super::debts(&messages).into_iter();
        for (call, result) in debts.flat_map(|(calls, results)| calls.into_iter().zip(results)) {
            let call = words(&call.function.raw_arguments(), 'c').concat();
            let answer = said(result);
            let id = sent.id;
            for kind in ['r', 'd', 'x'] {
                for word in words(&answer, kind) {
                    if owner.get(word.as_str()) != Some(&call.as_str()) {
                        return Err(format!("{id:?}: {call} is answered {word}, another's"));
                    }
                }
            }
            if answer.contains(RECEIPT) {
                continue;
            }
            let last = edits.iter().rev().find(|(_, of, id, _)| {
                *of == call && settled.get(id).is_some_and(|at| *at < sent.at)
            });
            if let Some((.., says)) = last {
                if !answer.contains(says) {
                    return Err(format!(
                        "{id:?}: a reviewer answered {call} with {says}, and the model reads \
                         {answer:?}"
                    ));
                }
                judged += 1;
                continue;
            }
            // A crash took the edit of an answer that had not settled.
            let lost = |at: usize, edit: Id| {
                let mut since = run.facts.iter().take(sent.at).skip(at);
                !settled.contains_key(&edit)
                    && since.any(|fact| matches!(fact, Fact::Gone { exit: false }))
            };
            let spoke = spoken.iter().any(|&(at, of, edit)| {
                of == call && at < sent.at && !edit.is_some_and(|edit| lost(at, edit))
            });
            let own = mine.get(call.as_str()).into_iter().flatten();
            let own = own.into_iter().any(|says| answer.contains(says));
            // The kernel's words for a call that never ran, or not to its end.
            let mut cut = ["Not run: ", "Stopped: ", "not run: "].iter();
            if spoke && !own && !broke && !cut.any(|start| answer.contains(start)) {
                return Err(format!(
                    "{id:?}: {call} was answered, and the model reads {answer:?}"
                ));
            }
            judged += usize::from(own);
        }
    }
    Ok(judged)
}

pub(super) fn first_decision_wins(run: &Timeline) -> Result<usize, String> {
    let mut first: BTreeMap<Id, (&str, &str)> = BTreeMap::new();
    // The words of decisions that came second, which no one may read.
    let mut late: BTreeSet<&str> = BTreeSet::new();
    for fact in &run.facts {
        match fact {
            Fact::Ran { id, .. } | Fact::Sent { id, .. } if first.contains_key(id) => {
                return Err(format!("{id:?} ran after it was decided"));
            }
            Fact::Decided { id, by, won, says } => {
                if *won == first.contains_key(id) {
                    return Err(format!("{id:?}: {by} decided {says}, taken: {won}"));
                }
                if *won {
                    first.insert(*id, (by, says));
                } else {
                    late.insert(says);
                }
            }
            Fact::Recorded {
                id, by: Some(by), ..
            } if by != "rig-ecs" && first.get(id).is_none_or(|(first, _)| first != by) => {
                return Err(format!("{id:?} names {by}, not {:?}", first.get(id)));
            }
            _ => {}
        }
    }
    let sent = sent(run);
    let logs = run.agents.iter().flat_map(|(_, log)| log.messages());
    let read = sent.iter().flat_map(Sent::messages);
    for message in read.chain(logs.map(|message| &**message)) {
        let results = message.results().map(said);
        let read = results.chain([text(message)]).collect::<String>();
        let mut read = [words(&read, 'd'), words(&read, 'a')].concat().into_iter();
        if let Some(word) = read.find(|word| late.contains(word.as_str())) {
            return Err(format!("{word}, which came second, is read"));
        }
    }
    Ok(first.len())
}

pub(super) fn tools_run_as_asked(run: &Timeline) -> Result<usize, String> {
    let (mut asked, mut ran) = (BTreeSet::new(), 0);
    let called = |id: Id| Some((run.call(id)?, run.spawned(id)?.1));
    let mut given: BTreeMap<Id, Vec<String>> = BTreeMap::new();
    for fact in &run.facts {
        match fact {
            Fact::Rewritten { id, word } => given.entry(*id).or_default().push(word.clone()),
            // A copy of a call has its arguments.
            Fact::Superseded { id, by: Some(by) } => {
                let words = given.get(id).cloned().unwrap_or_default();
                given.insert(*by, words);
            }
            Fact::Sent { reply, .. } => {
                asked.extend(reply.asks.iter().map(|(call, tool)| (call.as_str(), *tool)));
            }
            Fact::Started { id, .. } if run.is(*id, Kind::Tool) => {
                let call = called(*id);
                if call.is_none_or(|call| !asked.contains(&call)) {
                    return Err(format!("{id:?} started as {call:?}, which no one asked"));
                }
            }
            Fact::Ran {
                id,
                tool,
                call,
                given: got,
                ..
            } => {
                let left = given.get(id).cloned().unwrap_or_default();
                if *got != left {
                    return Err(format!(
                        "{id:?} was edited with {left:?}, and ran with {got:?}"
                    ));
                }
                // Its start was judged; this is what its handler got.
                if called(*id) != Some((call.as_str(), *tool)) {
                    return Err(format!("`{tool}` ran for {call}, as {id:?}, not as it is"));
                }
                ran += 1;
            }
            _ => {}
        }
    }
    Ok(ran)
}

pub(super) fn failures_are_retried(run: &Timeline) -> Result<usize, String> {
    let sent = sent(run);
    let mut judged = 0;
    for (nth, failed) in sent.iter().enumerate() {
        let wait = match failed.reply.ends {
            Ends::Well => continue,
            Ends::Again(wait) => Some(wait),
            Ends::Lost => None,
        };
        // Whether it came to that, when, and the agent's next call.
        let lapsed = run
            .facts
            .iter()
            .enumerate()
            .find_map(|(place, fact)| match fact {
                Fact::Lapsed { id, at } if *id == failed.id => Some((place, *at)),
                _ => None,
            });
        let next = sent
            .iter()
            .skip(nth + 1)
            .find(|it| it.agent == failed.agent);
        let (Some((place, lapsed)), Some(next)) = (lapsed, next) else {
            continue;
        };
        // Someone else may have asked that agent for the next call.
        let mut between = run.facts.iter().take(next.at).skip(place);
        let asked = between.any(|fact| match fact {
            Fact::Started { id, .. } => {
                run.is(*id, Kind::Message) && run.agent(*id) == failed.agent
            }
            Fact::Replaced { id } | Fact::Edited { id, .. } | Fact::Decided { id, .. } => {
                run.agent(*id) == failed.agent
            }
            Fact::StopAsked { running, .. } => running.iter().any(|it| it.0 == failed.agent),
            Fact::Urged(agent) => agent == failed.agent,
            Fact::Gone { .. } | Fact::Broke(_) => true,
            _ => false,
        });
        // A call that was answered before it failed is over all the same.
        if asked || run.has(|fact| matches!(fact, Fact::Decided { id, .. } if *id == failed.id)) {
            continue;
        }
        let Some(wait) = wait else {
            return Err(format!("{:?} was lost, and {:?} sent", failed.id, next.id));
        };
        let waited = next.now.saturating_sub(lapsed);
        if waited < wait {
            return Err(format!(
                "{:?} failed, and was sent again after {waited:?}, not {wait:?}",
                failed.id
            ));
        }
        judged += 1;
    }
    // A run whose failures all were worth another try, and few, gives none up.
    let failures = sent.iter().filter(|it| it.reply.ends != Ends::Well);
    let worth = failures.clone().all(|it| it.reply.ends != Ends::Lost);
    let own = |fact: &Fact| {
        matches!(
            fact,
            Fact::Decided { .. }
                | Fact::Broke(_)
                | Fact::Gone { .. }
                | Fact::Retired(_)
                | Fact::Failing { .. }
        )
    };
    // The third call of a tool that is not there fails its turn, one that a
    // plugin sent again too.
    let missing = run.facts.iter().filter(|fact| match fact {
        Fact::Spawned { kind, text, .. } => *kind == Kind::Tool && text == "missing",
        _ => false,
    });
    if failures.count() < 4 && worth && missing.count() < 3 && !run.has(own) {
        let lost = run.facts.iter().find_map(|fact| match fact {
            Fact::Ended {
                turn,
                how: End::Failed(_),
                ..
            } => Some(turn),
            _ => None,
        });
        if let Some(turn) = lost {
            return Err(format!("{turn:?} failed, and nothing in it was lost"));
        }
    }
    Ok(judged)
}
