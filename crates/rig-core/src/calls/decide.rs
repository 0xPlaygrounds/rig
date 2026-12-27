//! What follows from the record.

use std::time::Duration;

use super::link::REPORTED_LATE;
use super::repeat::{First, Quote, may_run};
use super::step::{Phase, Told};
use super::{Act, Calls, Consent, End, Permit, Step, Tell, words};

/// How long a result waits for the other calls of its reply. Then they get a receipt. A guess.
const SIBLINGS: Duration = Duration::from_secs(3);
/// How often the end of a call is told to one connection at most.
const TIMES: u8 = 2;
/// How long the model has to go on after it was told, before it is told again. A guess.
const TAKEN: Duration = Duration::from_secs(10);

impl Told {
    /// From when on it counts as lost. Where the person spoke over it, that is not at once: they
    /// may speak still, and that is reported late.
    fn doubted_from(&self) -> Duration {
        self.at + if self.disturbed { REPORTED_LATE } else { TAKEN }
    }
}

impl Calls {
    /// What to do next, if anything. Call it after everything that happened, and at
    /// [`Calls::wakes_at`], until it says nothing.
    pub fn next(&mut self, now: Duration) -> Option<Act> {
        if self.saving {
            return None;
        }
        if let Some(until) = self.link.floor.until()
            && until <= now
        {
            self.link.floor.clear();
            self.link.gave_up = true;
        }
        self.settle(now);
        // Whatever goes out below follows from what is saved here.
        if !self.unsaved.is_empty() {
            self.saving = true;
            let ids = std::mem::take(&mut self.unsaved);
            let steps = ids.iter().filter_map(|id| self.steps.get(id));
            return Some(Act::Save(steps.cloned().collect()));
        }
        self.start(now).or_else(|| self.tell(now))
    }

    /// Decide on new calls, and on what may begin, until nothing changes.
    fn settle(&mut self, now: Duration) {
        while let Some((id, phase, repeats)) = self.steps.values().find_map(|step| self.admit(step))
        {
            if let Some(step) = self.steps.get_mut(&id) {
                step.repeats = repeats;
                match phase {
                    Phase::Ended(end) => self.end(now, id, end),
                    phase => step.phase = phase,
                }
            }
            self.changed(id);
        }
        let late = self.steps.values().filter(|step| {
            let limit = step.kind.limit.map(|limit| step.began_at + limit);
            step.phase == Phase::Running && limit.is_some_and(|at| at <= now)
        });
        for id in late.map(|step| step.id).collect::<Vec<_>>() {
            let ran = self
                .steps
                .get(&id)
                .map_or(0, |step| (now - step.began_at).as_secs());
            self.give_up(now, id, format!("It gave no answer in {ran} seconds."));
        }
        let unanswered = self.steps.values().filter(|step| {
            let until = step.kind.answer_within.map(|within| step.ended_at + within);
            step.phase == Phase::Held && until.is_some_and(|until| until <= now)
        });
        for id in unanswered.map(|step| step.id).collect::<Vec<_>>() {
            self.verdict(now, id, Consent::Unanswered);
        }
        // The start is a fact before it happens: it is saved, and only then handed out.
        while let Some(id) = self
            .steps
            .values()
            .find(|step| self.may_begin(step))
            .map(|s| s.id)
        {
            self.seq += 1;
            let seq = self.seq;
            if let Some(step) = self.steps.get_mut(&id) {
                (step.phase, step.began, step.began_at) = (Phase::Running, Some(seq), now);
                self.starting.push_back(id);
            }
            self.changed(id);
        }
    }

    /// What is now known of a new call: a wish of its own, or a repeat.
    fn admit(&self, step: &Step) -> Option<(u64, Phase, Vec<u64>)> {
        if step.phase != Phase::New {
            return None;
        }
        let first = step.suspects.iter().filter_map(|id| self.steps.get(id));
        // Refused before that, it could not be told what became of the first.
        if first.clone().any(|first| !first.is_ended()) {
            return None;
        }
        // What the person just declined they are not asked again on a model's word alone.
        let about = first.filter(|first| first.acts() || first.declined);
        let about: Vec<_> = about.map(|first| first.id).collect();
        let not_run = |why: &str| Phase::Ended(End::NotRun(why.into()));
        let phase = match (about.is_empty(), step.off) {
            (false, _) => not_run("It may repeat an earlier call."),
            (true, true) => not_run(words::CALLED_OFF),
            (true, false) if self.is_overtaken(step) => not_run(words::OVERTAKEN),
            (true, false) => Phase::Queued,
        };
        Some((step.id, phase, about))
    }

    /// Whether a later change of the same tool began while `step` waited for an equal one.
    fn is_overtaken(&self, step: &Step) -> bool {
        let later = self.steps.range(step.id + 1..).map(|(_, later)| later);
        let mut later = later.filter(|later| step.is_in_line_with(later) && later.began.is_some());
        !step.kind.reads && later.any(Step::acts)
    }

    /// The changes that a new call may repeat, or not know of.
    pub(super) fn compare(&mut self, now: Duration, step: &mut Step, quotes: Option<&str>) {
        let (quote, used) = self.quote(step, quotes);
        step.quoted_spent = quote == Quote::Spent;
        let lasts = self.habits.lasting;
        let read = |id: u64| self.link.read.contains(&id);
        for first in self
            .steps
            .values()
            .filter(|first| first.tool == step.tool && first.acts())
        {
            if first.is_like(step) {
                let sent = |step: &Step| {
                    let told = step.told.filter(|told| told.link == self.link.number);
                    told.filter(|told| !told.disturbed && !told.doubtful)
                        .map(|told| told.at)
                };
                let refused = self
                    .steps
                    .values()
                    .filter(|step| step.repeats.contains(&first.id));
                let known = First {
                    together: first.is_together_with(step),
                    read: lasts && first.told.is_some()
                        || self.habits.reads_before_reply && read(first.id)
                        || first
                            .told
                            .is_some_and(|told| told.opening && told.link == self.link.number),
                    sent: sent(first),
                    refused: refused.filter_map(sent).max(),
                };
                if (first.overdue && !known.together) || !may_run(&known, quote, now) {
                    step.suspects.push(first.id);
                }
            } else if !read(first.id) && !first.told.is_some_and(|told| told.taken) {
                step.unseen.push(first.id);
            }
        }
        if step.suspects.is_empty()
            && let Some(first) = used.and_then(|id| self.steps.get_mut(&id))
        {
            first.used_by = Some(step.id);
            // Who quotes a key has read what came with it.
            if let Some(told) = &mut first.told {
                told.taken = true;
            }
            let id = first.id;
            self.changed(id);
        }
    }

    /// What is in line takes effect in its order. What waits for approval holds nothing back.
    fn may_begin(&self, step: &Step) -> bool {
        step.phase == Phase::Queued && !step.lacks_yes() && self.is_its_turn(step)
    }

    fn is_its_turn(&self, step: &Step) -> bool {
        let place = (step.allowed, step.id);
        let holds = |other: &Step| {
            other.phase == Phase::Running
                || other.phase == Phase::Queued
                    && !other.lacks_yes()
                    && (other.allowed, other.id) < place
        };
        let mut others = self
            .steps
            .values()
            .filter(|other| other.is_in_line_with(step));
        !others.any(holds)
    }

    fn start(&mut self, now: Duration) -> Option<Act> {
        if let Some(id) = self.starting.pop_front() {
            let step = self.steps.get(&id)?;
            return Some(Act::Run(Permit {
                id,
                tool: step.tool.clone(),
                args: step.args.clone(),
            }));
        }
        // The person sees what the calls before it came to.
        let ask = |step: &&Step| {
            step.phase == Phase::Queued && step.lacks_yes() && self.is_its_turn(step)
        };
        let ask = self.steps.values().find(ask).map(|step| step.id);
        if let Some(step) = ask.and_then(|id| self.steps.get_mut(&id)) {
            step.phase = Phase::Held;
            step.ended_at = now;
            return Some(Act::Ask(step.id));
        }
        let stop = |step: &&mut Step| step.phase == Phase::Running && step.to_stop;
        let step = self.steps.values_mut().find(stop)?;
        step.to_stop = false;
        Some(Act::Stop(step.id))
    }

    /// Whether the end of `step` is still to be told, for the first time or again.
    fn owes(&self, step: &Step, now: Duration) -> bool {
        step.is_ended()
            && match step.told {
                None => true,
                Some(told) if told.taken || told.opening => false,
                Some(told) => told.times < TIMES && told.doubted_from() <= now,
            }
    }

    /// What counts for a later model although this one took it.
    pub(super) fn matters(&self, step: &Step) -> bool {
        let equal = |later: &Step| later.is_like(step);
        let mut later = self.steps.range(step.id + 1..).map(|(_, later)| later);
        // Of equal calls that came to nothing, the last speaks for all.
        !step.kind.reads && step.repeats.is_empty() && (step.acts() || !later.any(equal))
    }

    /// The calls that `step` is told with: they come before it on the wire, and are not done.
    fn before<'a>(&'a self, step: &'a Step) -> impl Iterator<Item = &'a Step> {
        let slot = step.slot.as_ref();
        self.steps.values().filter(move |other| {
            let (Some(slot), Some(theirs)) = (slot, &other.slot) else {
                return false;
            };
            let ahead = self.habits.in_call_order && other.id < step.id;
            !other.is_ended() && (slot.reply == theirs.reply || ahead)
        })
    }

    fn tell(&mut self, now: Duration) -> Option<Act> {
        if !self.link.ready || !self.link.floor.is_free() {
            return None;
        }
        // A note is not told into a reply. An answer to a call may be part of it.
        let speaks = self.link.reply.is_some();
        if speaks && self.habits.between_replies {
            return None;
        }
        let owed = self.steps.values().filter(|step| self.owes(step, now));
        let owed = owed.filter(|step| step.slot.is_some() || !speaks || self.habits.duplex);
        let due: Vec<_> = owed
            .filter(|step| step.ended_at + SIBLINGS <= now || self.before(step).next().is_none())
            .collect();
        if due.is_empty() {
            let last = self.steps.values_mut().find(|step| {
                step.told.is_some_and(|told| {
                    let here = told.link == self.link.number && !told.opening;
                    let over = told.times >= TIMES && told.doubted_from() <= now;
                    here && !told.taken && !told.reported && over
                })
            })?;
            if let Some(told) = &mut last.told {
                told.reported = true;
            }
            return Some(Act::Unconfirmed(last.id));
        }
        let mut told: Vec<&Step> = due.clone();
        told.extend(due.iter().flat_map(|step| self.before(step)));
        // Where the wire does not count them, in the order they ended.
        let ended = |step: &Step| step.ended.filter(|_| !self.habits.in_call_order);
        told.sort_by_key(|step| (step.slot.is_none(), ended(step), step.id));
        told.dedup_by_key(|step| step.id);
        let tells = told.into_iter().map(|step| Tell {
            id: step.id,
            call: step
                .slot
                .as_ref()
                .map(|slot| (slot.reply, slot.call.clone())),
            tool: step.tool.clone(),
            text: match step.slot {
                Some(_) => self.text(step),
                None => self.note(step),
            },
        });
        let tells: Vec<_> = tells.collect();
        for tell in &tells {
            self.tells(now, tell.id, false);
        }
        Some(Act::Tell(tells))
    }

    /// When, after `now`, something may follow that no event brings. Ask once [`Calls::next`]
    /// says nothing more.
    pub fn wakes_at(&self, now: Duration) -> Option<Duration> {
        let mut at = Vec::new();
        for step in self.steps.values() {
            match step.told {
                _ if step.phase == Phase::Running => {
                    at.extend(step.kind.limit.map(|limit| step.began_at + limit));
                }
                _ if step.phase == Phase::Held => {
                    at.extend(step.kind.answer_within.map(|within| step.ended_at + within));
                }
                None if step.is_ended() => at.push(step.ended_at + SIBLINGS),
                Some(told)
                    if told.link == self.link.number
                        && !(told.taken || told.opening || told.reported) =>
                {
                    at.push(told.doubted_from());
                }
                _ => {}
            }
        }
        let owes = !at.is_empty();
        at.extend(self.link.floor.until().filter(|_| owes));
        at.into_iter().filter(|at| *at > now).min()
    }
}
